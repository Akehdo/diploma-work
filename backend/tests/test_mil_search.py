import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml import mil_search  # noqa: E402
from ml.dinov2 import Dinov2, dinov2_from_hf, dinov2_from_timm  # noqa: E402
from ml.mil import Bags, MilConfig, area_order, patch_position, read_safetensors  # noqa: E402
from tests.test_filter_tumor import CLASSES  # noqa: E402


def write(root: Path, name: str, slides: int, seed: int, test: bool, groups: bool = False) -> None:
    rng = np.random.default_rng(seed)
    f, slide, label, split, path = [], [], [], [], []
    for s in range(slides):
        c, n = s % 4, 40
        x = rng.normal(0, 1, (n, 12))
        x[:, c] += 4
        f.append(x)
        slide += [-1 if groups else s] * n
        label += [c] * n
        split += ["test" if test and s % 5 == 0 else "train"] * n
        path += [f"patches/HER2_{s:03}_{k // 10:05}_{256 * (k % 10)}_0.jpg" for k in range(n)]
    (root / "features").mkdir(parents=True, exist_ok=True)
    np.savez(root / "features" / f"{name}.npz", features=np.concatenate(f).astype(np.float16), slide_id=slide,
             label=label, split=split, path=path)
    np.save(root / "features" / "foreign.npy", np.zeros(len(label)))
    (root / "config.json").write_text(json.dumps({"classes": CLASSES}), encoding="utf-8")


def test_search_end_to_end(tmp_path: Path) -> None:
    for name, seed in (("a", 0), ("b", 1)):
        write(tmp_path / "main", name, 40, seed, True)
        write(tmp_path / "second", name, 16, seed + 2, False, groups=True)
        write(tmp_path / "ext", name, 12, seed + 4, False)
    config = MilConfig(repeats=1, epochs=8, lr=3e-3)
    for name, features, extra in (("base", ["a"], {}), ("small", ["a", "b"], {"small": 0.5, "ordinal": 1.0})):
        info = mil_search.fit_variant(name, features, tmp_path / "main", tmp_path / "second", tmp_path / "out",
                                      MilConfig(**{**config.__dict__, **extra}), "cpu")
        assert info["slide"]["n"] == 32 and info["area"]["n"] == 32 * mil_search.DRAWS
        assert info["mean_qwk"] > 0.8
    report = mil_search.pick(tmp_path / "out", tmp_path / "main", tmp_path / "ext", "base", "cpu")
    assert report["final"]["selected/test"]["n"] == 8 and report["final"]["baseline/external"]["n"] == 12
    assert report["final"]["selected/external"]["qwk"] > 0.8
    with pytest.raises(FileExistsError):
        mil_search.pick(tmp_path / "out", tmp_path / "main", tmp_path / "ext", "base", "cpu")


def test_small_areas_are_compact() -> None:
    pos = torch.tensor([[[0.0, 0], [1, 0], [2, 0], [50, 0], [51, 0], [0, 0]]])
    mask = torch.tensor([[True] * 5 + [False]])
    bags = Bags(pos[None], mask, np.array([1]), np.array([7]), np.array(["train"]), pos)
    assert area_order(bags, torch.tensor([0]), torch.tensor([4]))[0].tolist() == [4, 3, 2, 1, 0, 5]
    areas = mil_search.small_areas(bags, 2, 20)
    assert areas.mask.all() and areas.x.shape == (1, 20, 2, 2)
    assert (areas.x[0, :, 0, 0] - areas.x[0, :, 1, 0]).abs().max() == 1


def test_positions_and_threshold() -> None:
    assert patch_position("patches/train/2/HER2_001_00003_1536_3840.jpg") == (301536, 3840)
    assert patch_position("patches/001/109312_48336.jpg") == (109312, 48336)
    p = np.zeros((40, 4))
    p[:, 2] = np.linspace(0.1, 0.9, 40)
    t = mil_search.second_opinion(p, np.full(40, 2))
    assert (p[:, 2] >= t).mean() == 0.95


def _hub_name(name: str) -> str:
    """transformers 5 may save its new layer names; published checkpoints have the old ones."""
    for new, old in (("attention.q_proj", "attention.attention.query"), ("attention.k_proj", "attention.attention.key"),
                     ("attention.v_proj", "attention.attention.value"), ("attention.o_proj", "attention.output.dense")):
        name = name.replace(new, old)
    return name


@pytest.mark.parametrize("swiglu", [False, True])
def test_dinov2_matches_transformers(swiglu: bool, tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, image_size=70,
                                       patch_size=14, use_swiglu_ffn=swiglu)
    torch.manual_seed(0)
    reference = transformers.Dinov2Model(config).eval()
    for p in reference.parameters():
        torch.nn.init.normal_(p, std=0.2)
    reference.save_pretrained(tmp_path)
    state = {_hub_name(k): v for k, v in read_safetensors(tmp_path / "model.safetensors").items()}
    if swiglu and "encoder.layer.0.mlp.gate_proj.weight" in state:  # transformers 5 splits weights_in in two
        for i in range(2):
            for p in ("weight", "bias"):
                state[f"encoder.layer.{i}.mlp.weights_in.{p}"] = torch.cat(
                    [state.pop(f"encoder.layer.{i}.mlp.{m}.{p}") for m in ("gate_proj", "up_proj")])
                state[f"encoder.layer.{i}.mlp.weights_out.{p}"] = state.pop(f"encoder.layer.{i}.mlp.down_proj.{p}")
    x = torch.randn(2, 3, 224, 224)  # 16 x 16 patches: positions of the 5 x 5 grid are resized
    with torch.no_grad():
        h = reference(x).last_hidden_state
        expected = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
        assert torch.allclose(dinov2_from_hf(state, 4, True).eval()(x), expected, atol=1e-4)
        assert torch.allclose(dinov2_from_hf(state, 4).eval()(x), h[:, 0], atol=1e-4)


def test_dinov2_shapes() -> None:
    model = Dinov2(16, 1, 2, 14, 26, 24, True, patch_mean=True)
    assert model(torch.zeros(1, 3, 70, 70)).shape == (1, 32)


@pytest.mark.parametrize("swiglu", [False, True])
def test_dinov2_matches_timm(swiglu: bool) -> None:
    """The two layouts in use: Virchow2 (SwiGLU, positions for every token) and Pathryoshka-B (patches only)."""
    timm = pytest.importorskip("timm")
    extra = {"mlp_layer": timm.layers.SwiGLUPacked, "act_layer": torch.nn.SiLU, "mlp_ratio": 5.3375} if swiglu else {}
    torch.manual_seed(0)
    reference = timm.models.vision_transformer.VisionTransformer(
        img_size=70, patch_size=14, embed_dim=32, depth=2, num_heads=4, num_classes=0, reg_tokens=4, init_values=1e-5,
        no_embed_class=not swiglu, dynamic_img_size=True, **extra).eval()
    for p in reference.parameters():
        torch.nn.init.normal_(p, std=0.2)
    for side in (70, 224):
        x = torch.randn(2, 3, side, side)
        with torch.no_grad():
            h = reference.forward_features(x)
            assert torch.allclose(dinov2_from_timm(reference.state_dict(), 4).eval()(x), h[:, 0], atol=1e-4)
            expected = torch.cat([h[:, 0], h[:, 5:].mean(1)], 1)
            if side == 70:  # timm resizes the positions with antialias, which matters only for shrinking
                assert torch.allclose(dinov2_from_timm(reference.state_dict(), 4, True).eval()(x), expected, atol=1e-4)
