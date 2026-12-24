import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.mil import (  # noqa: E402
    H_LEVEL, MIL, MilConfig, adapt, apply_view, compose, densities, extract, find_ink, jitter, load_bags,
    read_safetensors, stratified_folds, train_mil, vit_from_hf,
)
from ml.model import IMAGENET_MEAN, IMAGENET_STD, build_model, save_checkpoint  # noqa: E402
from tests.test_filter_tumor import CLASSES, make_patches  # noqa: E402


def write_bags(root: Path, encoder: str, n_slides: int, seed: int, test: bool) -> None:
    """Only 5 of 30 patches carry the score; the rest are noise, as stroma is."""
    rng = np.random.default_rng(seed)
    f, slide, label, split = [], [], [], []
    for s in range(n_slides):
        c = s % 4
        n = 30 - s % 3
        x = rng.normal(0, 1, (n, 16))
        x[:5, c] += 8
        f.append(x)
        slide += [s] * n
        label += [c] * n
        split += ["test" if test and s % 5 == 0 else "train"] * n
    (root / "features").mkdir(parents=True, exist_ok=True)
    np.savez(root / "features" / f"{encoder}.npz", features=np.concatenate(f).astype(np.float16),
             slide_id=np.array(slide), label=np.array(label), split=np.array(split))
    (root / "config.json").write_text(json.dumps({"classes": CLASSES}), encoding="utf-8")


def test_padding_does_not_change_a_slide() -> None:
    torch.manual_seed(0)
    for pooling in ("attention", "mean"):
        model = MIL(8, 4, pooling).eval()
        x = torch.randn(1, 6, 8)
        padded = torch.cat([x, torch.full((1, 4, 8), 50.0)], 1)
        mask = torch.tensor([[True] * 6 + [False] * 4])
        a, _ = model(x, torch.ones(1, 6, dtype=torch.bool))
        b, weights = model(padded, mask)
        assert torch.allclose(a, b, atol=1e-5)
        assert weights[0, 6:].abs().max() == 0


def test_folds_are_stratified() -> None:
    y = np.repeat([0, 1, 2, 3], [40, 20, 10, 10])
    fold = stratified_folds(y, 5, 0)
    for k in range(5):
        assert np.bincount(y[fold == k]).tolist() == [8, 4, 2, 2]


def test_train_finds_the_informative_patches(tmp_path: Path) -> None:
    write_bags(tmp_path / "main", "her2", 80, 0, True)
    write_bags(tmp_path / "ext", "her2", 20, 1, False)
    config = MilConfig(repeats=1, epochs=25, lr=2e-3)
    report = train_mil(tmp_path / "main", tmp_path / "ext", tmp_path / "run", config, ("her2",), "cpu")
    assert report["develop_slides"] == 64
    assert report["test"]["n"] == 16 and report["test"]["accuracy"] > 0.9
    assert report["external"]["n"] == 20 and report["external"]["accuracy"] > 0.9
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "predictions_external.csv").exists()


def test_extract_her2_features(tmp_path: Path) -> None:
    src = make_patches(tmp_path / "adel", {1: ("train", 0), 2: ("test", 2)})
    meta = {"model_version": "x", "backbone": "resnet18", "classes": CLASSES, "patch_size": 32, "target_mpp": 0.5,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}, "epoch": 1}
    save_checkpoint(tmp_path / "m.pt", build_model("resnet18", 4, pretrained=False), meta)
    with np.load(extract(src, "her2", tmp_path / "m.pt", "cpu", 4, 0)) as data:
        assert data["features"].shape == (12, 512) and data["features"].any()
        assert data["split"].tolist() == ["train"] * 6 + ["test"] * 6


def test_safetensors_and_vit_mapping(tmp_path: Path) -> None:
    from torchvision.models import vit_b_16

    torch.manual_seed(0)
    source = vit_b_16(weights=None)
    source.heads = torch.nn.Identity()
    s = source.state_dict()
    hf = {"embeddings.cls_token": s["class_token"], "embeddings.position_embeddings": s["encoder.pos_embedding"]}
    for p in ("weight", "bias"):
        hf[f"embeddings.patch_embeddings.projection.{p}"] = s[f"conv_proj.{p}"]
        hf[f"layernorm.{p}"] = s[f"encoder.ln.{p}"]
        for i in range(12):
            a, b = f"encoder.layer.{i}", f"encoder.layers.encoder_layer_{i}"
            for q, part in zip(("query", "key", "value"), s[f"{b}.self_attention.in_proj_{p}"].chunk(3)):
                hf[f"{a}.attention.attention.{q}.{p}"] = part
            hf[f"{a}.attention.output.dense.{p}"] = s[f"{b}.self_attention.out_proj.{p}"]
            hf[f"{a}.layernorm_before.{p}"] = s[f"{b}.ln_1.{p}"]
            hf[f"{a}.layernorm_after.{p}"] = s[f"{b}.ln_2.{p}"]
            hf[f"{a}.intermediate.dense.{p}"] = s[f"{b}.mlp.0.{p}"]
            hf[f"{a}.output.dense.{p}"] = s[f"{b}.mlp.3.{p}"]
    header, blob = {"__metadata__": {"format": "pt"}}, b""
    for k, v in hf.items():
        raw = v.contiguous().numpy().astype("<f4").tobytes()
        header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps(header).encode()
    path = tmp_path / "m.safetensors"
    path.write_bytes(len(head).to_bytes(8, "little") + head + blob)
    model = vit_from_hf(read_safetensors(path)).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), source.eval()(x), atol=1e-5)


def test_views_keep_dab_and_scale_haematoxylin() -> None:
    h, dab = torch.full((2, 8, 8), 0.2), torch.full((2, 8, 8), 0.3)
    x = compose(h, dab)
    d = densities(apply_view(x, "hnorm", torch.tensor([1.0, 2.0])))
    assert torch.allclose(d[:, 0, 0, 0], torch.tensor([0.2, 0.4]), atol=1e-3)
    assert torch.allclose(d[:, 1], dab, atol=1e-3)
    d = densities(apply_view(x, "dab", torch.ones(2)))
    assert d[:, 0].abs().max() < 1e-3 and torch.allclose(d[:, 1], dab, atol=1e-3)
    y = jitter(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and 0 <= y.min() and y.max() <= 255 and not torch.allclose(x, y)


def test_extract_normalised_with_copies(tmp_path: Path) -> None:
    from ml.mil import haematoxylin_scales

    src = make_patches(tmp_path / "adel", {1: ("train", 0), 2: ("test", 2)})
    meta = {"model_version": "x", "backbone": "resnet18", "classes": CLASSES, "patch_size": 32, "target_mpp": 0.5,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}, "epoch": 1}
    save_checkpoint(tmp_path / "m.pt", build_model("resnet18", 4, pretrained=False), meta)
    out = extract(src, "her2", tmp_path / "m.pt", "cpu", 4, 0, "hnorm", 2)
    assert out.name == "her2-hnorm-aug2.npz"
    with np.load(out) as data:
        assert data["features"].shape == (12, 3, 512)

    pale, dark = compose(torch.full((1, 8, 8), 0.25), torch.zeros(1, 8, 8)), compose(torch.full((1, 8, 8), 1.0), torch.zeros(1, 8, 8))
    loader = [(torch.cat([pale, dark]).round().byte(), None, torch.tensor([0, 1]))]
    scales = haematoxylin_scales(loader, np.array([7, 9]), torch.device("cpu"))
    assert scales == pytest.approx([H_LEVEL / 0.25, H_LEVEL / 1.0], rel=0.05)


def test_adapt_picks_a_view_and_scores_three_labs(tmp_path: Path) -> None:
    for name, n, seed, test in (("a", 60, 0, True), ("b", 40, 1, False), ("c", 12, 2, False)):
        write_bags(tmp_path / name, "good", n, seed, test)
        write_bags(tmp_path / name, "noise", n, seed, test)
        path = tmp_path / name / "features" / "noise.npz"
        with np.load(path) as data:
            arrays = dict(data)
        arrays["features"] = np.random.default_rng(seed).normal(size=arrays["features"].shape).astype(np.float16)
        np.savez(path, **arrays)
    (tmp_path / "c" / "config.json").write_text("{}", encoding="utf-8")  # as `ml prepare` writes: no classes
    config = MilConfig(repeats=1, folds=3, epochs=20, lr=2e-3)
    report = adapt(tmp_path / "a", tmp_path / "b", tmp_path / "c", tmp_path / "run", config, ("noise", "good"), 25, "cpu")
    assert report["selected"] == "good"
    assert report["both_labs"]["external"]["n"] == 12 and report["both_labs"]["external"]["accuracy"] > 0.9


def test_ink_is_found_and_dropped(tmp_path: Path) -> None:
    from PIL import Image

    rng = np.random.default_rng(0)
    for name in ("ref", "ext"):
        root = make_patches(tmp_path / name, {1: ("train", 0), 2: ("train", 3)})
        for path in (root / "patches").glob("*.jpg"):
            h, dab = (torch.from_numpy(rng.uniform(0.1, 0.8, (1, 1, 1)).astype(np.float32)).expand(1, 32, 32) for _ in "ab")
            Image.fromarray(compose(h, dab)[0].permute(1, 2, 0).round().byte().numpy()).save(path)
    Image.new("RGB", (32, 32), (200, 10, 50)).save(tmp_path / "ext" / "patches" / "2_0.jpg")
    foreign = find_ink([tmp_path / "ref"], [tmp_path / "ext"], 1.0, "cpu", 4, 0)
    assert foreign["ref"].max() == 0 and foreign["ext"][6] == 1

    np.savez(tmp_path / "ext" / "features" / "x.npz", features=np.ones((12, 4), np.float16),
             slide_id=np.repeat([1, 2], 6), label=np.repeat([0, 3], 6), split=np.repeat("train", 12))
    np.save(tmp_path / "ext" / "features" / "foreign.npy", np.eye(1, 12, 6)[0])
    bags = load_bags(tmp_path / "ext", ("x",), torch.device("cpu"), max_foreign=0.02)["x"]
    assert bags.mask.sum(1).tolist() == [6, 5]
