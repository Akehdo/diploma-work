"""Smoke test of the training pipeline on a tiny fake dataset, on CPU.

Checks that the code runs end to end and writes what the server run will
write; it does not check model quality.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from app.patches import PatchSpec  # noqa: E402
from ml.__main__ import main as ml_main  # noqa: E402
from ml.mock_dataset import make_dataset  # noqa: E402
from ml.model import load_checkpoint, resolve_device, to_tensor_batch, Normalize  # noqa: E402
from ml.prepare_dataset import Config, prepare  # noqa: E402
from ml.train import TrainConfig, lr_factor, train  # noqa: E402


@pytest.fixture(scope="module")
def patches_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mock")
    make_dataset(root / "slides", slides_per_score=3, width=1536, height=1024, seed=2)
    out = root / "patches"
    prepare(
        Config(
            root=root / "slides",
            slide_path="raw/IHC/{id:03d}.tif",
            patch=PatchSpec(patch_size=64, target_mpp=0.5, min_tissue_fraction=0.5),
            max_per_slide=6,
            output_dir=out,
        )
    )
    return out


def test_train_and_evaluate_on_cpu(patches_dir: Path, tmp_path: Path) -> None:
    config = TrainConfig(
        patches_dir=patches_dir,
        backbone="resnet18",
        pretrained=False,
        epochs=2,
        batch_size=8,
        device="cpu",
        num_workers=0,
        early_stopping=0,
        runs_dir=tmp_path / "runs",
        run_name="smoke",
    )
    run_dir = train(config)
    assert run_dir == tmp_path / "runs" / "smoke"
    for name in ("best.pt", "last.pt", "config.json", "history.json", "metrics.json", "train.log",
                 "predictions_val.csv", "slides_test.csv"):
        assert (run_dir / name).exists(), name

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in history] == [1, 2]
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert {"val", "test"} <= set(metrics)
    assert metrics["test"]["slide"]["n"] == 4
    assert np.array(metrics["test"]["slide"]["confusion_matrix"]).shape == (4, 4)

    # The checkpoint is self-describing: inference needs nothing else.
    model, meta = load_checkpoint(run_dir / "best.pt")
    assert meta["model_version"] == "smoke"
    assert meta["classes"] == ["0", "1+", "2+", "3+"]
    assert (meta["patch_size"], meta["target_mpp"]) == (64, 0.5)
    batch = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    with torch.no_grad():
        logits = model(Normalize()(to_tensor_batch(batch)))
    assert logits.shape == (3, 4)

    # Same run name twice must not overwrite results.
    with pytest.raises(FileExistsError):
        train(config)

    # The CLI re-evaluates a finished run.
    assert ml_main(["evaluate", "--run", str(run_dir), "--split", "test", "--device", "cpu",
                    "--num-workers", "0"]) == 0


def test_train_config_file(tmp_path: Path) -> None:
    path = tmp_path / "t.toml"
    path.write_text(
        '[data]\npatches_dir = "data/p"\n[model]\nbackbone = "resnet18"\n'
        '[train]\nepochs = 3\nbalance = "loss"\n'
        f'[output]\nruns_dir = "{(tmp_path / "runs").as_posix()}"\n',
        encoding="utf-8",
    )
    config = TrainConfig.load(path, epochs=7, batch_size=None)
    assert (config.backbone, config.epochs, config.balance) == ("resnet18", 7, "loss")
    assert config.patches_dir.parts[-2:] == ("data", "p")
    assert config.runs_dir == tmp_path / "runs"

    path.write_text('[data]\npatches_dir = "p"\n[train]\nepoch = 3\n', encoding="utf-8")
    with pytest.raises(ValueError, match="epoch"):
        TrainConfig.load(path)


def test_lr_schedule() -> None:
    config = TrainConfig(patches_dir=Path("."), epochs=10, warmup_epochs=1)
    assert lr_factor(0, 0, 100, config) == pytest.approx(0.01)
    assert lr_factor(0, 50, 100, config) == pytest.approx(0.5)
    assert lr_factor(1, 0, 100, config) == pytest.approx(1.0)
    assert lr_factor(10, 0, 100, config) == pytest.approx(0.01)


def test_cuda_device_fails_clearly_without_gpu() -> None:
    if torch.cuda.is_available():
        assert resolve_device("cuda").type == "cuda"
    else:
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device("cuda")
    assert resolve_device("cpu").type == "cpu"


def test_cli_help() -> None:
    assert ml_main(["--help"]) == 0
    assert ml_main(["nope"]) == 2
