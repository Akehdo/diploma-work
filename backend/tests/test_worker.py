"""Analysis worker end to end on CPU with an untrained tiny checkpoint."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

torch = pytest.importorskip("torch")

from app.db import session_factory  # noqa: E402
from app.models import AnalysisJob  # noqa: E402
from ml.model import IMAGENET_MEAN, IMAGENET_STD, build_model, save_checkpoint  # noqa: E402
from ml.worker import Her2Model, claim_next, process_job, requeue_stale, run  # noqa: E402
from tests.conftest import write_pyramid_tiff, write_tiled_tiff  # noqa: E402
from tests.test_api import upload  # noqa: E402

# 1024 x 512 level-0 px at 0.25 mpp, tissue everywhere: 64 px patches at 0.5 mpp
# have a 128 px footprint -> an 8 x 4 grid of 32 patches.
ROI = {
    "name": "roi",
    "kind": "rectangle",
    "geometry": {"type": "Polygon", "coordinates": [[[512, 512], [1536, 512], [1536, 1024], [512, 1024], [512, 512]]]},
}


def meta(version: str, classes: list[str], patch_size: int = 64) -> dict:
    return {
        "model_version": version,
        "backbone": "resnet18",
        "classes": classes,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "patch_size": patch_size,
        "target_mpp": 0.5,
        "patch_spec": {"patch_size": patch_size, "target_mpp": 0.5, "min_tissue_fraction": 0.5, "stride": 32},
        "epoch": 1,
        "val_metrics": {},
    }


def fixed_output_model(classes: int, winner: int):
    """A network whose output ignores the input: class `winner` with p ~ 1."""
    model = build_model("resnet18", classes, pretrained=False)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.zero_()
        model.fc.bias[winner] = 10.0
    return model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("model") / "her2.pt"
    torch.manual_seed(0)
    save_checkpoint(path, build_model("resnet18", 4, pretrained=False), meta("her2-test", ["0", "1+", "2+", "3+"]))
    return path


@pytest.fixture(scope="module")
def tumor_checkpoints(tmp_path_factory) -> dict[str, Path]:
    """Tumour models that call everything tumour, nothing tumour, or use other patches."""
    root = tmp_path_factory.mktemp("tumor")
    classes = ["non_tumor", "tumor"]
    paths = {name: root / f"{name}.pt" for name in ("all", "none", "wrong_size")}
    save_checkpoint(paths["all"], fixed_output_model(2, 1), meta("tumor-all", classes))
    save_checkpoint(paths["none"], fixed_output_model(2, 0), meta("tumor-none", classes))
    save_checkpoint(paths["wrong_size"], fixed_output_model(2, 1), meta("tumor-256", classes, patch_size=256))
    return paths


@pytest.fixture
def model(checkpoint: Path) -> Her2Model:
    return Her2Model(checkpoint, device="cpu", batch_size=4)


@pytest.fixture
def slide_id(client: TestClient, tmp_path: Path) -> str:
    path = write_pyramid_tiff(tmp_path / "src" / "tissue.tif", tissue=[(0, 0, 4096, 3072)])
    res = upload(client, path)
    assert res.status_code == 201, res.text
    return res.json()["id"]


def queue(client: TestClient, slide_id: str, roi: dict = ROI) -> str:
    roi_id = client.post(f"/api/slides/{slide_id}/rois", json=roi).json()["id"]
    return client.post(f"/api/rois/{roi_id}/analyses", json={"kind": "her2"}).json()["id"]


def test_model_uses_training_patch_settings(model: Her2Model) -> None:
    assert (model.spec.patch_size, model.spec.target_mpp, model.spec.min_tissue_fraction) == (64, 0.5, 0.5)
    assert model.spec.stride is None  # inference grid has no overlap
    assert model.version == "her2-test"
    assert model.device.type == "cpu"


def test_job_runs_to_result_and_heatmap(client: TestClient, slide_id: str, model: Her2Model, settings) -> None:
    job_id = queue(client, slide_id)
    assert run(settings, model, once=True) == 1

    job = client.get(f"/api/analyses/{job_id}").json()
    assert job["status"] == "succeeded", job["error"]
    assert job["model_version"] == "her2-test"
    assert (job["patches_done"], job["patches_total"], job["progress"]) == (32, 32, 1.0)
    result = job["result"]
    assert result["score"] in ("0", "1+", "2+", "3+")
    assert result["patch_count"] == 32
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    # No tumour model: every tissue patch counts.
    assert (result["basis"], result["counted_patches"], result["min_share"]) == ("all", 32, 0.1)
    assert (result["tumor_patches"], result["tumor_model_version"]) == (None, None)
    assert sum(result["class_shares"].values()) == pytest.approx(1.0, abs=1e-3)

    heatmap = client.get(f"/api/analyses/{job_id}/heatmap").json()
    assert (heatmap["origin_x"], heatmap["origin_y"], heatmap["step"], heatmap["footprint"]) == (512, 512, 128, 128)
    assert (heatmap["cols"], heatmap["rows"], heatmap["mpp"]) == (8, 4, 0.5)
    assert len(heatmap["cells"]) == 32
    assert {(c[0], c[1]) for c in heatmap["cells"]} == {(c, r) for c in range(8) for r in range(4)}
    assert all(len(c) == 6 and sum(c[2:]) == pytest.approx(1.0, abs=1e-3) for c in heatmap["cells"])
    assert heatmap["tumor"] is None

    png = client.get(f"/api/analyses/{job_id}/heatmap.png")
    assert png.headers["content-type"] == "image/png"
    image = Image.open(BytesIO(png.content))
    assert image.size == (8, 4) and image.mode == "RGBA"
    assert image.getpixel((0, 0))[3] > 0

    # Nothing left in the queue.
    assert run(settings, model, once=True) == 0


def test_cancel_stops_within_one_batch(client: TestClient, slide_id: str, model: Her2Model) -> None:
    job_id = queue(client, slide_id)
    original = model.predict_roi
    batches = []

    def predict_roi(path, geometry, on_batch):
        def hook(done: int, total: int) -> None:
            batches.append(done)
            if len(batches) == 2:  # one batch of 4 patches is done
                assert client.post(f"/api/analyses/{job_id}/cancel").json()["cancel_requested"]
            on_batch(done, total)

        return original(path, geometry, hook)

    model.predict_roi = predict_roi
    sessions = session_factory()
    with sessions() as db:
        job = claim_next(db)
        assert job.id == job_id and job.status == "running"
        assert process_job(db, job, model) == "canceled"

    job = client.get(f"/api/analyses/{job_id}").json()
    assert job["status"] == "canceled"
    assert (job["patches_done"], job["patches_total"]) == (4, 32)
    assert job["result"] is None


def test_failure_is_recorded_and_worker_continues(
    client: TestClient, tmp_path: Path, slide_id: str, model: Her2Model, settings
) -> None:
    # A slide without mpp cannot be resampled to the model's 0.5 um/px.
    flat = upload(client, write_tiled_tiff(tmp_path / "src" / "flat.tif")).json()["id"]
    small = {**ROI, "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [600, 0], [600, 400], [0, 400], [0, 0]]]}}
    bad = queue(client, flat, small)
    good = queue(client, slide_id)

    assert run(settings, model, once=True) == 2
    failed = client.get(f"/api/analyses/{bad}").json()
    assert failed["status"] == "failed"
    assert "no mpp" in failed["error"]
    assert client.get(f"/api/analyses/{good}").json()["status"] == "succeeded"


def test_roi_without_tissue_fails_clearly(client: TestClient, tmp_path: Path, model: Her2Model, settings) -> None:
    empty = upload(client, write_pyramid_tiff(tmp_path / "src" / "glass.tif")).json()["id"]
    job_id = queue(client, empty)
    run(settings, model, once=True)
    job = client.get(f"/api/analyses/{job_id}").json()
    assert job["status"] == "failed" and "no tissue" in job["error"]


def test_stale_running_jobs_are_requeued(client: TestClient, slide_id: str) -> None:
    job_id = queue(client, slide_id)
    sessions = session_factory()
    with sessions() as db:
        claim_next(db)
    assert client.get(f"/api/analyses/{job_id}").json()["status"] == "running"
    assert requeue_stale(sessions) == 1
    with sessions() as db:
        assert db.get(AnalysisJob, job_id).status == "queued"


def test_missing_checkpoint_has_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="IHC_HER2_CHECKPOINT"):
        Her2Model(tmp_path / "none.pt", device="cpu")


def test_tumour_model_selects_the_patches_that_count(
    client: TestClient, slide_id: str, checkpoint: Path, tumor_checkpoints: dict[str, Path], settings
) -> None:
    model = Her2Model(checkpoint, device="cpu", batch_size=8, tumor_checkpoint=tumor_checkpoints["all"])
    assert model.tumor_version == "tumor-all"
    job_id = queue(client, slide_id)
    run(settings, model, once=True)

    result = client.get(f"/api/analyses/{job_id}").json()["result"]
    assert (result["basis"], result["tumor_patches"], result["counted_patches"]) == ("tumor", 32, 32)
    assert result["tumor_model_version"] == "tumor-all"
    heatmap = client.get(f"/api/analyses/{job_id}/heatmap").json()
    assert len(heatmap["tumor"]) == len(heatmap["cells"]) == 32
    assert min(heatmap["tumor"]) > 0.99 and heatmap["tumor_threshold"] == 0.5


def test_no_tumour_found_is_flagged(
    client: TestClient, slide_id: str, checkpoint: Path, tumor_checkpoints: dict[str, Path], settings
) -> None:
    model = Her2Model(checkpoint, device="cpu", batch_size=8, tumor_checkpoint=tumor_checkpoints["none"])
    job_id = queue(client, slide_id)
    run(settings, model, once=True)

    result = client.get(f"/api/analyses/{job_id}").json()["result"]
    assert (result["basis"], result["tumor_patches"], result["counted_patches"]) == ("no_tumor", 0, 32)
    # Ignored patches are faint in the PNG overlay.
    png = Image.open(BytesIO(client.get(f"/api/analyses/{job_id}/heatmap.png").content))
    assert png.getpixel((0, 0))[3] == 40


def test_tumour_model_must_share_the_grid(checkpoint: Path, tumor_checkpoints: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="one grid"):
        Her2Model(checkpoint, device="cpu", tumor_checkpoint=tumor_checkpoints["wrong_size"])
    with pytest.raises(ValueError, match="not a tumour model"):
        Her2Model(checkpoint, device="cpu", tumor_checkpoint=checkpoint)
    with pytest.raises(FileNotFoundError):
        Her2Model(checkpoint, device="cpu", tumor_checkpoint=checkpoint.with_name("none.pt"))
