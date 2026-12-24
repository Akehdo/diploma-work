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


# ---------------------------------------------------------------------------
# Ki-67


RED_INK = (170, 5, 20)


def blob_slide(path: Path, centres: list[tuple[int, int, tuple[int, int, int]]],
               ink: tuple[int, int, int, int] | None = None) -> Path:
    """Pale tissue with dark discs (r = 12 level-0 px = 3 um) at the given level-0 centres;
    `ink` is a rectangle x0, y0, x1, y1 of red margin ink."""
    import numpy as np
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((3072, 4096, 3), (225, 215, 205), dtype=np.uint8)
    yy, xx = np.mgrid[-12:13, -12:13]
    disc = xx**2 + yy**2 <= 144
    for x, y, colour in centres:
        image[y - 12 : y + 13, x - 12 : x + 13][disc] = colour
    if ink:
        image[ink[1] : ink[3], ink[0] : ink[2]] = RED_INK
    with tifffile.TiffWriter(path) as tw:
        for level in range(3):
            f = 2**level
            px_per_cm = 1e4 / (0.25 * f)
            tw.write(np.ascontiguousarray(image[::f, ::f]), tile=(256, 256), photometric="rgb", compression="zlib",
                     subfiletype=0 if level == 0 else 1, resolution=(px_per_cm, px_per_cm),
                     resolutionunit="CENTIMETER")
    return path


class _OracleNet(torch.nn.Module):
    """Stands in for a trained detector: brown discs -> positive peaks, blue discs -> negative peaks."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Undo ImageNet normalisation back to 0..1 RGB.
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        rgb = x * std + mean
        r, b = rgb[:, 0:1], rgb[:, 2:3]
        dark = (rgb.mean(1, keepdim=True) < 0.6).float()
        brown, blue = dark * (r > b).float(), dark * (b >= r).float()
        # Disc of radius ~6 px at 0.5 um/px: a Gaussian-weighted mean has one peak, at the centre.
        g = torch.arange(-6, 7, dtype=torch.float32)
        g = torch.exp(-(g[:, None] ** 2 + g[None] ** 2) / (2 * 3.0**2))
        kernel = (g / g.sum())[None, None]
        conv = lambda m: torch.nn.functional.conv2d(m, kernel, padding=6)  # noqa: E731
        maps = torch.cat([conv(blue), conv(brown)], dim=1)
        return (maps - 0.5) * 20


@pytest.fixture(scope="module")
def ki67_checkpoint(tmp_path_factory) -> Path:
    from ml import nuclei

    path = tmp_path_factory.mktemp("ki67") / "ki67.pt"
    net = nuclei.NucleiNet("resnet18", 2, pretrained=False)
    nuclei.save_checkpoint(path, net, {
        "model_version": "ki67-test", "task": "nuclei", "marker": "ki67", "encoder": "resnet18",
        "classes": ["negative", "positive"], "target_mpp": 0.5,
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "min_distance_px": 6, "match_radius_px": 10.0, "threshold": 0.5, "epoch": 1,
    })
    return path


def test_ki67_job_counts_nuclei_inside_the_roi(client: TestClient, tmp_path: Path, ki67_checkpoint: Path,
                                               model: Her2Model, settings) -> None:
    from ml.worker import Ki67Model

    brown, blue = (120, 60, 25), (70, 90, 170)
    # ROI (512..1536, 512..1024). Inside: 3 positive, 5 negative, two of them on patch borders
    # (footprint 512 level-0 px: borders at x = 1024, y = 1024 is the ROI edge). Outside: 4 more.
    inside = [(700, 700, brown), (1024, 640, brown), (1300, 900, brown),
              (600, 600, blue), (900, 800, blue), (1100, 700, blue), (1400, 600, blue), (1020, 950, blue)]
    outside = [(300, 300, brown), (1700, 700, brown), (800, 1200, blue), (2000, 2000, blue)]
    path = blob_slide(tmp_path / "src" / "ki67.tif", inside + outside)
    slide_id = upload(client, path).json()["id"]
    roi_id = client.post(f"/api/slides/{slide_id}/rois", json=ROI).json()["id"]
    job_id = client.post(f"/api/rois/{roi_id}/analyses", json={"kind": "ki67"}).json()["id"]

    ki67 = Ki67Model(ki67_checkpoint, device="cpu", batch_size=8)
    ki67.model = _OracleNet()
    # A HER2-only worker leaves Ki-67 jobs alone.
    assert run(settings, model, once=True) == 0
    assert client.get(f"/api/analyses/{job_id}").json()["status"] == "queued"
    assert run(settings, [model, ki67], once=True) == 1

    job = client.get(f"/api/analyses/{job_id}").json()
    assert job["status"] == "succeeded", job["error"]
    assert job["kind"] == "ki67" and job["model_version"] == "ki67-test"
    result = job["result"]
    assert result["nuclei"] == {"negative": 5, "positive": 3}
    assert result["index"] == pytest.approx(3 / 8, abs=1e-3) and result["score"] == "37.5%"
    assert result["probabilities"] == {"negative": 0.625, "positive": 0.375}

    heatmap = client.get(f"/api/analyses/{job_id}/heatmap").json()
    assert heatmap["kind"] == "nuclei" and heatmap["classes"] == ["negative", "positive"]
    found = sorted((p[0], p[1], p[2]) for p in heatmap["points"])
    expected = sorted((x, y, 1 if c == brown else 0) for x, y, c in inside)
    assert len(found) == len(expected)
    for (fx, fy, fc), (ex, ey, ec) in zip(found, expected):
        assert abs(fx - ex) <= 4 and abs(fy - ey) <= 4 and fc == ec
    assert client.get(f"/api/analyses/{job_id}/heatmap.png").status_code == 200


class _AnyDiscNet(torch.nn.Module):
    """Stands in for the detector on ER / PR: a peak at every disc that differs from the pale tissue."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        rgb = x * std + mean
        tissue = torch.tensor([225, 215, 205], dtype=torch.float32).view(1, 3, 1, 1) / 255
        disc = ((rgb - tissue).abs().sum(1, keepdim=True) > 0.2).float()
        g = torch.arange(-6, 7, dtype=torch.float32)
        g = torch.exp(-(g[:, None] ** 2 + g[None] ** 2) / (2 * 3.0**2))
        conv = torch.nn.functional.conv2d(disc, (g / g.sum())[None, None], padding=6)
        # The detector's own class is not used for ER / PR.
        return (torch.cat([conv, torch.zeros_like(conv)], dim=1) - 0.5) * 20


def test_er_job_scores_allred_from_dab(client: TestClient, tmp_path: Path, ki67_checkpoint: Path, settings) -> None:
    from ml.allred import stain_rgb
    from ml.worker import AllredModel, Ki67Model

    strong, moderate, weak = stain_rgb(dab=0.9), stain_rgb(dab=0.55), stain_rgb(dab=0.35)
    hema = stain_rgb(hematoxylin=0.8)  # densities are read against the brightest tissue here, so they come out ~0.1 lower
    inside = [(700, 700, strong), (1300, 900, strong), (1024, 640, moderate), (900, 800, moderate),
              (1100, 700, weak), (600, 600, hema), (1400, 600, hema), (1020, 950, hema)]
    outside = [(300, 300, strong), (1700, 700, strong), (800, 1200, hema)]
    path = blob_slide(tmp_path / "src" / "er.tif", inside + outside)
    slide_id = upload(client, path).json()["id"]
    roi_id = client.post(f"/api/slides/{slide_id}/rois", json=ROI).json()["id"]
    er_id = client.post(f"/api/rois/{roi_id}/analyses", json={"kind": "er"}).json()["id"]

    ki67 = Ki67Model(ki67_checkpoint, device="cpu", batch_size=8)
    ki67.model = _AnyDiscNet()
    er, pr = AllredModel("er", detector=ki67), AllredModel("pr", detector=ki67)
    assert er.model is ki67.model and er.kind == "er" and ki67.kind == "ki67"
    assert run(settings, [ki67, er, pr], once=True) == 1

    job = client.get(f"/api/analyses/{er_id}").json()
    assert job["status"] == "succeeded", job["error"]
    assert job["kind"] == "er" and job["model_version"] == "ki67-test"
    result = job["result"]
    assert result["nuclei"] == {"negative": 3, "weak": 1, "moderate": 2, "strong": 2}
    assert result["index"] == pytest.approx(5 / 8, abs=1e-3)
    # 62.5 % positive -> PS 4; median positive DAB ~0.5 -> moderate, IS 2.
    assert result["allred"]["proportion_score"] == 4 and result["allred"]["intensity_score"] == 2
    assert result["allred"]["total"] == 6 and result["allred"]["status"] == "positive"
    assert result["score"] == "6/8 (+)"
    heatmap = client.get(f"/api/analyses/{er_id}/heatmap").json()
    assert heatmap["classes"] == ["negative", "weak", "moderate", "strong"]
    assert sorted(p[2] for p in heatmap["points"]) == [0, 0, 0, 1, 2, 2, 3, 3]
    assert client.get(f"/api/analyses/{er_id}/heatmap.png").status_code == 200
    with pytest.raises(ValueError):
        AllredModel("ki67", detector=ki67)


@pytest.mark.parametrize("kind", ["ki67", "er", "pr"])
def test_nuclei_in_surgical_ink_are_not_counted(client: TestClient, tmp_path: Path, ki67_checkpoint: Path,
                                                settings, kind: str) -> None:
    from ml.worker import AllredModel, Ki67Model

    brown, blue = (120, 60, 25), (70, 90, 170)
    # The ROI is two patches, x 512..1024 and 1024..1536; ink covers part of the right one.
    discs = [(700, 700, brown), (600, 600, blue), (900, 800, blue), (1100, 700, brown), (1400, 600, brown)]
    path = blob_slide(tmp_path / "src" / "ink.tif", discs, ink=(1200, 760, 1500, 1000))
    slide_id = upload(client, path).json()["id"]
    detector = Ki67Model(ki67_checkpoint, device="cpu", batch_size=8)
    detector.model = _OracleNet()
    model = detector if kind == "ki67" else AllredModel(kind, detector=detector)

    def analyse(roi: dict) -> dict:
        roi_id = client.post(f"/api/slides/{slide_id}/rois", json=roi).json()["id"]
        job_id = client.post(f"/api/rois/{roi_id}/analyses", json={"kind": kind}).json()["id"]
        assert run(settings, model, once=True) == 1
        return client.get(f"/api/analyses/{job_id}").json()

    job = analyse(ROI)
    assert job["status"] == "succeeded", job["error"]
    result = job["result"]
    assert (result["patch_count"], result["counted_patches"], result["ink_patches"]) == (2, 1, 1)
    assert sum(result["nuclei"].values()) == 3 and result["index"] == pytest.approx(1 / 3, abs=1e-3)
    points = client.get(f"/api/analyses/{job['id']}/heatmap").json()["points"]
    assert all(p[0] < 1024 for p in points)

    # Its right half alone: nothing is left to count.
    only_ink = {**ROI, "geometry": {"type": "Polygon", "coordinates": [
        [[1024, 512], [1536, 512], [1536, 1024], [1024, 1024], [1024, 512]]]}}
    job = analyse(only_ink)
    assert job["status"] == "failed" and "surgical ink" in job["error"]


def test_stained_nuclei_are_not_ink() -> None:
    from ml.nuclei_ink import has_ink, load_colours

    colours = {"brown": (120, 60, 25), "blue-black": (45, 40, 60), "haematoxylin": (110, 120, 165),
               "red ink": RED_INK, "blue ink": (10, 70, 180), "green ink": (20, 150, 110)}
    images = torch.zeros(len(colours), 3, 256, 256, dtype=torch.uint8) + 235
    for i, colour in enumerate(colours.values()):
        images[i, :, 64:192, 64:192] = torch.tensor(colour, dtype=torch.uint8)[:, None, None]
    ink = dict(zip(colours, has_ink(images, load_colours()).tolist()))
    assert ink == {name: name.endswith("ink") for name in colours}


def test_points_in_polygon() -> None:
    import numpy as np

    from ml.worker import points_in_polygon

    ring = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
    pts = np.array([[5, 5], [15, 5], [-1, 3], [9.9, 9.9]])
    assert points_in_polygon(pts, ring).tolist() == [True, False, False, True]
