"""The slide-level HER2 model in the worker, with a tiny encoder in place of Phikon."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")

from torchvision.models import VisionTransformer  # noqa: E402

from ml import mil  # noqa: E402
from ml.worker import Her2MilModel, run  # noqa: E402
from tests.test_api import upload  # noqa: E402
from tests.test_worker import ROI, queue  # noqa: E402
from tests.conftest import write_pyramid_tiff  # noqa: E402

CLASSES = ["0", "1+", "2+", "3+"]


def tiny_vit(weights=None) -> VisionTransformer:
    return VisionTransformer(image_size=224, patch_size=56, num_layers=1, num_heads=1, hidden_dim=8, mlp_dim=8)


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(mil, "vit_b_16", tiny_vit)
    torch.manual_seed(0)
    encoder = tiny_vit()
    encoder.heads = torch.nn.Identity()
    path = tmp_path / "her2-mil.pt"
    torch.save(
        {"format": mil.BUNDLE_FORMAT, "model_version": "mil-test", "encoder": "phikon", "classes": CLASSES,
         "patch_size": 64, "target_mpp": 0.5, "pooling": "attention", "phikon": encoder.state_dict(),
         "models": [mil.MIL(8, 4, "attention").state_dict() for _ in range(2)],
         "normal_colours": torch.ones(mil.INK_BINS**2, dtype=torch.bool), "max_foreign": 0.02},
        path,
    )
    return path


@pytest.fixture
def slide_id(client: TestClient, tmp_path: Path) -> str:
    path = write_pyramid_tiff(tmp_path / "src" / "tissue.tif", tissue=[(0, 0, 4096, 3072)])
    return upload(client, path).json()["id"]


def test_mil_job(client: TestClient, slide_id: str, bundle: Path, settings, monkeypatch) -> None:
    model = Her2MilModel(bundle, "cpu", batch_size=8)
    job_id = queue(client, slide_id, ROI)
    # The first patch of every batch is "inked".
    encode = model.scorer.encode

    def with_ink(images):
        f, ink = encode(images)
        assert not ink.any()
        ink[0] = True
        return f, ink

    monkeypatch.setattr(model.scorer, "encode", with_ink)
    assert run(settings, model, once=True) == 1
    job = client.get(f"/api/analyses/{job_id}").json()
    assert job["status"] == "succeeded", job["error"]
    result = job["result"]
    assert result["model_version"] == "mil-test" and result["score"] in CLASSES
    assert result["score"] == max(result["probabilities"], key=result["probabilities"].get)
    assert sum(result["probabilities"].values()) == pytest.approx(1, abs=1e-3)
    assert (result["basis"], result["patch_count"], result["counted_patches"], result["ink_patches"]) == (
        "attention", 32, 28, 4)
    assert result["class_shares"] is None and result["min_share"] is None

    heatmap = client.get(f"/api/analyses/{job_id}/heatmap").json()
    assert len(heatmap["cells"]) == len(heatmap["attention"]) == 28
    assert max(heatmap["attention"]) == 1 and min(heatmap["attention"]) >= 0
    assert [0, 0] not in [c[:2] for c in heatmap["cells"]]
    assert client.get(f"/api/analyses/{job_id}/heatmap.png").status_code == 200


def test_only_ink_fails_clearly(client: TestClient, slide_id: str, bundle: Path, settings) -> None:
    model = Her2MilModel(bundle, "cpu", batch_size=8)
    model.scorer.normal[:] = False
    job_id = queue(client, slide_id, ROI)
    assert run(settings, model, once=True) == 1
    job = client.get(f"/api/analyses/{job_id}").json()
    assert job["status"] == "failed" and "ink" in job["error"]


def test_scorer_matches_the_training_code(bundle: Path) -> None:
    scorer = mil.MilScorer(bundle, torch.device("cpu"))
    x = torch.randn(20, 8)
    bags = mil.Bags(x[None, None], torch.ones(1, 20, dtype=torch.bool), np.zeros(1), np.zeros(1), np.zeros(1))
    expected = np.mean([mil.predict_bags(m, bags, np.array([0])) for m in scorer.models], 0)[0]
    result = scorer.score(x)
    assert result.probs == pytest.approx(expected, abs=1e-6)
    assert result.attention.sum() == pytest.approx(1, abs=1e-5) and result.patch_probs.shape == (20, 4)


def test_wrong_files_have_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="IHC_HER2_MIL_CHECKPOINT"):
        Her2MilModel(tmp_path / "no.pt", "cpu")
    torch.save({"format": 1}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not a HER2 MIL bundle"):
        Her2MilModel(tmp_path / "other.pt", "cpu")
