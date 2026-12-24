import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml import mil_labs  # noqa: E402
from ml.mil import MilConfig  # noqa: E402
from tests.test_mil_search import write  # noqa: E402


def test_choose_prefers_a_small_encoder_when_close() -> None:
    v = {"virchow2-both": {"encoder": "virchow2", "mean_qwk": 0.900}, "phikon-both": {"encoder": "phikon", "mean_qwk": 0.880},
         "pathryoshka-b-both": {"encoder": "pathryoshka-b", "mean_qwk": 0.892}}
    assert mil_labs.choose(v) == "pathryoshka-b-both"
    v["virchow2-both"]["mean_qwk"] = 0.91
    assert mil_labs.choose(v) == "virchow2-both"


def test_fit_and_pick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path / "adel", "phikon", 40, 0, True)
    write(tmp_path / "external", "phikon", 8, 3, False)
    for i, s in enumerate(mil_labs.SCANS):
        write(tmp_path / f"tum_{s}_patches", "phikon", 40, 5 + i, True)
    seen = []
    real = mil_labs.fit
    monkeypatch.setattr(mil_labs, "fit", lambda bags, index, *a: (seen.append((bags, index)), real(bags, index, *a))[1])
    config = MilConfig(folds=2, repeats=1, epochs=8, lr=2e-3)
    out = tmp_path / "out"
    mil_labs.fit_encoder("phikon", tmp_path / "adel", tmp_path / "tum", out, config, "cpu")
    # 8 of 40 slides of each lab are the test split: they are not even in the training bags.
    assert all(len(b.label) == 64 and "test" not in b.split for b, _ in seen)
    assert [index.max() >= 32 for _, index in seen] == [False, False, True, True]
    info = json.loads((out / "phikon-both" / "variant.json").read_text(encoding="utf-8"))
    assert info["cv"]["adel"]["n"] == info["cv"]["tum_at2"]["n"] == 32 and info["mean_qwk"] > 0.8

    args = (out, out / "phikon-adel", tmp_path / "adel", tmp_path / "tum", tmp_path / "external", "cpu")
    report = mil_labs.pick(*args)
    assert {k: v["n"] for k, v in report["final"].items() if k.startswith("selected/")} == {
        "selected/tum_gt450": 8, "selected/tum_at2": 8, "selected/adel": 8, "selected/external": 8}
    with pytest.raises(FileExistsError):
        mil_labs.pick(*args)


def test_scans_must_hold_the_same_patches(tmp_path: Path) -> None:
    write(tmp_path / "tum_gt450_patches", "phikon", 8, 0, True)
    write(tmp_path / "tum_at2_patches", "phikon", 8, 0, True)
    p = tmp_path / "tum_at2_patches" / "features" / "phikon.npz"
    data = dict(np.load(p))
    data["path"] = data["path"][::-1]
    np.savez(p, **data)
    with pytest.raises(ValueError):
        mil_labs.load_tum(tmp_path / "tum", "phikon", torch.device("cpu"))
