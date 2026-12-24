"""ER / PR Allred score from the nucleus detector and the DAB density of each nucleus.

    python -m ml allred-eval [--data ../ternopil/raw/dataset_images_AHIHCI]
                             [--checkpoint ../models/ki67.pt] [--out ../runs/allred-ternopil-2]
    python -m ml allred-eval --bcdata ../data/bcdata_nuclei [--checkpoint ...] --out ../runs/allred-bcdata

ER and PR, like Ki-67, stain nuclei brown (DAB) over a blue haematoxylin
counterstain, so the Ki-67 nucleus detector (ml/nuclei.py) is reused to find
the nuclei. Its positive / negative head was trained on Ki-67 of one lab
(BCData) and does not carry over to ER / PR fields of other labs, where the
brown is often mixed with dark haematoxylin; so whether a nucleus is positive,
and how strongly, is read from the stain itself:

* the DAB channel is separated by colour deconvolution with the H-DAB stain
  vectors of Ruifrok & Johnston (2001), as optical density (log10) against
  the white point, the mean of the brightest 2 % of pixels of the image or ROI;
* DAB over dense haematoxylin looks blue-black, and the deconvolution gives it
  almost entirely to haematoxylin. Total density above what negative nuclei of
  BCData reach (``COUNTERSTAIN_LIMIT``) is therefore counted as DAB;
* each nucleus gets the mean DAB density in a disc of ``DISC_RADIUS_UM``
  around its centre and is called negative, weak, moderate or strong by fixed
  thresholds from IHC Profiler (Varghese et al., PLoS One 2014,
  doi:10.1371/journal.pone.0096801). Its zones on the 8-bit DAB image,
  negative 181-255, weak 121-180, moderate 61-120, strong 0-60, are DAB
  densities of log10(255 / 181) = 0.149, log10(255 / 121) = 0.324 and
  log10(255 / 61) = 0.621. They were not tuned on the evaluation data.
  On BCData (Ki-67) the lowest one calls 12 % of the negative nuclei positive
  and 0.44 separates best, but Ki-67 there is stained strongly, so BCData
  cannot tell where weak ER / PR staining begins, and 0.44 would drop it;
* Allred (Allred et al., Mod Pathol 1998): proportion score PS 0-5 from the
  share of positive nuclei (0, <1 %, 1-10 %, 11-33 %, 34-66 %, >66 %; below
  1 % is taken as none here, see ``MIN_POSITIVE_SHARE``),
  intensity score IS 0-3 from the median DAB density of the positive nuclei
  (0 when there are none), total = PS + IS; ER / PR positive when total >= 3.

``allred-eval`` checks this against the pathologists' case-level scores of the
Ternopil dataset (Berezsky et al., Data 2026, doi:10.5281/zenodo.21487212,
CC BY-NC 4.0): 11 cases, one 4096 x 3286 field per marker at x10 (0.254 um/px)
or x20 (0.127 um/px), with a mask of the tumour cells drawn by an expert. Each
field is scored twice: over all detected nuclei, and over the nuclei inside the
tumour mask (what a tumour filter would give). The Ki-67 field is scored too,
against the reported Ki-67 index. metrics.json compares three ways to call a
nucleus positive: the detector's class, the weak threshold, and 0.44. The pathologist's score describes the whole
case, one field may not.

Output: predictions.csv (one row per case, marker and variant), metrics.json,
and examples/<case>_<marker>.jpg with the detected nuclei drawn.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from app.config import REPO_ROOT
from ml.model import Normalize, resolve_device, to_tensor_batch
from ml.stains import STAINS, UNMIX

INTENSITY_CLASSES = ("negative", "weak", "moderate", "strong")
# Lower DAB density of weak, moderate and strong (IHC Profiler zones, see above).
DAB_THRESHOLDS = tuple(round(math.log10(255 / v), 3) for v in (181, 121, 61))
# Total optical density (R + G + B) that haematoxylin alone reaches: 99th percentile of the
# negative nuclei of BCData train + val (`allred-eval --bcdata`). What is above it is DAB.
COUNTERSTAIN_LIMIT = 1.46
# Ki-67 positive from this DAB density: best macro F1 on the labelled nuclei of BCData train + val.
KI67_THRESHOLD = 0.44
# Total optical density of one unit of DAB.
_DAB_TOTAL = float(STAINS[1].sum())
# A smaller share of positive nuclei is taken as none: ASCO/CAP call ER / PR negative below 1 %,
# and single false detections among thousands of nuclei would otherwise give PS 1 plus an intensity.
MIN_POSITIVE_SHARE = 0.01
# Inside the nucleus around its centre; nuclei are ~6-10 um across.
DISC_RADIUS_UM = 2.0
# Fields of the Ternopil dataset (Berezsky et al., 2026, section 2).
TERNOPIL_MPP = {"x10": 0.254, "x20": 0.127}
WHITE = (255.0, 255.0, 255.0)


def estimate_background(rgb: np.ndarray, top: float = 0.02) -> tuple[float, float, float]:
    """White point of a camera field: mean colour of its brightest `top` share of pixels (the glass)."""
    flat = rgb.reshape(-1, 3).astype(np.float32)
    brightness = flat.sum(axis=1)
    cut = np.quantile(brightness, 1 - top)
    return tuple(float(v) for v in np.clip(flat[brightness >= cut].mean(axis=0), 1, 255))


def stain_rgb(hematoxylin: float = 0.0, dab: float = 0.0) -> tuple[int, int, int]:
    """RGB of a pixel with these stain densities on white glass (the inverse of the deconvolution)."""
    od = hematoxylin * STAINS[0] + dab * STAINS[1]
    return tuple(int(round(v)) for v in 255 * 10 ** (-od))


class WhitePoint:
    """The same estimate over many patches of a slide, without keeping their pixels."""

    def __init__(self) -> None:
        self.count = np.zeros(766, np.int64)
        self.sums = np.zeros((766, 3), np.float64)

    def add(self, rgb: np.ndarray) -> None:
        flat = rgb.reshape(-1, 3)
        level = flat.sum(axis=1, dtype=np.int64)
        self.count += np.bincount(level, minlength=766)
        for c in range(3):
            self.sums[:, c] += np.bincount(level, weights=flat[:, c], minlength=766)

    def estimate(self, top: float = 0.02) -> tuple[float, float, float]:
        total = self.count.sum()
        if total == 0:
            return WHITE
        above = np.cumsum(self.count[::-1])[::-1]  # pixels at this brightness or more
        cut = int(np.flatnonzero(above >= top * total).max())
        return tuple(float(v) for v in np.clip(self.sums[cut:].sum(axis=0) / above[cut], 1, 255))


def nucleus_density(rgb: np.ndarray, xy: np.ndarray, radius: float) -> np.ndarray:
    """(n, 3) mean optical density per channel in a disc around each nucleus, against 255."""
    od = -np.log10(np.clip(rgb.astype(np.float32), 1, None) / 255)
    return np.stack([disc_means(od[..., c], xy, radius) for c in range(3)], axis=1)


def dab_of_nuclei(density: np.ndarray, background: tuple[float, float, float] = WHITE) -> np.ndarray:
    """DAB density of each nucleus from `nucleus_density` and the white point of the image.

    DAB under heavy haematoxylin looks blue-black, and colour deconvolution
    gives nearly all of it to haematoxylin. A nucleus darker than haematoxylin
    alone gets is therefore stained by DAB too: the excess counts as DAB.
    """
    od = np.clip(density + np.log10(np.asarray(background, dtype=np.float64) / 255), 0, None)
    unmixed = od @ UNMIX[:, 1]
    excess = (od.sum(axis=1) - COUNTERSTAIN_LIMIT) / _DAB_TOTAL
    return np.clip(np.maximum(unmixed, excess), 0, None)


def disc_means(image: np.ndarray, xy: np.ndarray, radius: float) -> np.ndarray:
    """Mean of a 2-D image in a disc around each (x, y) point; points near the border use what is inside."""
    if len(xy) == 0:
        return np.zeros(0, np.float32)
    r = max(1, int(round(radius)))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    inside = dx**2 + dy**2 <= radius**2 + 1e-6
    dx, dy = dx[inside], dy[inside]
    h, w = image.shape
    px = np.rint(xy[:, 0]).astype(np.int64)[:, None] + dx[None]
    py = np.rint(xy[:, 1]).astype(np.int64)[:, None] + dy[None]
    valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    values = image[np.clip(py, 0, h - 1), np.clip(px, 0, w - 1)]
    return ((values * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)).astype(np.float32)


def intensity_class(dab: np.ndarray, thresholds: tuple[float, ...] = DAB_THRESHOLDS) -> np.ndarray:
    """0 negative, 1 weak, 2 moderate, 3 strong from the DAB density of each nucleus."""
    dab = np.asarray(dab)
    return sum((dab >= t).astype(np.int64) for t in thresholds)


def proportion_score(fraction: float) -> int:
    """Allred PS from the share of positive tumour cells."""
    percent = fraction * 100
    if fraction <= 0:
        return 0
    if percent < 1:
        return 1
    if percent <= 10:
        return 2
    if percent <= 33:
        return 3
    if percent <= 66:
        return 4
    return 5


def allred(dab: np.ndarray, thresholds: tuple[float, ...] = DAB_THRESHOLDS) -> dict:
    """Allred score of a set of nuclei from the DAB density of each one."""
    dab = np.asarray(dab, dtype=np.float64)
    n = len(dab)
    if n == 0:
        raise ValueError("No nuclei to score")
    classes = intensity_class(dab, thresholds)
    positive = dab[classes > 0]
    fraction = len(positive) / n
    if fraction < MIN_POSITIVE_SHARE:
        ps, median, is_ = 0, 0.0, 0
    else:
        ps = proportion_score(fraction)
        median = float(np.median(positive))
        is_ = int(intensity_class(np.array([median]), thresholds)[0])
    total = ps + is_
    return {
        "nuclei": {name: int((classes == c).sum()) for c, name in enumerate(INTENSITY_CLASSES)},
        "index": round(fraction, 4),
        "allred": {
            "proportion_score": ps,
            "intensity_score": is_,
            "total": total,
            "status": "positive" if total >= 3 else "negative",
            "median_dab": round(median, 4),
            "dab_thresholds": list(thresholds),
        },
    }


# ---------------------------------------------------------------------------
# Detection on an image in memory (the worker reads slides itself)


@dataclass
class Detection:
    xy: np.ndarray  # (n, 2) px of the image at the detector's resolution
    cls: np.ndarray  # the detector's own class, 0 negative / 1 positive (not used for the score)
    dab: np.ndarray  # DAB density per nucleus


class ImageDetector:
    """The nucleus checkpoint applied to an RGB image in tiles with a margin, like the worker does on slides."""

    margin = 32
    size = 256

    def __init__(self, checkpoint: Path, device: str = "auto", batch_size: int = 16) -> None:
        from ml import nuclei

        self._nuclei = nuclei
        self.device = resolve_device(device)
        self.model, self.meta = nuclei.load_checkpoint(checkpoint, self.device)
        norm = self.meta["normalization"]
        self.normalize = Normalize(norm["mean"], norm["std"]).to(self.device)
        self.version: str = self.meta["model_version"]
        self.target_mpp = float(self.meta["target_mpp"])
        self.threshold = float(self.meta["threshold"])
        self.min_distance = int(self.meta["min_distance_px"])
        self.batch_size = batch_size

    def resample(self, image: Image.Image, mpp: float) -> np.ndarray:
        scale = mpp / self.target_mpp
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        return np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)

    @torch.no_grad()
    def detect(self, rgb: np.ndarray, background: tuple[float, float, float] = WHITE) -> Detection:
        """Nuclei of an RGB image already at ``target_mpp``; DAB against the given white point."""
        m, s = self.margin, self.size
        h, w = rgb.shape[:2]
        rows, cols = math.ceil(h / s), math.ceil(w / s)
        padded = np.full((rows * s + 2 * m, cols * s + 2 * m, 3), 255, np.uint8)
        padded[m : m + h, m : m + w] = rgb
        radius = DISC_RADIUS_UM / self.target_mpp
        origins = [(c * s, r * s) for r in range(rows) for c in range(cols)]
        xys, classes = [], []
        for start in range(0, len(origins), self.batch_size):
            chunk = origins[start : start + self.batch_size]
            batch = np.stack([padded[y : y + s + 2 * m, x : x + s + 2 * m] for x, y in chunk])
            x = to_tensor_batch(batch).to(self.device)
            with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
                logits = self.model(self.normalize(x))
            peaks = self._nuclei.find_peaks(torch.sigmoid(logits.float()), self.threshold, self.min_distance)
            for (ox, oy), (xy, cls, _) in zip(chunk, peaks):
                core = (xy[:, 0] >= m) & (xy[:, 0] < m + s) & (xy[:, 1] >= m) & (xy[:, 1] < m + s)
                xys.append(xy[core] + [ox, oy])  # padded-image coordinates
                classes.append(cls[core])
        xy = np.concatenate(xys) if xys else np.zeros((0, 2))
        cls = np.concatenate(classes).astype(np.int64) if classes else np.zeros(0, np.int64)
        values = dab_of_nuclei(nucleus_density(padded, xy, radius), background)
        xy = xy - m
        keep = (xy[:, 0] < w) & (xy[:, 1] < h)
        return Detection(xy[keep], cls[keep], values[keep])


def score_detection(d: Detection) -> dict:
    return allred(d.dab)


# ---------------------------------------------------------------------------
# Evaluation on the Ternopil dataset

MARKERS = {"ER": "ER", "PR": "PR", "KI67": "Ki-67"}
COLORS = {0: (30, 136, 229), 1: (253, 216, 53), 2: (245, 124, 0), 3: (183, 28, 28)}


def read_cases(root: Path) -> list[dict]:
    cases = []
    for path in sorted(root.glob("ID*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cases.append({"id": data["case_id"], "assessment": data["diagnostic_assessment"], "images": data["images"]})
    if not cases:
        raise FileNotFoundError(f"No ID*.json case files in {root}")
    return cases


def _find(root: Path, relative: str) -> Path | None:
    """File of the case JSON; the archive spells some mask names in other case."""
    path = root / relative
    if path.is_file():
        return path
    lower = path.name.lower()
    if path.parent.is_dir():
        for p in path.parent.iterdir():
            if p.name.lower() == lower:
                return p
    return None


def _draw(rgb: np.ndarray, d: Detection, path: Path) -> None:
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    level = intensity_class(d.dab)
    for (x, y), c in zip(d.xy, level):
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=COLORS[int(c)], width=2)
    image.thumbnail((1400, 1400))
    image.save(path, quality=88)


def _metrics(rows: list[dict]) -> dict:
    out: dict = {}
    for marker in ("ER", "PR"):
        for variant in ("all", "tumor_mask"):
            sel = [r for r in rows if r["marker"] == marker and r["variant"] == variant]
            if not sel:
                continue
            t = {k: np.array([r[f"true_{k}"] for r in sel], dtype=float) for k in ("ps", "is", "total")}
            p = {k: np.array([r[f"pred_{k}"] for r in sel], dtype=float) for k in ("ps", "is", "total")}
            status = np.mean([r["true_status"] == r["pred_status"] for r in sel])
            out[f"{marker}/{variant}"] = {
                "cases": len(sel),
                "status_agreement": round(float(status), 3),
                "ps_exact": round(float(np.mean(t["ps"] == p["ps"])), 3),
                "ps_within_1": round(float(np.mean(np.abs(t["ps"] - p["ps"]) <= 1)), 3),
                "is_exact": round(float(np.mean(t["is"] == p["is"])), 3),
                "total_exact": round(float(np.mean(t["total"] == p["total"])), 3),
                "total_within_1": round(float(np.mean(np.abs(t["total"] - p["total"]) <= 1)), 3),
                "total_mae": round(float(np.mean(np.abs(t["total"] - p["total"]))), 3),
            }
    # Three ways to call a nucleus positive, against the reported percentage.
    methods = {"detector_class": "detector_positive_percent", "dab_weak": "pred_percent", "dab_ki67": "ki67_rule_percent"}
    for marker in MARKERS:
        for variant in ("all", "tumor_mask"):
            sel = [r for r in rows if r["marker"] == marker and r["variant"] == variant]
            if not sel:
                continue
            t = np.array([r["true_percent"] for r in sel], dtype=float)
            for name, column in methods.items():
                p = np.array([r[column] for r in sel], dtype=float)
                out.setdefault(f"{marker}/{variant}", {"cases": len(sel)})[f"percent_{name}"] = {
                    "mae": round(float(np.mean(np.abs(t - p))), 2), "bias": round(float(np.mean(p - t)), 2),
                    "r": _corr(t, p)}
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def evaluate(data: Path, checkpoint: Path, out: Path, device: str = "auto", markers=("ER", "PR", "KI67")) -> dict:
    detector = ImageDetector(checkpoint, device)
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples").mkdir(exist_ok=True)
    rows: list[dict] = []
    for case in read_cases(data):
        for marker in markers:
            name = MARKERS[marker]
            image_info = next((i for i in case["images"] if i["marker_name"] == name), None)
            truth = case["assessment"].get(name)
            if image_info is None or truth is None:
                continue
            path = _find(data, image_info["file_path"])
            if path is None:
                print(f"case {case['id']} {marker}: {image_info['file_path']} missing", file=sys.stderr)
                continue
            mpp = TERNOPIL_MPP[image_info["magnification"]]
            with Image.open(path) as im:
                rgb = detector.resample(im, mpp)
            background = estimate_background(rgb)
            d = detector.detect(rgb, background)
            variants = {"all": d}
            mask_path = _find(data, image_info.get("mask_path") or "")
            if mask_path is not None:
                with Image.open(mask_path) as mk:
                    mask = np.asarray(mk.convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)) > 0
                ix = np.clip(np.rint(d.xy).astype(int), 0, [rgb.shape[1] - 1, rgb.shape[0] - 1])
                inside = mask[ix[:, 1], ix[:, 0]] if len(ix) else np.zeros(0, bool)
                variants["tumor_mask"] = Detection(d.xy[inside], d.cls[inside], d.dab[inside])
            for variant, det in variants.items():
                try:
                    scored = score_detection(det)
                except ValueError:
                    continue
                a = scored["allred"]
                row = {
                    "case": case["id"],
                    "marker": marker,
                    "variant": variant,
                    "magnification": image_info["magnification"],
                    "nuclei": len(det.cls),
                    **{f"n_{k}": v for k, v in scored["nuclei"].items()},
                    "true_percent": truth.get("positive_cell_percentage"),
                    "pred_percent": round(scored["index"] * 100, 1),
                    "true_ps": truth.get("allred_proportion_score"),
                    "pred_ps": a["proportion_score"],
                    "true_is": truth.get("allred_intensity_score"),
                    "pred_is": a["intensity_score"],
                    "true_total": truth.get("allred_total_score"),
                    "pred_total": a["total"],
                    "true_status": truth.get("result"),
                    "pred_status": a["status"],
                    "median_dab": a["median_dab"],
                    "detector_positive_percent": round(float((det.cls == 1).mean()) * 100, 1),
                    "ki67_rule_percent": round(float((det.dab >= KI67_THRESHOLD).mean()) * 100, 1),
                    "background": "/".join(f"{v:.0f}" for v in background),
                }
                rows.append(row)
                print(
                    f"{case['id']} {marker:4} {variant:10} nuclei {row['nuclei']:5}  "
                    f"% {row['true_percent']!s:>4} -> {row['pred_percent']:5.1f}   "
                    f"Allred {row['true_total']!s:>4} -> {row['pred_total']} "
                    f"(PS {row['pred_ps']}, IS {row['pred_is']}, DAB {a['median_dab']:.2f})"
                )
            _draw(rgb, d, out / "examples" / f"{case['id']}_{marker}.jpg")
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "detector": detector.version,
        "dab_thresholds": list(DAB_THRESHOLDS),
        "disc_radius_um": DISC_RADIUS_UM,
        "data": str(data),
        "metrics": _metrics(rows),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


# ---------------------------------------------------------------------------
# Constants from BCData, and the three ways to call a nucleus positive on its test images


def calibrate(data: Path) -> dict:
    """COUNTERSTAIN_LIMIT and KI67_THRESHOLD from the labelled nuclei of BCData train + val."""
    from ml.nuclei import read_dataset

    rows, config = read_dataset(data)
    densities, labels = [], []
    for row in rows:
        if row["split"] not in ("train", "val") or not len(row["xy"]):
            continue
        with Image.open(data / row["path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        d = nucleus_density(rgb, row["xy"], DISC_RADIUS_UM / config["target_mpp"])
        white = np.asarray(estimate_background(rgb))
        densities.append(np.clip(d + np.log10(white / 255), 0, None))
        labels.append(row["cls"])
    od, y = np.concatenate(densities), np.concatenate(labels)
    limit = float(np.percentile(od.sum(axis=1)[y == 0], 99))
    dab = np.maximum(od @ UNMIX[:, 1], (od.sum(axis=1) - limit) / _DAB_TOTAL)

    def macro_f1(threshold: float) -> float:
        p = (dab >= threshold).astype(int)
        return float(np.mean([2 * ((y == c) & (p == c)).sum() / max((y == c).sum() + (p == c).sum(), 1) for c in (0, 1)]))

    grid = np.round(np.arange(0.10, 1.0, 0.01), 2)
    best = float(grid[int(np.argmax([macro_f1(t) for t in grid]))])
    return {
        "nuclei": len(y), "counterstain_limit": round(limit, 2), "ki67_threshold": best,
        "macro_f1": {str(t): round(macro_f1(t), 4) for t in (DAB_THRESHOLDS[0], best)},
        "negatives_called_positive": {str(t): round(float((dab[y == 0] >= t).mean()), 4) for t in (DAB_THRESHOLDS[0], best)},
    }


def evaluate_bcdata(data: Path, checkpoint: Path, device: str = "auto", shift: bool = False) -> dict:
    """Detected nuclei of BCData test, positive by the detector's class or by the DAB density.

    `shift` restains and rescans every image with a fixed random `lab_shift`.
    """
    from ml.nuclei import lab_shift, read_dataset, score_images

    generator = torch.Generator().manual_seed(1)

    detector = ImageDetector(checkpoint, device)
    rows, config = read_dataset(data)
    images: dict[str, list[dict]] = {"detector_class": [], "dab_weak": [], "dab_ki67": []}
    for row in (r for r in rows if r["split"] == "test"):
        with Image.open(data / row["path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        if shift:
            x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float()
            rgb = lab_shift(x, generator)[0].permute(1, 2, 0).round().byte().numpy()
        d = detector.detect(rgb, estimate_background(rgb))
        calls = {"detector_class": d.cls, "dab_weak": (d.dab >= DAB_THRESHOLDS[0]).astype(int),
                 "dab_ki67": (d.dab >= KI67_THRESHOLD).astype(int)}
        for name, cls in calls.items():
            images[name].append({"pred_xy": d.xy, "pred_cls": cls, "true_xy": row["xy"], "true_cls": row["cls"]})
    radius = float(detector.meta["match_radius_px"])
    return {name: score_images(v, config["classes"], radius) for name, v in images.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "ternopil" / "raw" / "dataset_images_AHIHCI",
                        help="unpacked dataset_images_AHIHCI folder (case JSON files, images/, masks/)")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "models" / "ki67.pt")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "allred-ternopil-2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--markers", nargs="+", default=["ER", "PR", "KI67"], choices=list(MARKERS))
    parser.add_argument("--bcdata", type=Path,
                        help="instead: fit the constants on BCData train + val (output of `ml prepare-bcdata`) "
                             "and compare the ways to call a nucleus positive on its test images")
    args = parser.parse_args(argv)
    if args.bcdata:
        report = {"calibration": calibrate(args.bcdata), "test": evaluate_bcdata(args.bcdata, args.checkpoint, args.device),
                  "test_shifted": evaluate_bcdata(args.bcdata, args.checkpoint, args.device, shift=True)}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "bcdata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["calibration"], indent=2))
        for split, name, m in ((s, k, v) for s in ("test", "test_shifted") for k, v in report[s].items()):
            print(f"{split:<13} {name:<15} macro F1 {m['macro_f1']:.3f}  " + "  ".join(
                f"{c} F1 {v['f1']:.3f}" for c, v in m["per_class"].items())
                + f"  index MAE {m['index_mae']:.3f} r {m['index_corr']:.3f}")
        return 0
    result = evaluate(args.data, args.checkpoint, args.out, args.device, tuple(args.markers))
    print(json.dumps(result["metrics"], indent=2))
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
