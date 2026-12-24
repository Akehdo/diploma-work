"""Analysis worker: takes queued jobs from the database and runs the models.

    python -m ml worker [--once] [--device cuda|cpu|auto]
                        [--mil-checkpoint models/her2-mil.pt | --checkpoint models/her2.pt]
                        [--tumor-checkpoint models/tumor.pt | --no-tumor]
                        [--ki67-checkpoint models/ki67.pt]

Settings come from the same IHC_* variables as the API (database URL,
storage paths) plus IHC_HER2_MIL_CHECKPOINT, IHC_HER2_CHECKPOINT, IHC_TUMOR_CHECKPOINT,
IHC_KI67_CHECKPOINT, IHC_TUMOR_THRESHOLD, IHC_HER2_MIN_SHARE,
IHC_WORKER_DEVICE, IHC_WORKER_BATCH_SIZE and IHC_WORKER_POLL_SECONDS.
The worker takes the kinds of jobs it has a model for: "her2" with the HER2
checkpoint; "ki67", "er" and "pr" with the nucleus detector (ml/nuclei.py).

Ki-67: the ROI is read on the same 0.5 um/px grid, each patch with a margin
so nuclei on patch borders are seen whole; a nucleus is kept by the patch
whose core holds it and only inside the ROI. The score is the Ki-67 index,
positive / all detected tumour nuclei.

ER / PR: the same detector finds the nuclei; each is called negative, weak,
moderate or strong by its DAB density and the score is the Allred score
(proportion + intensity, 0-8; positive from 3), see ml/allred.py.

Ki-67, ER and PR leave out patches with surgical margin ink, see ml/nuclei_ink.py.

HER2 is scored by the slide-level model (ml/mil.py) when its file is there:
patches with surgical margin ink are left out, and attention over the rest
gives one score for the ROI. Without it the patch classifier is used:
every patch of the ROI goes through the HER2 model and, when its checkpoint
is there, through the tumour model on the same grid. The ROI score follows
the 10 % rule over the tumour patches (see ml/scoring.py); without a tumour
model it is computed over all tissue patches.

The model is loaded once per process. A job reads its ROI snapshot in
batches of patches; progress is written after each batch and a cancel request
is honoured before the next one, so a cancel stops within one batch. One
worker per GPU is assumed: on start, jobs left "running" by a crashed worker
are queued again.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from openslide import OpenSlide
from PIL import Image
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db import init_engine, session_factory
from app.models import AnalysisJob, AnalysisResult
from app.patches import PatchGrid, PatchRef, PatchSpec, _flatten, iter_batches, plan_patches, roi_ring
from ml.model import Normalize, load_checkpoint, resolve_device, to_tensor_batch
from ml.nuclei_ink import INK_ONLY, has_ink, load_colours
from ml.scoring import score_roi

log = logging.getLogger("ml.worker")


class Canceled(Exception):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def spec_from_checkpoint(meta: dict) -> PatchSpec:
    """Patch settings the model was trained with; ROI filtering keeps defaults."""
    known = {f.name for f in fields(PatchSpec)}
    stored = {k: v for k, v in (meta.get("patch_spec") or {}).items() if k in known}
    if meta.get("patch_size"):
        stored["patch_size"] = meta["patch_size"]
    if "target_mpp" in meta:
        stored["target_mpp"] = meta["target_mpp"]
    # Inference covers the ROI on a regular grid; no overlap.
    stored.pop("stride", None)
    return PatchSpec(**stored)


@dataclass
class Prediction:
    score: str
    probabilities: dict[str, float]
    patch_count: int
    heatmap: dict
    # How the score was reached: basis, class shares, tumour patch count...
    summary: dict


class _Classifier:
    """A checkpoint on the device with its input normalisation."""

    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        self.model, self.meta = load_checkpoint(checkpoint, device)
        norm = self.meta["normalization"]
        self.normalize = Normalize(norm["mean"], norm["std"]).to(device)
        self.classes: list[str] = list(self.meta["classes"])
        self.version: str = self.meta["model_version"]

    def probabilities(self, x: torch.Tensor) -> np.ndarray:
        with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
            logits = self.model(self.normalize(x))
        return torch.softmax(logits.float(), dim=1).cpu().numpy()


class Her2Model:
    """HER2 checkpoint, optional tumour checkpoint, and how to score one ROI."""

    kind = "her2"

    def __init__(
        self,
        checkpoint: Path,
        device: str = "auto",
        batch_size: int = 64,
        tumor_checkpoint: Path | None = None,
        tumor_threshold: float = 0.5,
        min_share: float = 0.10,
    ) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"HER2 checkpoint {checkpoint} not found. Copy runs/<version>/best.pt there "
                "or set IHC_HER2_CHECKPOINT."
            )
        self.device = resolve_device(device)
        self.her2 = _Classifier(checkpoint, self.device)
        self.meta = self.her2.meta
        self.classes = self.her2.classes
        self.spec = spec_from_checkpoint(self.meta)
        self.batch_size = batch_size
        self.version = self.her2.version
        self.tumor_threshold = tumor_threshold
        self.min_share = min_share
        self.tumor: _Classifier | None = None
        self.tumor_index = 0
        if tumor_checkpoint is not None:
            self._load_tumor(tumor_checkpoint)

    def _load_tumor(self, checkpoint: Path) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Tumour checkpoint {checkpoint} not found")
        tumor = _Classifier(checkpoint, self.device)
        if "tumor" not in tumor.classes:
            raise ValueError(f"{checkpoint} has classes {tumor.classes}, not a tumour model")
        spec = spec_from_checkpoint(tumor.meta)
        if (spec.patch_size, spec.target_mpp) != (self.spec.patch_size, self.spec.target_mpp):
            raise ValueError(
                f"Tumour model patches are {spec.patch_size} px @ {spec.target_mpp} um/px, HER2 model "
                f"patches {self.spec.patch_size} px @ {self.spec.target_mpp} um/px; both must run on one grid"
            )
        self.tumor = tumor
        self.tumor_index = tumor.classes.index("tumor")

    @property
    def tumor_version(self) -> str | None:
        return self.tumor.version if self.tumor else None

    @torch.no_grad()
    def predict_roi(
        self,
        slide_path: Path,
        geometry: dict,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> Prediction:
        """Score an ROI. `on_batch(done, total)` runs before every batch and may raise Canceled."""
        with OpenSlide(str(slide_path)) as slide:
            grid = plan_patches(slide, roi_ring(geometry), self.spec)
            total = len(grid)
            cells: list[list[float]] = []
            her2_probs: list[np.ndarray] = []
            tumor_probs: list[np.ndarray] = []
            done = 0
            for refs, batch in iter_batches(slide, grid, self.batch_size):
                if on_batch:
                    on_batch(done, total)
                x = to_tensor_batch(batch).to(self.device, non_blocking=True)
                probs = self.her2.probabilities(x)
                her2_probs.append(probs)
                if self.tumor is not None:
                    tumor_probs.append(self.tumor.probabilities(x)[:, self.tumor_index])
                for ref, p in zip(refs, probs):
                    cells.append([ref.col, ref.row, *(round(float(v), 4) for v in p)])
                done += len(refs)
            if on_batch:
                on_batch(done, total)

        if total == 0:
            raise ValueError("The ROI has no tissue patches to analyse")
        tumor = np.concatenate(tumor_probs) if self.tumor is not None else None
        result = score_roi(np.concatenate(her2_probs), self.classes, tumor, self.tumor_threshold, self.min_share)
        plan = grid.plan
        return Prediction(
            score=result.score,
            probabilities=result.probabilities,
            patch_count=total,
            heatmap={
                "classes": self.classes,
                "origin_x": grid.origin_x,
                "origin_y": grid.origin_y,
                "step": plan.step,
                "footprint": plan.footprint,
                "cols": grid.cols,
                "rows": grid.rows,
                "mpp": plan.mpp_x,
                "cells": cells,
                # P(tumour) per cell, in the order of `cells`.
                "tumor": [round(float(p), 4) for p in tumor] if tumor is not None else None,
                "tumor_threshold": self.tumor_threshold if tumor is not None else None,
            },
            summary={
                "rule": "share",
                "min_share": self.min_share,
                "basis": result.basis,
                "class_shares": result.class_shares,
                "counted_patches": result.counted,
                "tumor_model_version": self.tumor_version,
                "tumor_threshold": self.tumor_threshold if tumor is not None else None,
                "tumor_patches": int((tumor >= self.tumor_threshold).sum()) if tumor is not None else None,
            },
        )


class Her2MilModel:
    """Slide-level HER2 model (ml/mil.py): one score for the ROI by attention over its ink-free patches."""

    kind = "her2"

    def __init__(self, checkpoint: Path, device: str = "auto", batch_size: int = 64) -> None:
        from ml.mil import MilScorer

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"HER2 slide-level model {checkpoint} not found. Build it with `python -m ml mil export` "
                "or set IHC_HER2_MIL_CHECKPOINT."
            )
        self.device = resolve_device(device)
        self.scorer = MilScorer(checkpoint, self.device)
        self.classes: list[str] = list(self.scorer.meta["classes"])
        self.version: str = self.scorer.meta["model_version"]
        self.batch_size = batch_size
        self.spec = PatchSpec(patch_size=self.scorer.meta["patch_size"], target_mpp=self.scorer.meta["target_mpp"])

    @torch.no_grad()
    def predict_roi(
        self,
        slide_path: Path,
        geometry: dict,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> Prediction:
        kept: list[PatchRef] = []
        features: list[torch.Tensor] = []
        with OpenSlide(str(slide_path)) as slide:
            grid = plan_patches(slide, roi_ring(geometry), self.spec)
            total = len(grid)
            done = 0
            for refs, batch in iter_batches(slide, grid, self.batch_size):
                if on_batch:
                    on_batch(done, total)
                f, ink = self.scorer.encode(to_tensor_batch(batch).to(self.device, non_blocking=True))
                keep = np.flatnonzero(~ink)
                features.append(f[torch.as_tensor(keep, device=f.device)])
                kept += [refs[i] for i in keep]
                done += len(refs)
            if on_batch:
                on_batch(done, total)
        if total == 0:
            raise ValueError("The ROI has no tissue patches to analyse")
        if not kept:
            raise ValueError(INK_ONLY)

        result = self.scorer.score(torch.cat(features))
        # Relative to the most important patch, so the map does not fade on large ROIs.
        attention = result.attention / result.attention.max()
        plan = grid.plan
        return Prediction(
            score=self.classes[int(result.probs.argmax())],
            probabilities={c: round(float(p), 4) for c, p in zip(self.classes, result.probs)},
            patch_count=total,
            heatmap={
                "classes": self.classes,
                "origin_x": grid.origin_x,
                "origin_y": grid.origin_y,
                "step": plan.step,
                "footprint": plan.footprint,
                "cols": grid.cols,
                "rows": grid.rows,
                "mpp": plan.mpp_x,
                "cells": [[ref.col, ref.row, *(round(float(v), 4) for v in p)]
                          for ref, p in zip(kept, result.patch_probs)],
                "tumor": None,
                "tumor_threshold": None,
                "attention": [round(float(a), 4) for a in attention],
            },
            summary={
                "rule": "mil",
                "basis": "attention",
                "counted_patches": len(kept),
                "ink_patches": total - len(kept),
            },
        )


def points_in_polygon(points: np.ndarray, ring: Sequence[tuple[float, float]]) -> np.ndarray:
    """Even-odd rule: which (x, y) rows lie inside the polygon."""
    poly = np.asarray(ring, dtype=np.float64)
    if len(poly) > 1 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x1, y1 = poly[:, 0][None], poly[:, 1][None]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    crosses = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return ((crosses & (x < at)).sum(axis=1) % 2) == 1


def read_with_margin(slide: OpenSlide, grid: PatchGrid, ref: PatchRef, margin: int) -> np.ndarray:
    """The patch plus `margin` output pixels on every side, RGB uint8 (size + 2 margin)^2."""
    plan = grid.plan
    out = plan.patch_size + 2 * margin
    margin0 = round(margin * plan.footprint / plan.patch_size)
    read = round(out * plan.read_size / plan.patch_size)
    region = slide.read_region((ref.x - margin0, ref.y - margin0), plan.level, (read, read))
    image = _flatten(region)
    if read != out:
        image = image.resize((out, out), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


@dataclass
class _Nuclei:
    """Nuclei found over an ROI, level-0 px; `dab` only when asked for."""

    xy: np.ndarray
    cls: np.ndarray
    cell: np.ndarray  # index of the grid patch that holds each nucleus
    dab: np.ndarray | None
    grid: PatchGrid
    total: int
    ink: int  # patches left out because of surgical ink


class Ki67Model:
    """Nucleus detector (ml/nuclei.py) applied over an ROI; the score is the Ki-67 index."""

    kind = "ki67"
    # Context around every patch, output px; a multiple of 16 keeps the input a multiple of 32.
    margin = 32

    def __init__(self, checkpoint: Path, device: str = "auto", batch_size: int = 64) -> None:
        from ml import nuclei

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Ki-67 checkpoint {checkpoint} not found. Copy runs/<version>/best.pt of "
                "`python -m ml train-nuclei` there or set IHC_KI67_CHECKPOINT."
            )
        self._nuclei = nuclei
        self.device = resolve_device(device)
        self.model, self.meta = nuclei.load_checkpoint(checkpoint, self.device)
        norm = self.meta["normalization"]
        self.normalize = Normalize(norm["mean"], norm["std"]).to(self.device)
        self.classes: list[str] = list(self.meta["classes"])
        self.version: str = self.meta["model_version"]
        self.threshold = float(self.meta["threshold"])
        self.min_distance = int(self.meta["min_distance_px"])
        self.batch_size = max(1, batch_size // 4)  # inputs are larger than HER2 patches
        self.spec = PatchSpec(patch_size=256, target_mpp=float(self.meta["target_mpp"]))
        self.positive = len(self.classes) - 1
        self.colours = load_colours().to(self.device)

    @torch.no_grad()
    def _detect(
        self,
        slide_path: Path,
        geometry: dict,
        on_batch: Callable[[int, int], None] | None = None,
        dab_radius: float | None = None,
    ) -> _Nuclei:
        """Every nucleus inside the ROI outside patches with surgical ink; with `dab_radius` (output px)
        also its mean DAB density."""
        from ml.allred import WhitePoint, dab_of_nuclei, nucleus_density

        ring = roi_ring(geometry)
        m, size = self.margin, self.spec.patch_size
        points: list[np.ndarray] = []
        classes: list[np.ndarray] = []
        cell_of: list[np.ndarray] = []
        densities: list[np.ndarray] = []
        white = WhitePoint()
        with OpenSlide(str(slide_path)) as slide:
            grid = plan_patches(slide, ring, self.spec)
            total = len(grid)
            scale = grid.plan.footprint / size  # level-0 px per output px
            done = inked = 0
            for start in range(0, total, self.batch_size):
                if on_batch:
                    on_batch(done, total)
                refs = grid.patches[start : start + self.batch_size]
                batch = np.stack([read_with_margin(slide, grid, ref, m) for ref in refs])
                x = to_tensor_batch(batch).to(self.device, non_blocking=True)
                with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
                    logits = self.model(self.normalize(x))
                prob = torch.sigmoid(logits.float())
                ink = has_ink(x[:, :, m : m + size, m : m + size], self.colours)
                inked += int(ink.sum())
                for k, (ref, (xy, cls, _)) in enumerate(
                    zip(refs, self._nuclei.find_peaks(prob, self.threshold, self.min_distance))
                ):
                    if ink[k]:
                        continue
                    core = (xy[:, 0] >= m) & (xy[:, 0] < m + size) & (xy[:, 1] >= m) & (xy[:, 1] < m + size)
                    xy, cls = xy[core], cls[core]
                    if dab_radius is not None:
                        densities.append(nucleus_density(batch[k], xy, dab_radius))
                        white.add(batch[k][m : m + size, m : m + size])
                    xy = xy - m
                    level0 = np.c_[ref.x + (xy[:, 0] + 0.5) * scale, ref.y + (xy[:, 1] + 0.5) * scale]
                    points.append(level0)
                    classes.append(cls)
                    cell_of.append(np.full(len(cls), start + k))
                done += len(refs)
            if on_batch:
                on_batch(done, total)
        if total == 0:
            raise ValueError("The ROI has no tissue patches to analyse")
        if inked == total:
            raise ValueError(INK_ONLY)

        xy = np.concatenate(points) if points else np.zeros((0, 2))
        cls = np.concatenate(classes).astype(np.int64) if classes else np.zeros(0, np.int64)
        cell = np.concatenate(cell_of).astype(np.int64) if cell_of else np.zeros(0, np.int64)
        dab = None
        if dab_radius is not None:
            # The white point comes from the whole ROI, so the densities are finished after the last patch.
            dab = dab_of_nuclei(np.concatenate(densities) if densities else np.zeros((0, 3)), white.estimate())
        inside = points_in_polygon(xy, ring) if len(xy) else np.zeros(0, bool)
        if not inside.any():
            raise ValueError("No nuclei were found in the ROI")
        return _Nuclei(xy[inside], cls[inside], cell[inside], None if dab is None else dab[inside], grid, total,
                       inked)

    def _heatmap(self, found: _Nuclei, cls: np.ndarray, classes: list[str]) -> dict:
        """Share of nuclei per class in every patch that has some, and every nucleus as a point."""
        cells = []
        for i in np.unique(found.cell):
            ref = found.grid.patches[int(i)]
            in_cell = cls[found.cell == i]
            cells.append([ref.col, ref.row, *(round(float((in_cell == c).mean()), 4) for c in range(len(classes)))])
        grid, plan = found.grid, found.grid.plan
        return {
            "kind": "nuclei",
            "classes": classes,
            "origin_x": grid.origin_x,
            "origin_y": grid.origin_y,
            "step": plan.step,
            "footprint": plan.footprint,
            "cols": grid.cols,
            "rows": grid.rows,
            "mpp": plan.mpp_x,
            "cells": cells,
            "tumor": None,
            "tumor_threshold": None,
            "points": [[int(round(px)), int(round(py)), int(c)] for (px, py), c in zip(found.xy, cls)],
        }

    def predict_roi(
        self,
        slide_path: Path,
        geometry: dict,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> Prediction:
        found = self._detect(slide_path, geometry, on_batch)
        cls = found.cls
        counts = {name: int((cls == c).sum()) for c, name in enumerate(self.classes)}
        n = len(cls)
        index = counts[self.classes[self.positive]] / n
        return Prediction(
            score=f"{index * 100:.1f}%",
            probabilities={name: round(counts[name] / n, 4) for name in self.classes},
            patch_count=found.total,
            heatmap=self._heatmap(found, cls, self.classes),
            summary={
                "rule": "index",
                "basis": "all",
                "nuclei": counts,
                "index": round(index, 4),
                "counted_patches": found.total - found.ink,
                "ink_patches": found.ink,
                "threshold": self.threshold,
            },
        )


class AllredModel(Ki67Model):
    """ER or PR: the nucleus detector finds the nuclei, their DAB density gives the Allred score (ml/allred.py)."""

    def __init__(
        self,
        kind: str,
        checkpoint: Path | None = None,
        device: str = "auto",
        batch_size: int = 64,
        detector: Ki67Model | None = None,
    ) -> None:
        if kind not in ("er", "pr"):
            raise ValueError(f"Allred scoring is for ER and PR, not {kind!r}")
        if detector is not None:
            self.__dict__.update(detector.__dict__)  # same weights in memory, no second copy
        elif checkpoint is not None:
            super().__init__(checkpoint, device, batch_size)
        else:
            raise ValueError("Give the nucleus checkpoint or a loaded Ki67Model")
        self.kind = kind

    def predict_roi(
        self,
        slide_path: Path,
        geometry: dict,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> Prediction:
        from ml.allred import DISC_RADIUS_UM, INTENSITY_CLASSES, allred, intensity_class

        found = self._detect(slide_path, geometry, on_batch, dab_radius=DISC_RADIUS_UM / self.spec.target_mpp)
        assert found.dab is not None
        scored = allred(found.dab)
        cls = intensity_class(found.dab)
        classes = list(INTENSITY_CLASSES)
        n = len(cls)
        a = scored["allred"]
        sign = "+" if a["status"] == "positive" else "−"
        return Prediction(
            score=f"{a['total']}/8 ({sign})",
            probabilities={name: round(scored["nuclei"][name] / n, 4) for name in classes},
            patch_count=found.total,
            heatmap=self._heatmap(found, cls, classes),
            summary={
                "rule": "allred",
                "basis": "all",
                "nuclei": scored["nuclei"],
                "index": scored["index"],
                "allred": a,
                "counted_patches": found.total - found.ink,
                "ink_patches": found.ink,
                "threshold": self.threshold,
            },
        )


# ---------------------------------------------------------------------------
# Job queue in the database


def requeue_stale(sessions: sessionmaker[Session]) -> int:
    """Jobs a previous worker left running go back to the queue."""
    with sessions() as db:
        result = db.execute(
            update(AnalysisJob)
            .where(AnalysisJob.status == "running")
            .values(status="queued", started_at=None, patches_done=0)
        )
        db.commit()
        return result.rowcount or 0


def claim_next(db: Session, kinds: tuple[str, ...] = ("her2",)) -> AnalysisJob | None:
    """Atomically move the oldest queued job to running (safe with several workers)."""
    while True:
        job_id = db.scalar(
            select(AnalysisJob.id)
            .where(AnalysisJob.status == "queued", AnalysisJob.kind.in_(kinds))
            .order_by(AnalysisJob.created_at)
            .limit(1)
        )
        if job_id is None:
            return None
        claimed = db.execute(
            update(AnalysisJob)
            .where(AnalysisJob.id == job_id, AnalysisJob.status == "queued")
            .values(status="running", started_at=_now(), patches_done=0, error=None)
        )
        db.commit()
        if claimed.rowcount == 1:
            return db.get(AnalysisJob, job_id)
        # Someone else took it between the select and the update; try the next one.


AnalysisModel = Her2Model | Her2MilModel | Ki67Model


def _by_kind(models: AnalysisModel | Iterable[AnalysisModel]) -> dict[str, AnalysisModel]:
    if isinstance(models, (Her2Model, Her2MilModel, Ki67Model)):
        models = [models]
    return {m.kind: m for m in models}


def process_job(db: Session, job: AnalysisJob, model: AnalysisModel) -> str:
    """Run one claimed job to a final status and return it."""
    job.model_version = model.version
    db.commit()

    def on_batch(done: int, total: int) -> None:
        db.execute(
            update(AnalysisJob)
            .where(AnalysisJob.id == job.id)
            .values(patches_done=done, patches_total=total)
        )
        db.commit()
        if db.scalar(select(AnalysisJob.cancel_requested).where(AnalysisJob.id == job.id)):
            raise Canceled

    try:
        if job.slide is None:
            raise ValueError("The slide of this analysis was deleted")
        prediction = model.predict_roi(Path(job.slide.file_path), job.geometry, on_batch)
    except Canceled:
        db.refresh(job)
        job.status = "canceled"
        log.info("job %s canceled after %s patches", job.id, job.patches_done)
    except Exception as exc:  # recorded on the job, the worker keeps running
        db.rollback()
        db.refresh(job)
        job.status = "failed"
        job.error = f"{type(exc).__name__}: {exc}"[:2000]
        log.exception("job %s failed", job.id)
    else:
        db.refresh(job)
        job.result = AnalysisResult(
            model_version=model.version,
            score=prediction.score,
            probabilities=prediction.probabilities,
            patch_count=prediction.patch_count,
            heatmap=prediction.heatmap,
            summary=prediction.summary,
        )
        job.status = "succeeded"
        job.patches_done = job.patches_total = prediction.patch_count
        log.info("job %s: %s %s over %s of %s patches (%s)", job.id, job.kind, prediction.score,
                 prediction.summary["counted_patches"], prediction.patch_count, prediction.summary["basis"])
    job.finished_at = _now()
    db.commit()
    return job.status


def run(settings: Settings, models: AnalysisModel | Iterable[AnalysisModel], once: bool = False) -> int:
    """Process jobs until interrupted (or until the queue is empty with once=True).

    Only jobs of the kinds there is a model for are taken; others stay queued.
    """
    by_kind = _by_kind(models)
    sessions = session_factory()
    requeued = requeue_stale(sessions)
    if requeued:
        log.warning("re-queued %s job(s) left running by a previous worker", requeued)
    processed = 0
    while True:
        with sessions() as db:
            job = claim_next(db, tuple(by_kind))
            if job is not None:
                log.info("job %s: %s on ROI %r of slide %s", job.id, job.kind, job.roi_name, job.slide_id)
                process_job(db, job, by_kind[job.kind])
                processed += 1
                continue
        if once:
            return processed
        time.sleep(settings.worker_poll_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="process queued jobs and exit")
    parser.add_argument("--device", help="override IHC_WORKER_DEVICE")
    her2 = parser.add_mutually_exclusive_group()
    her2.add_argument("--mil-checkpoint", type=Path, help="override IHC_HER2_MIL_CHECKPOINT")
    her2.add_argument("--checkpoint", type=Path, help="use this patch classifier instead of the slide-level model")
    tumor = parser.add_mutually_exclusive_group()
    tumor.add_argument("--tumor-checkpoint", type=Path, help="override IHC_TUMOR_CHECKPOINT")
    tumor.add_argument("--no-tumor", action="store_true", help="score over all tissue patches")
    parser.add_argument("--ki67-checkpoint", type=Path, help="override IHC_KI67_CHECKPOINT")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    init_engine(settings.resolved_database_url)
    mil_checkpoint = None if args.checkpoint else (args.mil_checkpoint or settings.her2_mil_checkpoint)
    use_mil = mil_checkpoint is not None and (mil_checkpoint.is_file() or args.mil_checkpoint is not None)
    tumor_checkpoint = None if args.no_tumor or use_mil else (args.tumor_checkpoint or settings.tumor_checkpoint)
    if tumor_checkpoint is not None and not tumor_checkpoint.is_file():
        if args.tumor_checkpoint:
            log.error("Tumour checkpoint %s not found", tumor_checkpoint)
            return 1
        log.warning("no tumour model at %s: HER2 is scored over all tissue patches", tumor_checkpoint)
        tumor_checkpoint = None
    models: list[AnalysisModel] = []
    her2_checkpoint = args.checkpoint or settings.her2_checkpoint
    ki67_checkpoint = args.ki67_checkpoint or settings.ki67_checkpoint
    try:
        if use_mil:
            mil = Her2MilModel(mil_checkpoint, args.device or settings.worker_device, settings.worker_batch_size)
            models.append(mil)
            log.info("HER2 slide-level model %s on %s, patches %s px @ %s um/px", mil.version, mil.device,
                     mil.spec.patch_size, mil.spec.target_mpp)
        elif her2_checkpoint.is_file() or args.checkpoint:
            model = Her2Model(
                her2_checkpoint,
                args.device or settings.worker_device,
                settings.worker_batch_size,
                tumor_checkpoint=tumor_checkpoint,
                tumor_threshold=settings.tumor_threshold,
                min_share=settings.her2_min_share,
            )
            models.append(model)
            log.info("HER2 model %s on %s, patches %s px @ %s um/px", model.version, model.device,
                     model.spec.patch_size, model.spec.target_mpp)
            if model.tumor is not None:
                log.info("tumour model %s, threshold %s; HER2 by the %d %% rule over tumour patches",
                         model.tumor_version, model.tumor_threshold, round(model.min_share * 100))
        else:
            log.warning("no HER2 model at %s: HER2 jobs stay queued", her2_checkpoint)
        if ki67_checkpoint is not None and (ki67_checkpoint.is_file() or args.ki67_checkpoint):
            ki67 = Ki67Model(ki67_checkpoint, args.device or settings.worker_device, settings.worker_batch_size)
            models.append(ki67)
            models += [AllredModel(kind, detector=ki67) for kind in ("er", "pr")]
            log.info("Ki-67 model %s on %s, threshold %s; ER / PR by the Allred score on the same detector",
                     ki67.version, ki67.device, ki67.threshold)
        else:
            log.warning("no Ki-67 model at %s: Ki-67, ER and PR jobs stay queued", ki67_checkpoint)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    if not models:
        log.error("No model to run: copy a HER2 (models/her2-mil.pt or models/her2.pt) or Ki-67 (models/ki67.pt) checkpoint")
        return 1
    try:
        count = run(settings, models, once=args.once)
    except KeyboardInterrupt:
        return 0
    if args.once:
        log.info("processed %s job(s)", count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
