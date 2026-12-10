"""Analysis worker: takes queued jobs from the database and runs the HER2 model.

    python -m ml worker [--once] [--device cuda|cpu|auto] [--checkpoint models/her2.pt]
                        [--tumor-checkpoint models/tumor.pt | --no-tumor]

Settings come from the same IHC_* variables as the API (database URL,
storage paths) plus IHC_HER2_CHECKPOINT, IHC_TUMOR_CHECKPOINT,
IHC_TUMOR_THRESHOLD, IHC_HER2_MIN_SHARE, IHC_WORKER_DEVICE,
IHC_WORKER_BATCH_SIZE and IHC_WORKER_POLL_SECONDS.

Every patch of the ROI goes through the HER2 model and, when its checkpoint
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
from collections.abc import Callable
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from openslide import OpenSlide
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db import init_engine, session_factory
from app.models import AnalysisJob, AnalysisResult
from app.patches import PatchSpec, iter_batches, plan_patches, roi_ring
from ml.model import Normalize, load_checkpoint, resolve_device, to_tensor_batch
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


def process_job(db: Session, job: AnalysisJob, model: Her2Model) -> str:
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
        log.info("job %s: HER2 %s over %s of %s patches (%s)", job.id, prediction.score,
                 prediction.summary["counted_patches"], prediction.patch_count, prediction.summary["basis"])
    job.finished_at = _now()
    db.commit()
    return job.status


def run(settings: Settings, model: Her2Model, once: bool = False) -> int:
    """Process jobs until interrupted (or until the queue is empty with once=True)."""
    sessions = session_factory()
    requeued = requeue_stale(sessions)
    if requeued:
        log.warning("re-queued %s job(s) left running by a previous worker", requeued)
    processed = 0
    while True:
        with sessions() as db:
            job = claim_next(db)
            if job is not None:
                log.info("job %s: %s on ROI %r of slide %s", job.id, job.kind, job.roi_name, job.slide_id)
                process_job(db, job, model)
                processed += 1
                continue
        if once:
            return processed
        time.sleep(settings.worker_poll_seconds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="process queued jobs and exit")
    parser.add_argument("--device", help="override IHC_WORKER_DEVICE")
    parser.add_argument("--checkpoint", type=Path, help="override IHC_HER2_CHECKPOINT")
    tumor = parser.add_mutually_exclusive_group()
    tumor.add_argument("--tumor-checkpoint", type=Path, help="override IHC_TUMOR_CHECKPOINT")
    tumor.add_argument("--no-tumor", action="store_true", help="score over all tissue patches")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    init_engine(settings.resolved_database_url)
    tumor_checkpoint = None if args.no_tumor else (args.tumor_checkpoint or settings.tumor_checkpoint)
    if tumor_checkpoint is not None and not tumor_checkpoint.is_file():
        if args.tumor_checkpoint:
            log.error("Tumour checkpoint %s not found", tumor_checkpoint)
            return 1
        log.warning("no tumour model at %s: HER2 is scored over all tissue patches", tumor_checkpoint)
        tumor_checkpoint = None
    try:
        model = Her2Model(
            args.checkpoint or settings.her2_checkpoint,
            args.device or settings.worker_device,
            settings.worker_batch_size,
            tumor_checkpoint=tumor_checkpoint,
            tumor_threshold=settings.tumor_threshold,
            min_share=settings.her2_min_share,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    log.info("model %s on %s, patches %s px @ %s um/px", model.version, model.device,
             model.spec.patch_size, model.spec.target_mpp)
    if model.tumor is not None:
        log.info("tumour model %s, threshold %s; HER2 by the %d %% rule over tumour patches",
                 model.tumor_version, model.tumor_threshold, round(model.min_share * 100))
    try:
        count = run(settings, model, once=args.once)
    except KeyboardInterrupt:
        return 0
    if args.once:
        log.info("processed %s job(s)", count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
