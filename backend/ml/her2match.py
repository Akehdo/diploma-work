"""HER2match metadata: slide list, HER2 scores and train/val/test splits.

The Zenodo release (https://zenodo.org/records/15797050) ships
``HER2match_scores.csv``::

    slide ID;HER score;set
    1;0;test
    5;3+;training

Splits are by slide; the authors' ``set`` column is used by default.
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SCORES = ("0", "1+", "2+", "3+")
LABELS = {score: i for i, score in enumerate(SCORES)}
SPLITS = ("train", "val", "test")
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


class MetadataError(ValueError):
    pass


@dataclass(frozen=True)
class SlideRecord:
    slide_id: int
    score: str
    split: str
    path: Path

    @property
    def label(self) -> int:
        return LABELS[self.score]


def normalize_score(value: str) -> str:
    v = value.strip().replace(" ", "")
    if v in ("1", "2", "3"):
        v += "+"
    if v not in LABELS:
        raise MetadataError(f"Unknown HER2 score {value!r}; expected one of {', '.join(SCORES)}")
    return v


def normalize_split(value: str) -> str:
    try:
        return _SPLIT_ALIASES[value.strip().lower()]
    except KeyError as exc:
        raise MetadataError(f"Unknown split {value!r}") from exc


def _column(header: list[str], *names: str) -> int:
    lowered = [h.strip().lower() for h in header]
    for name in names:
        if name in lowered:
            return lowered.index(name)
    raise MetadataError(f"CSV has none of the columns {names}; header is {header}")


def read_scores(csv_path: Path) -> list[tuple[int, str, str | None]]:
    """(slide_id, score, split or None) rows from the scores CSV."""
    text = csv_path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=";,\t")
    rows = list(csv.reader(text.splitlines(), dialect))
    if not rows:
        raise MetadataError(f"{csv_path} is empty")
    header, body = rows[0], [r for r in rows[1:] if any(cell.strip() for cell in r)]
    id_col = _column(header, "slide id", "slide_id", "id", "slide")
    score_col = _column(header, "her score", "her2 score", "score", "her2")
    try:
        split_col: int | None = _column(header, "set", "split")
    except MetadataError:
        split_col = None

    result = []
    seen: set[int] = set()
    for row in body:
        slide_id = int(row[id_col])
        if slide_id in seen:
            raise MetadataError(f"Slide {slide_id} is listed twice in {csv_path}")
        seen.add(slide_id)
        split = normalize_split(row[split_col]) if split_col is not None else None
        result.append((slide_id, normalize_score(row[score_col]), split))
    return result


def stratified_splits(
    rows: Iterable[tuple[int, str]], fractions: dict[str, float], seed: int
) -> dict[int, str]:
    """Assign whole slides to splits, keeping the score distribution per split."""
    total = sum(fractions.values())
    if not set(fractions) <= set(SPLITS) or total <= 0:
        raise MetadataError(f"Split fractions must use {SPLITS} and sum to > 0")
    by_score: dict[str, list[int]] = defaultdict(list)
    for slide_id, score in rows:
        by_score[score].append(slide_id)

    rng = random.Random(seed)
    assignment: dict[int, str] = {}
    for score in sorted(by_score):
        ids = sorted(by_score[score])
        rng.shuffle(ids)
        # Largest-remainder rounding so every slide gets exactly one split.
        exact = {s: len(ids) * fractions.get(s, 0) / total for s in SPLITS}
        counts = {s: int(exact[s]) for s in SPLITS}
        for s in sorted(SPLITS, key=lambda s: exact[s] - counts[s], reverse=True)[
            : len(ids) - sum(counts.values())
        ]:
            counts[s] += 1
        start = 0
        for s in SPLITS:
            for slide_id in ids[start : start + counts[s]]:
                assignment[slide_id] = s
            start += counts[s]
    return assignment


def load_slides(
    root: Path,
    scores_csv: str,
    slide_path: str,
    split_mode: str = "authors",
    fractions: dict[str, float] | None = None,
    seed: int = 0,
    require_files: bool = True,
) -> list[SlideRecord]:
    """Slides of the dataset sorted by id.

    ``slide_path`` is a template relative to ``root``, e.g. ``raw/IHC/{id:03d}.mrxs``.
    ``split_mode`` is ``authors`` (the CSV ``set`` column) or ``stratified``
    (new seeded split by HER2 score with the given fractions).
    """
    rows = read_scores(root / scores_csv)
    if split_mode == "authors":
        missing = [slide_id for slide_id, _, split in rows if split is None]
        if missing:
            raise MetadataError("CSV has no split column; use split_mode = 'stratified'")
        splits = {slide_id: split for slide_id, _, split in rows}
    elif split_mode == "stratified":
        splits = stratified_splits(
            [(slide_id, score) for slide_id, score, _ in rows],
            fractions or {"train": 0.6, "val": 0.15, "test": 0.25},
            seed,
        )
    else:
        raise MetadataError(f"Unknown split_mode {split_mode!r}")

    records = [
        SlideRecord(slide_id, score, splits[slide_id], root / slide_path.format(id=slide_id))
        for slide_id, score, _ in sorted(rows)
    ]
    if require_files:
        absent = [str(r.path) for r in records if not r.path.exists()]
        if absent:
            raise MetadataError(f"{len(absent)} slide files are missing, e.g. {absent[0]}")
    return records


def split_summary(records: Iterable[SlideRecord]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
    for r in records:
        counts[r.split][r.score] += 1
    return {s: {score: counts[s][score] for score in SCORES} for s in SPLITS}


def write_splits(records: Iterable[SlideRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["slide_id", "score", "label", "split"])
        for r in records:
            writer.writerow([r.slide_id, r.score, r.label, r.split])
