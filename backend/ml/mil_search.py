"""Search for a better slide-level HER2 model (ml/mil.py) without looking at the test slides.

    python -m ml mil-search fit --name v2-small --features phikon-v2 --small 0.5 --out ../runs/her2-search-1
    python -m ml mil-search pick --out ../runs/her2-search-1 --external ../data/her2match_patches

``fit`` cross-validates one variant on the ADEL training slides (5 folds x 3) and
stores its out-of-fold probabilities for whole slides and for compact areas of
10 patches, as a small ROI is, and its predictions for a second lab (bags of
HER2-IHC-40x patches). The folds and areas are the same for every variant.

``pick`` ranks the variants and the averages of two or three of them by the mean of three
QWKs: whole slides, small areas, second lab. An average must beat the best single
variant by MARGIN, since it costs one more encoder. Only then are the winner and the
baseline scored on the test slides and on the external dataset.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml.metrics import format_confusion, summarize
from ml.mil import (
    MIL, Bags, MilConfig, area_order, fit, load_bags, predict_bags, qwk_interval, read_classes, save_models,
    stratified_folds,
)
from ml.model import resolve_device

AREA = 10  # patches in a small area
DRAWS = 5  # areas per slide
MARGIN = 0.005
MAX_FOREIGN = 0.02
PARTS = ("slide", "area", "lab2")


def small_areas(bags: Bags, size: int, draws: int, seed: int = 0) -> Bags:
    """``draws`` compact areas of every slide, slide after slide."""
    rng = np.random.default_rng(seed)
    n = bags.mask.sum(1).cpu().numpy()
    slides = np.repeat(np.arange(len(n)), draws)
    s = torch.as_tensor(slides, device=bags.x.device)
    centre = torch.as_tensor(rng.integers(0, n[slides]), device=bags.x.device)
    pick = area_order(bags, s, centre)[:, :size]
    return Bags(bags.x[:1, s[:, None], pick], bags.mask[s[:, None], pick], bags.label[slides],
                bags.slide_id[slides], bags.split[slides])


def concat(sets: list[Bags]) -> Bags:
    """One set with the features of all: the patches are in the same order in each."""
    a = sets[0]
    if len(sets) == 1:
        return a  # with its stain-changed copies, if any
    for b in sets[1:]:
        if not (np.array_equal(a.slide_id, b.slide_id) and torch.equal(a.mask, b.mask)):
            raise ValueError("Feature sets of different patches")
    return Bags(torch.cat([b.x[:1] for b in sets], -1), a.mask, a.label, a.slide_id, a.split, a.pos)


def load(root: Path, features: list[str], device: torch.device, group: int | None = None) -> Bags:
    # Only the training slides need the stain-changed copies.
    names = [f if (root / "features" / f"{f}.npz").exists() else f.split("-aug")[0] for f in features]
    return concat([load_bags(root, (f,), device, group, MAX_FOREIGN)[f] for f in names])


def fit_variant(
    name: str, features: list[str], patches: Path, second: Path, out: Path, config: MilConfig, device: str = "auto",
) -> dict:
    dev = resolve_device(device)
    classes = read_classes(patches, second)
    run = out / name
    run.mkdir(parents=True, exist_ok=False)
    bags, lab2 = load(patches, features, dev), load(second, features, dev, 40)
    develop = np.flatnonzero(bags.split != "test")
    areas = small_areas(bags, AREA, DRAWS)
    slide = np.zeros((len(develop), len(classes)))
    area = np.zeros((len(develop), DRAWS, len(classes)))
    models: list[MIL] = []
    for r in range(config.repeats):
        fold = stratified_folds(bags.label[develop], config.folds, config.seed + r)
        for k in range(config.folds):
            m = fit(bags, develop[fold != k], len(classes), "attention", config, config.seed + 100 * r + k)
            models.append(m)
            held = develop[fold == k]
            slide[fold == k] += predict_bags(m, bags, held) / config.repeats
            index = (held[:, None] * DRAWS + np.arange(DRAWS)).ravel()
            area[fold == k] += predict_bags(m, areas, index).reshape(len(held), DRAWS, -1) / config.repeats
    probs = {"slide": slide, "area": area.reshape(-1, len(classes)),
             "lab2": np.mean([predict_bags(m, lab2, np.arange(len(lab2.label))) for m in models], 0)}
    truth = {"slide": bags.label[develop], "area": np.repeat(bags.label[develop], DRAWS), "lab2": lab2.label}
    np.savez(run / "oof.npz", **probs, **{f"{k}_label": v for k, v in truth.items()})
    save_models(run / "best.pt", "+".join(features), "attention", classes, models)
    info = {"name": name, "features": features, "config": asdict(config), **score(probs, truth, classes)}
    (run / "variant.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(row(name, info), flush=True)
    return info


def score(probs: dict, truth: dict, classes: list[str]) -> dict:
    out = {k: summarize(truth[k], probs[k].argmax(1), classes) for k in PARTS}
    out["mean_qwk"] = float(np.mean([out[k]["qwk"] for k in PARTS]))
    return out


def row(name: str, s: dict) -> str:
    return f"{name:<44} mean {s['mean_qwk']:.3f} | " + " | ".join(
        f"{k} QWK {s[k]['qwk']:.3f} acc {s[k]['accuracy']:.3f}" for k in PARTS)


def predict(run: Path, sets: list[Bags], device: torch.device) -> list[np.ndarray]:
    """Averaged probabilities of the models of a variant for every set of bags."""
    data = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    total = [np.zeros((len(b.label), len(data["classes"]))) for b in sets]
    for state in data["models"]:
        model = MIL(state["mean"].numel(), len(data["classes"]), data["pooling"])
        model.load_state_dict(state)
        model.to(device).eval()
        for t, b in zip(total, sets):
            t += predict_bags(model, b, np.arange(len(b.label))) / len(data["models"])
    return total


def select(bags: Bags, index: np.ndarray) -> Bags:
    i = torch.as_tensor(index, device=bags.x.device)
    return Bags(bags.x[:, i], bags.mask[i], bags.label[index], bags.slide_id[index], bags.split[index],
                None if bags.pos is None else bags.pos[i])


def second_opinion(probs: np.ndarray, label: np.ndarray, sensitivity: float = 0.95) -> float:
    """Largest P(2+ or 3+) threshold that still finds this share of the 2+ and 3+ slides."""
    p = np.sort(probs[label >= 2, 2:].sum(1))
    return float(p[int(np.floor((1 - sensitivity) * len(p)))])


def pick(out: Path, patches: Path, external: Path, baseline: str, device: str = "auto") -> dict:
    dev = resolve_device(device)
    classes = read_classes(patches, external)
    if (out / "result.json").exists():
        raise FileExistsError(f"{out} was already scored on the test slides")
    names = sorted(p.parent.name for p in out.glob("*/variant.json"))
    data = {n: dict(np.load(out / n / "oof.npz")) for n in names}
    truth = {k: data[names[0]][f"{k}_label"] for k in PARTS}

    def average(group: tuple[str, ...]) -> dict:
        return {k: np.mean([data[n][k] for n in group], 0) for k in PARTS}

    single = {(n,): score(average((n,)), truth, classes) for n in names}
    best = max(single, key=lambda g: single[g]["mean_qwk"])
    joint = {g: score(average(g), truth, classes) for size in (2, 3) for g in itertools.combinations(names, size)}
    for table in (single, joint):
        for g in sorted(table, key=lambda g: -table[g]["mean_qwk"])[:12]:
            print(row(" + ".join(g), table[g]))
        print()
    top = max(joint, key=lambda g: joint[g]["mean_qwk"], default=None)
    if top and joint[top]["mean_qwk"] > single[best]["mean_qwk"] + MARGIN:
        best = top
    chosen = average(best)
    t = second_opinion(chosen["slide"], truth["slide"])
    print(f"Selected without the test slides: {' + '.join(best)}; P(2+ or 3+) threshold {t:.3f}\n")

    report = {"selected": best, "threshold_2plus": t, "single": {g[0]: s for g, s in single.items()}, "final": {}}
    for tag, group in (("baseline", (baseline,)), ("selected", best)):
        cut = second_opinion(average(group)["slide"], truth["slide"])
        for part, root in (("test", patches), ("external", external)):
            total = [0, 0]
            for n in group:
                features = json.loads((out / n / "variant.json").read_text(encoding="utf-8"))["features"]
                bags = load(root, features, dev)
                if part == "test":
                    bags = select(bags, np.flatnonzero(bags.split == "test"))
                areas = small_areas(bags, AREA, DRAWS)
                total = [t + q / len(group) for t, q in zip(total, predict(out / n, [bags, areas], dev))]
            probs, y = total[0], bags.label
            s = summarize(y, probs.argmax(1), classes)
            flagged, called = probs[:, 2:].sum(1) >= cut, probs.argmax(1) >= 2
            s["qwk_ci95"] = qwk_interval(y, probs.argmax(1), len(classes))
            s["area"] = summarize(areas.label, total[1].argmax(1), classes)
            s["high"] = {"slides_2_3": int((y >= 2).sum()), "called": int((called & (y >= 2)).sum()),
                         "flagged": int((flagged & (y >= 2)).sum()), "slides_0_1": int((y < 2).sum()),
                         "falsely_called": int((called & (y < 2)).sum()),
                         "falsely_flagged": int((flagged & (y < 2)).sum())}
            report["final"][f"{tag}/{part}"] = {**s, "probs": probs.round(4).tolist(), "label": y.tolist(),
                                                "slide_id": bags.slide_id.tolist()}
            print(f"{tag} / {part}: {s['n']} slides, accuracy {s['accuracy']:.3f}, QWK {s['qwk']:.3f} "
                  f"(95% CI {s['qwk_ci95'][0]:.2f}-{s['qwk_ci95'][1]:.2f}); areas of {AREA} patches: accuracy "
                  f"{s['area']['accuracy']:.3f}, QWK {s['area']['qwk']:.3f}; {s['high']}")
            print(format_confusion(s["confusion_matrix"], classes), flush=True)
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit", help="cross-validate one variant")
    f.add_argument("--name", required=True)
    f.add_argument("--features", nargs="+", required=True, help="feature sets, joined when several")
    f.add_argument("--second", type=Path, default=Path("../data/nabi_patches"))
    f.add_argument("--small", type=float, default=0.0)
    f.add_argument("--ordinal", type=float, default=0.0)
    p = sub.add_parser("pick", help="select a variant, then score it on the test slides once")
    p.add_argument("--external", type=Path, required=True)
    p.add_argument("--baseline", default="phikon")
    for q in (f, p):
        q.add_argument("--patches", type=Path, default=Path("../data/adel_patches"))
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--device", default="auto")
    a = parser.parse_args(argv)
    if a.command == "fit":
        fit_variant(a.name, a.features, a.patches, a.second, a.out, MilConfig(small=a.small, ordinal=a.ordinal), a.device)
    else:
        pick(a.out, a.patches, a.external, a.baseline, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
