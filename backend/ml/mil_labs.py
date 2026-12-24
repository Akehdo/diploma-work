"""Compare encoders for the slide-level HER2 model (ml/mil.py) on slides of two labs, then test the winner once.

    python -m ml mil-labs fit --encoder virchow2 --adel ../data/adel_patches --tum ../data/tum --out ../runs/her2-labs
    python -m ml mil-labs pick --out ../runs/her2-labs --baseline ../runs/her2-mil-1 --adel ... --tum ... \\
        --external ../data/her2match_patches

``--tum`` is the prefix given to ``ml prepare-tum``: half of the Munich slides are a test split that was
fixed before any model saw them.

``fit`` cross-validates (5 folds x 3) one encoder twice on the same folds: trained on ADEL only, and on
ADEL with the Munich training slides, whose two scans serve as two views of the same patches. Every
slide is predicted by models that did not see it; Munich slides from both scanners separately.

``pick`` ranks the variants by the mean of the ADEL QWK and the Munich QWK (itself the mean of the two
scanners). Among those within MARGIN of the best the smallest encoder wins, since the application has
to run it. Then the winner, the same encoder trained on ADEL only, and the baseline of the application
are scored once on the test slides of both labs and on the external dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.metrics import confusion_matrix, format_confusion, quadratic_weighted_kappa, summarize
from ml.mil import (
    Bags, MilConfig, fit, load_bags, predict_bags, qwk_interval, read_classes, save_models, stratified_folds,
)
from ml.mil_search import predict, select
from ml.model import resolve_device

SCANS = ("gt450", "at2")
MARGIN = 0.01
MAX_FOREIGN = 0.02
# Smallest first.
SIZES = ("phikon", "pathryoshka-b", "phikon-v2", "virchow2", "midnight")


def load_lab(root: Path, encoder: str, device: torch.device) -> Bags:
    """Slides without the patches with ink, as the worker scores them (features/foreign.npy of `ml mil ink`)."""
    return load_bags(root, (encoder,), device, max_foreign=MAX_FOREIGN)[encoder]


def load_tum(prefix: Path, encoder: str, device: torch.device) -> Bags:
    """Bags with the two scans as copies 0 (GT450) and 1 (AT2) of the same patches."""
    roots = [Path(f"{prefix}_{s}_patches") for s in SCANS]
    # No ink filter: a patch dropped in one scan only would break the pairs. It would drop 1 % of the patches.
    a, b = (load_bags(r, (encoder,), device)[encoder] for r in roots)
    if not (np.array_equal(a.slide_id, b.slide_id) and np.array_equal(a.split, b.split) and torch.equal(a.mask, b.mask)
            and torch.equal(a.pos, b.pos)):
        raise ValueError("The two scans have different patches")
    return Bags(torch.cat([a.x, b.x]), a.mask, a.label, a.slide_id, a.split, a.pos)


def scan(bags: Bags, i: int) -> Bags:
    return Bags(bags.x[i : i + 1], bags.mask, bags.label, bags.slide_id, bags.split, bags.pos)


def join(adel: Bags, tum: Bags) -> Bags:
    """ADEL slides, then Munich slides; both copies of an ADEL patch are the same."""
    n = max(adel.mask.shape[1], tum.mask.shape[1])
    x = torch.zeros(2, len(adel.label) + len(tum.label), n, adel.x.shape[3], device=adel.x.device)
    x[:, : len(adel.label), : adel.x.shape[2]] = adel.x[:1]
    x[:, len(adel.label) :, : tum.x.shape[2]] = tum.x
    mask = torch.cat([nn.functional.pad(b.mask, (0, n - b.mask.shape[1])) for b in (adel, tum)])
    return Bags(x, mask, *(np.concatenate([getattr(adel, k), getattr(tum, k)]) for k in ("label", "slide_id", "split")))


def fit_encoder(encoder: str, adel_root: Path, tum_prefix: Path, out: Path, config: MilConfig, device: str) -> None:
    dev = resolve_device(device)
    classes = read_classes(adel_root, *(Path(f"{tum_prefix}_{s}_patches") for s in SCANS))
    adel, tum = load_lab(adel_root, encoder, dev), load_tum(tum_prefix, encoder, dev)
    # The test slides are cut off here, before anything is trained or predicted.
    adel, tum = (select(b, np.flatnonzero(b.split != "test")) for b in (adel, tum))
    both = join(adel, tum)
    n = len(adel.label)
    adel_index, tum_index = np.arange(n), n + np.arange(len(tum.label))
    views = [scan(both, i) for i in range(2)]
    for train in ("adel", "both"):
        run = out / f"{encoder}-{train}"
        run.mkdir(parents=True, exist_ok=False)
        probs = {k: np.zeros((len(i), len(classes))) for k, i in
                 (("adel", adel_index), ("tum_gt450", tum_index), ("tum_at2", tum_index))}
        models = []
        for r in range(config.repeats):
            # Each lab is stratified on its own; the folds are the same for every encoder.
            fa = stratified_folds(adel.label, config.folds, config.seed + r)
            ft = stratified_folds(tum.label, config.folds, config.seed + r)
            for k in range(config.folds):
                index = adel_index[fa != k]
                if train == "both":
                    index = np.concatenate([index, tum_index[ft != k]])
                m = fit(both, index, len(classes), "attention", config, config.seed + 100 * r + k)
                models.append(m)
                probs["adel"][fa == k] += predict_bags(m, views[0], adel_index[fa == k]) / config.repeats
                for name, view in zip(("tum_gt450", "tum_at2"), views):
                    probs[name][ft == k] += predict_bags(m, view, tum_index[ft == k]) / config.repeats
        save_models(run / "best.pt", encoder, "attention", classes, models)
        truth = {"adel": adel.label, "tum_gt450": tum.label, "tum_at2": tum.label}
        info = {"encoder": encoder, "train": train, "config": asdict(config),
                "cv": {k: summarize(truth[k], probs[k].argmax(1), classes) for k in probs}}
        q = {k: v["qwk"] for k, v in info["cv"].items()}
        info["mean_qwk"] = (q["adel"] + (q["tum_gt450"] + q["tum_at2"]) / 2) / 2
        np.savez(run / "oof.npz", **probs, **{f"{k}_label": v for k, v in truth.items()})
        (run / "variant.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(row(run.name, info), flush=True)


def row(name: str, info: dict) -> str:
    return f"{name:<20} mean {info['mean_qwk']:.3f} | " + " | ".join(
        f"{k} QWK {v['qwk']:.3f} acc {v['accuracy']:.3f}" for k, v in info["cv"].items())


def choose(variants: dict[str, dict]) -> str:
    best = max(v["mean_qwk"] for v in variants.values())
    near = [n for n, v in variants.items() if v["mean_qwk"] >= best - MARGIN]
    return min(near, key=lambda n: (SIZES.index(variants[n]["encoder"]), -variants[n]["mean_qwk"]))


def difference(y: np.ndarray, a: np.ndarray, b: np.ndarray, classes: int, n: int = 2000) -> dict:
    """QWK of a minus QWK of b on the same slides, with a 95 % paired bootstrap interval."""
    def gap(i: np.ndarray) -> float:
        qa, qb = (quadratic_weighted_kappa(confusion_matrix(y[i], p[i], classes)) for p in (a, b))
        return float(qa - qb)
    draws = np.random.default_rng(0).integers(0, len(y), (n, len(y)))
    low, high = np.percentile([gap(d) for d in draws], [2.5, 97.5])
    return {"difference": gap(np.arange(len(y))), "ci95": [float(low), float(high)]}


def pick(out: Path, baseline: Path, adel_root: Path, tum_prefix: Path, external: Path, device: str) -> dict:
    dev = resolve_device(device)
    if (out / "result.json").exists():
        raise FileExistsError(f"{out} was already scored on the test slides")
    classes = read_classes(adel_root, external)
    variants = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*/variant.json"))}
    for name in sorted(variants, key=lambda n: -variants[n]["mean_qwk"]):
        print(row(name, variants[name]))
    chosen = choose(variants)
    encoder = variants[chosen]["encoder"]
    print(f"\nSelected without the test slides: {chosen}\n")
    base_encoder = torch.load(baseline / "best.pt", map_location="cpu", weights_only=True)["encoder"].split("-aug")[0]
    runs = {"baseline": (baseline, base_encoder), "adel only": (out / f"{encoder}-adel", encoder),
            "selected": (out / chosen, encoder)}
    report: dict = {"selected": chosen, "cv": variants, "final": {}}
    cache: dict[str, dict[str, Bags]] = {}
    for tag, (run, enc) in runs.items():
        if enc not in cache:
            roots = {**{f"tum_{s}": Path(f"{tum_prefix}_{s}_patches") for s in SCANS}, "adel": adel_root}
            sets = {name: load_lab(root, enc, dev) for name, root in roots.items()}
            sets = {name: select(b, np.flatnonzero(b.split == "test")) for name, b in sets.items()}
            cache = {enc: {**sets, "external": load_lab(external, enc, dev)}}
        sets = cache[enc]
        for (name, bags), probs in zip(sets.items(), predict(run, list(sets.values()), dev)):
            pred = probs.argmax(1)
            s = {**summarize(bags.label, pred, classes), "qwk_ci95": qwk_interval(bags.label, pred, len(classes))}
            report["final"][f"{tag}/{name}"] = {**s, "slide_id": bags.slide_id.tolist(), "label": bags.label.tolist(),
                                                "probs": probs.round(4).tolist()}
            print(f"{tag} / {name}: {s['n']} slides, accuracy {s['accuracy']:.3f}, QWK {s['qwk']:.3f} "
                  f"(95% CI {s['qwk_ci95'][0]:.2f}-{s['qwk_ci95'][1]:.2f})")
            print(format_confusion(s["confusion_matrix"], classes) + "\n", flush=True)
    report["against_baseline"] = {}
    for name in ("tum_gt450", "tum_at2", "adel", "external"):
        a, b = (report["final"][f"{t}/{name}"] for t in ("selected", "baseline"))
        if a["slide_id"] != b["slide_id"]:
            raise ValueError(f"{name}: different slides")
        pa, pb = (np.array(r["probs"]).argmax(1) for r in (a, b))
        d = difference(np.array(a["label"]), pa, pb, len(classes))
        report["against_baseline"][name] = d
        print(f"selected - baseline, {name}: QWK {d['difference']:+.3f} (95% CI {d['ci95'][0]:+.2f}..{d['ci95'][1]:+.2f})")
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit", help="cross-validate one encoder, trained on one lab and on two")
    f.add_argument("--encoder", choices=SIZES, required=True)
    p = sub.add_parser("pick", help="choose a variant and test it once")
    p.add_argument("--baseline", type=Path, required=True, help="run directory of the model in use")
    p.add_argument("--external", type=Path, required=True)
    for s in (f, p):
        s.add_argument("--adel", type=Path, required=True)
        s.add_argument("--tum", type=Path, required=True, help="prefix given to `ml prepare-tum --out`")
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit_encoder(args.encoder, args.adel, args.tum, args.out, MilConfig(), args.device)
    else:
        pick(args.out, args.baseline, args.adel, args.tum, args.external, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
