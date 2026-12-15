"""Phase 2: grade the model against the truth.

football-decipher's generator decides every goal with a known probability
(core/.../generator/Actions.scala, `shoot`):

    open play, set piece:  min(0.9, (0.46 * exp(-d / 7) + 0.02) * header * counter)
    direct free kick:      0.07
    penalty:               0.76

d is the distance from the shot to the goal centre (105, 34) in canonical metres, header is 0.6
for headers, and counter is a boost that exists only while a counter-attack is running. The
boost depends on generator state that is not in the events, so no model can learn it. It is
only ever active while the possession is a counter, and every open-play shot in that state is
labelled `counter`, so dropping `counter` shots removes every boosted shot (and some unboosted
ones: a stricter test, not a looser one).

The synthetic level is trained with a test-only registry whose threshold is low enough for a
model of its own; levels.yaml is not changed. Held-out matches are graded by the mean absolute
error between predicted xG and the true probability, overall and by distance band, and by log
loss against the true probabilities' log loss (the floor no model can beat).

    python scripts/synthetic_recovery.py --data data/raw/synthetic
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupShuffleSplit

from football_xg.data.canonical import load_ndjson
from football_xg.features import build_frame
from football_xg.levels import LevelRegistry
from football_xg.metrics import log_loss
from football_xg.model import fallback_logit
from football_xg.shot import Shot
from football_xg.train import train

GOAL = (105.0, 34.0)
BANDS = [(0, 6), (6, 12), (12, 18), (18, math.inf)]
PASS_MAE = 0.02


def generator_truth(shot: Shot) -> float:
    """The generator's goal probability for a shot without the counter boost."""
    if shot.situation == "penalty":
        return 0.76
    if shot.situation == "free_kick":
        return 0.07
    d = math.hypot(GOAL[0] - shot.x, GOAL[1] - shot.y)
    header = 0.6 if shot.body_part == "head" else 1.0
    return min(0.9, (0.46 * math.exp(-d / 7) + 0.02) * header)


def distance(shot: Shot) -> float:
    return math.hypot(GOAL[0] - shot.x, GOAL[1] - shot.y)


def band_name(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g} m" if hi != math.inf else f"{lo:g}+ m"


def grade(shots: list[Shot], pred: np.ndarray, formula: np.ndarray) -> dict:
    truth = np.array([generator_truth(s) for s in shots])
    y = np.array([float(s.is_goal) for s in shots])
    dist = np.array([distance(s) for s in shots])
    out = {
        "shots": len(shots),
        "goals": int(y.sum()),
        "mae": round(float(np.mean(np.abs(pred - truth))), 4),
        "mae_formula": round(float(np.mean(np.abs(formula - truth))), 4),
        "max_abs_error": round(float(np.max(np.abs(pred - truth))), 4) if len(shots) else None,
        "mean_xg": round(float(pred.mean()), 4),
        "mean_truth": round(float(truth.mean()), 4),
        "log_loss": round(log_loss(y, pred), 5),
        "log_loss_truth_floor": round(log_loss(y, truth), 5),
        "by_distance": [],
    }
    for lo, hi in BANDS:
        m = (dist >= lo) & (dist < hi)
        if m.any():
            out["by_distance"].append({
                "band": band_name(lo, hi),
                "shots": int(m.sum()),
                "mae": round(float(np.mean(np.abs(pred[m] - truth[m]))), 4),
                "mean_xg": round(float(pred[m].mean()), 4),
                "mean_truth": round(float(truth[m].mean()), 4),
            })
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/raw/synthetic", help="folder of generator NDJSON files")
    ap.add_argument("--min-shots", type=int, default=1000,
                    help="test-only independent_min_shots for the synthetic level")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--out", default="models/synthetic-recovery.json")
    args = ap.parse_args(argv)

    files = sorted(Path(args.data).glob("*.ndjson"))
    if not files:
        print(f"no NDJSON files in {args.data}", file=sys.stderr)
        return 2
    shots = [s for f in files for s in load_ndjson(f, level="synthetic", source="synthetic")]
    counters = [s for s in shots if s.situation == "counter"]
    shots = [s for s in shots if s.situation != "counter"]

    base = LevelRegistry.load()
    levels = dict(base.levels)
    levels["synthetic"] = dataclasses.replace(levels["synthetic"], independent_min_shots=args.min_shots)
    registry = LevelRegistry(levels, base.presets)

    groups = [s.match_id for s in shots]
    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_fraction, random_state=args.seed)
    tr_idx, te_idx = next(gss.split(shots, groups=groups))
    train_shots = [shots[i] for i in tr_idx]
    test_shots = [shots[i] for i in te_idx]

    model, rep = train(train_shots, registry, seed=args.seed, test_fraction=0)
    syn = rep["levels"]["synthetic"]
    pred = model.predict(test_shots)
    formula = expit(fallback_logit(build_frame(test_shots, registry)))
    formula[[s.situation == "penalty" for s in test_shots]] = 0.76

    def subset(pred_situations):
        idx = [i for i, s in enumerate(test_shots) if s.situation in pred_situations]
        if not idx:  # the generator may not produce every situation
            return {"shots": 0}
        return grade([test_shots[i] for i in idx], pred[idx], formula[idx])

    report = {
        "files": len(files),
        "shots_used": len(shots),
        "counter_shots_excluded": len(counters),
        "train_matches": len({s.match_id for s in train_shots}),
        "test_matches": len({s.match_id for s in test_shots}),
        "strategy": syn["strategy"],
        "boosting_rounds": syn.get("rounds"),
        "calibrator": syn["calibrator"],
        "feature_gain": syn.get("feature_gain"),
        "open_play": subset({"open_play"}),
        "set_piece": subset({"set_piece"}),
        "free_kick": subset({"free_kick"}),
        "penalty": subset({"penalty"}),
        "all": subset({"open_play", "set_piece", "free_kick", "penalty"}),
    }
    mae = report["open_play"]["mae"]
    report["pass"] = {"open_play_mae_at_most": PASS_MAE, "passed": mae <= PASS_MAE}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), "utf-8")

    op = report["open_play"]
    print(f"{report['files']} matches, {len(shots)} shots used, {len(counters)} counter shots excluded; "
          f"strategy {report['strategy']}, {report['boosting_rounds']} rounds")
    print(f"calibrator {report['calibrator']}")
    for name in ["open_play", "set_piece", "free_kick", "penalty", "all"]:
        r = report[name]
        if r["shots"]:
            print(f"  {name:10s} n={r['shots']:5d}  MAE {r['mae']:.4f} (formula {r['mae_formula']:.4f})  "
                  f"mean xG {r['mean_xg']:.4f} vs truth {r['mean_truth']:.4f}  "
                  f"log loss {r['log_loss']:.5f} (floor {r['log_loss_truth_floor']:.5f})")
    for b in op["by_distance"]:
        print(f"    open play {b['band']:8s} n={b['shots']:5d}  MAE {b['mae']:.4f}  "
              f"mean xG {b['mean_xg']:.4f} vs truth {b['mean_truth']:.4f}")
    verdict = "PASS" if report["pass"]["passed"] else "FAIL"
    print(f"{verdict}: open-play MAE {mae:.4f} (bar {PASS_MAE}) -> {args.out}")
    return 0 if report["pass"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
