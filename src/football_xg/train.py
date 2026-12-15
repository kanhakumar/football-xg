"""Training: each level on its own data, warm-started from pro when it has too little.

1. Hold out 20% of matches (never shots: shots from one match share a keeper, a pitch and a
   scoreline) as the test set for every level.
2. Levels are trained in dependency order, pro first.
   - A level with at least `independent_min_shots` training shots gets its own LightGBM model.
     Out-of-fold predictions (grouped by match) fit a light calibrator for its attributes.
   - A smaller level takes the model of the level it transfers from and fits a calibrator with
     its level prior on its own shots.
   - A level with no shots keeps its prior.
3. Penalties are a beta-binomial rate per level.
4. The report compares the model with football-decipher's formula and, where the data carries
   one, the provider's own xG, on the held-out matches.
"""

from __future__ import annotations

import logging
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import __version__
from .calibration import Calibrator, penalty_rate
from .features import BASE_FEATURES, MONOTONE, attribute_matrix, build_frame
from .levels import LevelRegistry
from .metrics import report
from .model import LevelModel, XgModel, fallback_logit, now_iso
from .shot import Shot

log = logging.getLogger(__name__)

# The calibrator on top of an independent model only learns attributes, so its prior is weak.
INDEPENDENT_CALIBRATOR_STRENGTH = 2.0


def lgb_params(n_rows: int, seed: int) -> dict:
    return {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_data_in_leaf": int(min(100, max(10, n_rows // 100))),
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "monotone_constraints": [MONOTONE.get(f, 0) for f in BASE_FEATURES],
        "monotone_constraints_method": "advanced",
        "verbosity": -1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
    }


def fit_booster(
    frame: pd.DataFrame, seed: int, max_rounds: int = 2000
) -> tuple[lgb.Booster, np.ndarray, dict]:
    """Grouped k-fold for out-of-fold logits and the round count, then a final fit on all rows."""
    X = frame[BASE_FEATURES]
    y = frame["is_goal"].to_numpy(dtype=float)
    groups = frame["match_id"].to_numpy()
    params = lgb_params(len(frame), seed)
    n_groups = len(np.unique(groups))
    k = min(5, n_groups)
    oof = np.zeros(len(frame))
    best = []
    if k >= 2:
        for tr, va in GroupKFold(n_splits=k).split(X, y, groups):
            dtr = lgb.Dataset(X.iloc[tr], y[tr])
            dva = lgb.Dataset(X.iloc[va], y[va], reference=dtr)
            b = lgb.train(
                params, dtr, max_rounds, valid_sets=[dva],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            best.append(b.best_iteration or max_rounds)
            oof[va] = b.predict(X.iloc[va], num_iteration=b.best_iteration, raw_score=True)
        rounds = int(np.mean(best) * 1.1)
    else:
        log.warning("only one match: no out-of-fold estimate, calibrator sees in-sample scores")
        rounds = 300
    final = lgb.train(params, lgb.Dataset(X, y), rounds)
    if k < 2:
        oof = final.predict(X, raw_score=True)
    gain = final.feature_importance(importance_type="gain")
    importance = {f: round(float(g), 1) for f, g in sorted(
        zip(BASE_FEATURES, gain, strict=True), key=lambda t: -t[1]) if g > 0}
    return final, oof, {"rounds": rounds, "folds": k, "feature_gain": importance}


def _order(registry: LevelRegistry) -> list[str]:
    done: list[str] = []

    def visit(name: str, stack: tuple[str, ...] = ()):
        if name in done:
            return
        if name in stack:
            raise ValueError(f"transfer cycle: {' -> '.join((*stack, name))}")
        parent = registry[name].transfer_from
        if parent:
            visit(parent, (*stack, name))
        done.append(name)

    for n in registry.names():
        visit(n)
    return done


def train(
    shots: list[Shot],
    registry: LevelRegistry,
    seed: int = 7,
    test_fraction: float = 0.2,
) -> tuple[XgModel, dict]:
    for s in shots:
        registry[s.level]
        if s.is_goal is None:
            raise ValueError(f"shot {s.id!r} has no outcome; training needs is_goal")
    frame = build_frame(shots, registry)

    # Hold out whole matches.
    is_test = np.zeros(len(frame), dtype=bool)
    if test_fraction > 0 and frame["match_id"].nunique() >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        _, te = next(gss.split(frame, groups=frame["match_id"]))
        is_test[te] = True
    frame["is_test"] = is_test

    model = XgModel.untrained(registry)
    level_reports: dict[str, dict] = {}

    for name in _order(registry):
        lv = registry[name]
        mine = frame[(frame["level"] == name)]
        tr = mine[~mine["is_test"] & ~mine["is_penalty"]]
        attrs_tr = attribute_matrix([shots[i] for i in tr["_idx"]], name, registry)
        y_tr = tr["is_goal"].to_numpy(dtype=float)
        info: dict = {"train_shots": int(len(tr))}

        if len(tr) >= lv.independent_min_shots:
            booster, oof, fit_info = fit_booster(tr, seed)
            model.boosters[name] = booster
            cal = Calibrator(lv.attribute_columns(), 0.0, INDEPENDENT_CALIBRATOR_STRENGTH)
            cal.fit(oof, attrs_tr, y_tr)
            lm = LevelModel(name, "independent", name, cal, lv.penalty_mean, len(tr))
            info.update(fit_info)
        else:
            parent = lv.transfer_from
            base = parent if parent else None
            # Walk up until a level that actually has a booster; else the formula.
            while base is not None and base not in model.boosters:
                base = model.levels[base].base if model.levels[base].base != base else None
            cal = Calibrator(lv.attribute_columns(), lv.prior_intercept, lv.prior_strength)
            if len(tr):
                cal.fit(model.base_logit(base, tr), attrs_tr, y_tr)
            strategy = "transfer" if len(tr) else "prior"
            lm = LevelModel(name, strategy, base, cal, lv.penalty_mean, len(tr))

        pens = mine[~mine["is_test"] & mine["is_penalty"]]
        lm.penalty_rate = penalty_rate(
            lv.penalty_mean, lv.penalty_strength, int(pens["is_goal"].sum()), len(pens)
        )
        model.levels[name] = lm
        info.update(
            strategy=lm.strategy,
            base=lm.base or "fallback_formula",
            calibrator={c: round(float(t), 4) for c, t in zip(
                ["intercept", "slope", *cal.columns], cal.theta, strict=True)},
            penalty_rate=round(lm.penalty_rate, 4),
            penalties_seen=int(len(pens)),
        )
        level_reports[name] = info

    # Held-out evaluation.
    test = frame[frame["is_test"]]
    if len(test):
        test_shots = [shots[i] for i in test["_idx"]]
        p_model = model.predict(test_shots)
        p_formula = expit(fallback_logit(test))
        p_formula[test["is_penalty"].to_numpy(dtype=bool)] = 0.76
        y = test["is_goal"].to_numpy(dtype=float)
        for name in test["level"].unique():
            m = (test["level"] == name).to_numpy()
            ev = {"model": report(y[m], p_model[m]), "formula": report(y[m], p_formula[m])}
            ref = test["reference_xg"].to_numpy(dtype=float)[m]
            if np.isfinite(ref).all():
                ev["provider_xg"] = report(y[m], ref)
            level_reports[name]["test"] = ev

    model.meta = {
        "version": now_iso().replace(":", "").replace("-", ""),
        "trained_at": now_iso(),
        "package": __version__,
        "seed": seed,
        "shots": len(shots),
        "shots_by_level": dict(Counter(s.level for s in shots)),
        "shots_by_source": dict(Counter(s.source or "unknown" for s in shots)),
        "matches": int(frame["match_id"].nunique()),
        "test_matches": int(frame.loc[frame["is_test"], "match_id"].nunique()),
    }
    return model, {"meta": model.meta, "levels": level_reports}
