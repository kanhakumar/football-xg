# Design

## Why a separate service

football-decipher's core computes xG inside `Enrich.xg`, a hand-set logistic that was never fitted
to any data (ADR-010). This repo trains a real model and serves it over HTTP. The core can call
`POST /v1/xg/canonical` with the shot events it already has. If the service is down, the core
keeps its formula, tagged with its current basis. This service also uses that same formula as its
own fallback, so before any training the two agree.

## Decisions

**D1. Gradient-boosted trees for the base model.** LightGBM handles missing inputs natively (most
shots have no freeze frame), mixes geometry with flags without hand-built interactions, and
accepts monotone constraints on distance and angle. A logistic model would be easier to read, but
it under-fits the interaction between angle and distance close to goal.

**D2. Each level trains on its own data; small levels borrow from pro.** A model fitted only on
600 amateur shots would memorise them, while a pro model applied unchanged to amateurs ignores
weaker keepers and defending. Below `independent_min_shots`, a level fits a calibrator
`a + b * z + w . attributes` on the pro model's logit `z`. Its Gaussian prior is centred on that
level's assumed shift, so the data moves it only as far as the evidence supports. Once a level
has enough shots it gets its own model. This is decided per training run, so no code changes.

**D3. Held-out matches, not held-out shots.** Shots from one match share a pitch, a keeper and a
scoreline. Splitting by shot leaks those, and the scores come out better than they really are.
The test set is 20% of matches, and the cross-validation folds are grouped by match too.

**D4. Out-of-fold scores for calibrators.** A calibrator fitted on the in-sample predictions of
the model it sits on learns that model's overconfidence. It fits on out-of-fold logits instead.

**D5. Coordinates are proportional; distances are real.** Everything is tagged on the canonical
105 x 68 frame, which is easy to click on a picture of a pitch. Distance and angle are then
measured on the real pitch: a level default, a youth `format` preset, or explicit pitch columns.

**D6. Player skill is separate from xG.** Team xG has to measure chance quality, or a team with
a great finisher would look like it creates more. Skill is a shift on the log-odds with a prior
per level: pro finishing skill varies little (sd 0.15), while amateur and FC skill varies more.
In FC the in-game finishing rating sets the prior mean.

**D7. Provider xG is never a feature.** StatsBomb ships its own xG. It is kept only as
`reference_xg`, for the comparison in the report.

## What is assumed until data replaces it

- Prior shifts in log-odds: amateur +0.3, youth +0.35, fc +0.4. Penalty rates: pro 0.76, amateur
  0.72, youth 0.70, fc 0.85.
- Player skill spread and rating effects, set in `levels.yaml`.

Each level's entry in `report.json` shows whether it still runs on these assumptions
(strategy `prior`) or on its own data.

## Next

- A tagging page for amateur, youth and FC matches (click the shot spot, pick the outcome), writing the CSV format.
- Wiring the core in football-decipher: an `XgClient` behind `Enrich.xg`, with the basis `model` or `fallback_formula`.
- Post-shot xG (xGOT) from `goal_y` and `goal_z`, for keeper evaluation.
