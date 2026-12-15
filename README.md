# football-xg

Expected goals (xG) for every level of football: **pro**, **amateur** (semi-pro, grassroots,
Sunday league), **youth** (5v5 to 11v11) and **EA Sports FC**. It also gives a **player-adjusted
xG** that accounts for the shooter's finishing record.

It is a standalone microservice for [football-decipher](https://github.com/kanhakumar/football-decipher).
It accepts the canonical shot events football-decipher already produces, and it can replace the
hand-set formula in `core/.../engine/Enrich.scala` (ADR-010).

## How it works

```mermaid
flowchart LR
  sb[StatsBomb open data] --> pro
  wy[Wyscout public dataset] --> pro
  tag[Tagged CSV] --> am[amateur] & yo[youth] & fc[fc]
  syn[football-decipher NDJSON] --> sy[synthetic]
  pro[pro: own LightGBM model] -- warm start --> am & yo & fc & sy
  am & yo & fc & sy --> cal[per-level calibrator<br/>partial pooling]
  cal --> api[POST /v1/xg]
```

**Each level trains on its own data.** The amount of data decides how:

| A level's training shots | Strategy | What it learns |
|---|---|---|
| at least `independent_min_shots` (3,000) | **independent** | A LightGBM model of its own, plus a light calibrator for its attributes |
| 1 to 2,999 | **transfer** | Starts from the pro model; a calibrator fitted on its own shots shifts it. A prior keeps the shift sensible when data is thin |
| none | **prior** | The pro model shifted by the level's prior (an assumption, listed in `levels.yaml`) |

A level moves up a row automatically on its next training run once it has enough tagged shots.
`report.json` records the strategy each level used.

**Features.** All of these describe the chance, at every level:

- **Geometry:** distance and goal-mouth angle, measured in real metres on the real pitch. A youth 7v7 goal is 3.66 m wide, not 7.32 m.
- **Shot context:** body part, situation (open play, counter, set piece, free kick), first time, under pressure, and assist type (through ball, cross, cutback, ...).
- **Freeze frame**, when the data has one: defenders in the shooting cone, defenders within 3 m, nearest defender, and the keeper's position.

Missing inputs stay missing and LightGBM learns how to handle them. A shot with only `x`, `y` and
`level` still gets a sensible value. Distance and angle are monotone constraints, so a shot from
further out can never score higher than the same shot from closer in.

**Level attributes** (`levels.yaml`) feed the calibrator:

| Level | Attributes |
|---|---|
| amateur | `tier`, `keeper_quality` (1-5), `surface` |
| youth | `age_years`, `format` (picks the pitch and goal size), `keeper_quality` |
| fc | `difficulty`, `shot_technique`, `keeper_rating` |

**Penalties** use a beta-binomial conversion rate for each level.

**Players.** A shooter's finishing skill is a shift on the log-odds. It is estimated from their
shots, goals and xG, and pulled toward a prior that can come from a rating (an FC finishing
rating, or a coach's 1-5 grade). A player who scores 6 from 2 xG in 20 shots is mostly lucky,
and the estimate reflects that. `xg` stays the measure of the chance itself, and team totals use it.
`player_adjusted_xg` is the probability that *this* player scores it.

## Data

| Source | Level | Licence |
|---|---|---|
| [StatsBomb open data](https://github.com/statsbomb/open-data) (with 360 freeze frames) | pro | Free for non-commercial use with attribution to StatsBomb |
| [Wyscout public dataset](https://figshare.com/collections/Soccer_match_event_dataset/4415000), Pappalardo et al. 2019 | pro | CC BY 4.0 |
| Tagged CSV ([template](data/templates/tagged_shots.csv)) | amateur, youth, fc | yours |
| football-decipher generator NDJSON | synthetic (pipeline tests only) | yours |

Raw data and trained models are kept out of git (`data/raw/`, `models/`).

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

```powershell
# Pro data (downloads one JSON file per match; pick competitions with --competition id:season)
.venv\Scripts\football-xg fetch-statsbomb --dest data/raw/statsbomb
# Train every level, test on 20% of matches held out
.venv\Scripts\football-xg train --statsbomb data/raw/statsbomb --wyscout data/raw/wyscout/events_England.json --tagged data/tagged/amateur.csv --out models/latest
# Serve
.venv\Scripts\football-xg serve --model models/latest --port 8070
```

```http
POST /v1/xg
{"shots": [{"level": "youth", "x": 96, "y": 30, "body_part": "right_foot",
            "attributes": {"format": "7v7", "age_years": 11},
            "player": {"shots": 40, "goals": 12, "xg": 9.5}}]}
```

Other endpoints: `GET /v1/levels`, `GET /v1/model`, `POST /v1/xg/canonical` (football-decipher
shot events, unchanged), and `POST /v1/players/skill`. Coordinates are always canonical: 105 x 68,
attacking toward x = 105.

See [docs/design.md](docs/design.md) for the design choices.
