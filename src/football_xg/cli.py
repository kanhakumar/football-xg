"""Command line: fetch data, train, predict, serve."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from .levels import LevelRegistry
from .shot import Shot


def _load_shots(args, registry: LevelRegistry) -> list[Shot]:
    from .data import canonical, statsbomb, tagged, wyscout

    shots: list[Shot] = []
    for d in args.statsbomb or []:
        shots += statsbomb.load_dir(d, level="pro")
    if args.wyscout:
        shots += wyscout.load_files(args.wyscout, level="pro")
    for f in args.canonical or []:
        shots += canonical.load_ndjson(f, level="synthetic", source="synthetic")
    for f in args.tagged or []:
        shots += tagged.load_csv(f, registry)
    return shots


def cmd_fetch_statsbomb(args) -> int:
    from .data import statsbomb

    comps = None
    if args.competition:
        comps = [tuple(int(x) for x in c.split(":")) for c in args.competition]
    n = statsbomb.fetch(args.dest, comps, args.max_matches)
    print(f"{n} matches in {args.dest}")
    return 0


def cmd_train(args) -> int:
    from .train import train

    registry = LevelRegistry.load(args.levels)
    shots = _load_shots(args, registry)
    if not shots:
        print("no shots: pass --statsbomb, --wyscout, --canonical or --tagged", file=sys.stderr)
        return 2
    model, rep = train(shots, registry, seed=args.seed, test_fraction=args.test_fraction)
    out = Path(args.out)
    model.save(out)
    (out / "report.json").write_text(json.dumps(rep, indent=2), "utf-8")
    print(f"model {model.meta['version']} -> {out}")
    for name, r in rep["levels"].items():
        line = f"  {name:10s} {r['strategy']:11s} base={r['base']:16s} train={r['train_shots']}"
        if "test" in r:
            m, f = r["test"]["model"], r["test"]["formula"]
            line += (f"  test n={m['shots']} logloss {m['log_loss']} (formula {f['log_loss']},"
                     f" constant {m['log_loss_constant']}) auc {m['auc']} ece {m['ece']}")
            if "provider_xg" in r["test"]:
                line += f" provider logloss {r['test']['provider_xg']['log_loss']}"
        print(line)
    return 0


def cmd_predict(args) -> int:
    from .api import load_model
    from .data import tagged

    registry = LevelRegistry.load(args.levels)
    model = load_model(registry, args.model)
    shots = tagged.load_csv(args.input, registry, default_level=args.level)
    rows = model.explain(shots)
    w = csv.DictWriter(sys.stdout, fieldnames=["id", "level", "xg", "player_adjusted_xg", "basis"],
                       extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return 0


def cmd_serve(args) -> int:
    import os

    import uvicorn

    os.environ["XG_MODEL_DIR"] = args.model
    from .api import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="football-xg")
    p.add_argument("--levels", help="levels.yaml to use instead of the packaged one")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch-statsbomb", help="download StatsBomb open data")
    f.add_argument("--dest", default="data/raw/statsbomb")
    f.add_argument("--competition", action="append",
                   help="competition_id:season_id (repeatable); default every one")
    f.add_argument("--max-matches", type=int)
    f.set_defaults(fn=cmd_fetch_statsbomb)

    t = sub.add_parser("train", help="train every level and write a model directory")
    t.add_argument("--statsbomb", action="append", help="StatsBomb data/ directory (pro)")
    t.add_argument("--wyscout", action="append", help="Wyscout events_*.json file (pro)")
    t.add_argument("--canonical", action="append", help="football-decipher NDJSON (synthetic)")
    t.add_argument("--tagged", action="append", help="tagged CSV (amateur, youth, fc)")
    t.add_argument("--out", default="models/latest")
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--test-fraction", type=float, default=0.2)
    t.set_defaults(fn=cmd_train)

    pr = sub.add_parser("predict", help="xG for a tagged CSV, as CSV on stdout")
    pr.add_argument("input")
    pr.add_argument("--model", default="models/latest")
    pr.add_argument("--level")
    pr.set_defaults(fn=cmd_predict)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--model", default="models/latest")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8070)
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
