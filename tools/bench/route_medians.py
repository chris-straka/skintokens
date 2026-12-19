#!/usr/bin/env python3
"""Aggregate route medians on a bench set (`skintokens-5`), stdlib only.

    python3 tools/bench/route_medians.py BENCH [--tag new2] [--json OUT.json]

Scores every animal in `BENCH/animals.tsv` with `creature-bench score`:
  - artist  : truth.glb vs truth.glb (control, 0)
  - crude   : truth.glb vs `creature-bench rigid` of truth (crude weights)
  - route   : truth.glb vs `<tag>/<id>.glb` (the picked route rig)
  - predicted: truth.glb vs `<tag>/try.pred<seed>.glb` for the seed the
               route kept as best (`report.json` tries[0].predicted.seed,
               else the first pred file present)
  - body    : truth.glb vs `<tag>/try.glb` (the body-read rig)
Prints the aggregate median table (never per-animal numbers) and writes the
JSON: joints median, missing-chain animals, skin mean/p95, weights-only.
"""
import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import toolpaths  # noqa: E402


def score_one(cb, truth, cand, out_p):
    r = toolpaths.run([cb, "score", truth, cand, "--json", out_p], timeout=900)
    if r["code"] != 0 or not os.path.isfile(out_p):
        err = (r["err"] or r["out"] or "").strip()[-300:]
        print(f"route_medians: creature-bench score failed (exit {r['code']}): {err}", file=sys.stderr)
        raise SystemExit(2)
    with open(out_p) as fh:
        d = json.load(fh)
    return {
        "joints_pct": d["skeleton"]["joint_error_pct"],
        "missing_chains": len(d["skeleton"]["missing_chains"]),
        "skin_mean_pct": d["skin"]["mean_pct"],
        "skin_p95_pct": d["skin"]["p95_pct"],
        "weights_only_pct": (d.get("skin_weights_only") or d.get("weights_only") or {}).get("mean_pct"),
    }


def med(vals):
    xs = [x for x in vals if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench")
    ap.add_argument("--tag", default="new2")
    ap.add_argument("--json", default="")
    ap.add_argument("--only-ids", default="")
    ap.add_argument("--creature-bench", default="")
    a = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(HERE))
    cb = toolpaths.find("creature-bench", a.creature_bench, "CREATURE_BENCH_BIN", [
        os.path.join(repo, "target/release/creature-bench"),
    ])
    with open(os.path.join(a.bench, "animals.tsv")) as fh:
        ids = [ln.split("\t")[0] for ln in fh if ln.strip()]
    if a.only_ids:
        want = {x.strip() for x in a.only_ids.split(",") if x.strip()}
        ids = [x for x in ids if x in want]

    routes = {"artist": [], "crude": [], "route": [], "predicted": [], "body": []}
    tmp = os.path.join(a.bench, ".route_medians_tmp")
    os.makedirs(tmp, exist_ok=True)
    for aid in ids:
        adir = os.path.join(a.bench, "animals", aid)
        truth = os.path.join(adir, "truth.glb")
        rdir = os.path.join(adir, a.tag)
        routes["artist"].append(score_one(cb, truth, truth, os.path.join(tmp, f"{aid}.artist.json")))
        crude_glb = os.path.join(tmp, f"{aid}.crude.glb")
        rr = toolpaths.run([cb, "rigid", truth, crude_glb], timeout=900)
        if rr["code"] != 0:
            print(f"route_medians: rigid failed (exit {rr['code']})", file=sys.stderr)
            raise SystemExit(2)
        routes["crude"].append(score_one(cb, truth, crude_glb, os.path.join(tmp, f"{aid}.crude.json")))
        picked = os.path.join(rdir, f"{aid}.glb")
        if os.path.isfile(picked):
            routes["route"].append(score_one(cb, truth, picked, os.path.join(tmp, f"{aid}.route.json")))
        body_glb = os.path.join(rdir, "try.glb")
        if os.path.isfile(body_glb):
            routes["body"].append(score_one(cb, truth, body_glb, os.path.join(tmp, f"{aid}.body.json")))
        pred_glb = None
        rep_path = os.path.join(rdir, "report.json")
        if os.path.isfile(rep_path):
            with open(rep_path) as fh:
                rep = json.load(fh)
            tries = rep.get("tries") or []
            if tries and isinstance(tries[0].get("predicted"), dict):
                seed = tries[0]["predicted"].get("seed")
                if seed is not None:
                    cand = os.path.join(rdir, f"try.pred{seed}.glb")
                    if os.path.isfile(cand):
                        pred_glb = cand
        if not pred_glb:
            for k in (1, 2, 3):
                cand = os.path.join(rdir, f"try.pred{k}.glb")
                if os.path.isfile(cand):
                    pred_glb = cand
                    break
        if pred_glb:
            routes["predicted"].append(score_one(cb, truth, pred_glb, os.path.join(tmp, f"{aid}.pred.json")))

    agg = {}
    for name, items in routes.items():
        agg[name] = {
            "n": len(items),
            "joints_median_pct": med([x["joints_pct"] for x in items]),
            "missing_chain_animals": sum(1 for x in items if x["missing_chains"] > 0),
            "skin_mean_median_pct": med([x["skin_mean_pct"] for x in items]),
            "skin_p95_median_pct": med([x["skin_p95_pct"] for x in items]),
            "weights_only_median_pct": med([x["weights_only_pct"] for x in items]),
        }
    print("| Rig | N | Joints med | Missing chain | Skin mean med | Skin p95 med | Weights-only med |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in ("artist", "crude", "route", "predicted", "body"):
        m = agg[name]
        f = lambda v: "-" if v is None else f"{v:.2f}%"  # noqa: E731
        print(
            f"| {name} | {m['n']} | {f(m['joints_median_pct'])} | "
            f"{m['missing_chain_animals']} of {m['n']} | {f(m['skin_mean_median_pct'])} | "
            f"{f(m['skin_p95_median_pct'])} | {f(m['weights_only_median_pct'])} |"
        )
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as fp:
            json.dump({"bench": os.path.basename(os.path.abspath(a.bench)), "tag": a.tag, "route_medians": agg}, fp, indent=1)
            fp.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
