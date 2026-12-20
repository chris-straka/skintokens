#!/usr/bin/env python3
"""Measure the body-read (`creature-rig rig`) alone on a bench set.

    python3 tools/bench/body_read_measure.py BENCH [--json OUT.json] [--ids a,b]

For each animal in BENCH/animals.tsv:
  1. `creature-rig rig bare.glb OUT.glb [--json OUT.json]` (no model, no weights fix),
  2. `creature-bench anatomy OUT.glb` (no-artist check),
  3. `creature-bench score truth.glb OUT.glb` (joint error vs the artist),
and prints one line per animal: body kind, limb counts, anatomy result, joints %, and how
many of the artist's chains are missing. Aggregate medians print at the end.
"""
import argparse
import json
import os
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import toolpaths  # noqa: E402


def med(vals):
    xs = [v for v in vals if v is not None]
    return round(statistics.median(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench")
    ap.add_argument("--ids", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--creature-rig", default="")
    ap.add_argument("--creature-bench", default="")
    a = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(HERE))
    cr = toolpaths.find("creature-rig", a.creature_rig, "CREATURE_RIG_BIN", [
        os.path.join(repo, "target/release/creature-rig"),
    ])
    cb = toolpaths.find("creature-bench", a.creature_bench, "CREATURE_BENCH_BIN", [
        os.path.join(repo, "target/release/creature-bench"),
    ])
    with open(os.path.join(a.bench, "animals.tsv")) as fh:
        ids = [ln.split("\t")[0] for ln in fh if ln.strip()]
    if a.ids:
        want = {x.strip() for x in a.ids.split(",") if x.strip()}
        ids = [x for x in ids if x in want]

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for aid in ids:
            adir = os.path.join(a.bench, "animals", aid)
            bare = os.path.join(adir, "bare.glb")
            truth = os.path.join(adir, "truth.glb")
            out = os.path.join(tmp, f"{aid}.glb")
            rj = os.path.join(tmp, f"{aid}.rig.json")
            aj = os.path.join(tmp, f"{aid}.anatomy.json")
            sj = os.path.join(tmp, f"{aid}.score.json")
            r = toolpaths.run([cr, "rig", bare, out, "--json", rj], timeout=900)
            if r["code"] not in (0, 1) or not os.path.isfile(out):
                rows.append({"id": aid, "error": f"rig exit {r['code']}: {(r['err'] or r['out'])[-200:]}"})
                print(f"{aid}: rig failed: {(r['err'] or r['out'])[-200:]}")
                continue
            info = json.load(open(rj))
            ar = toolpaths.run([cb, "anatomy", out, "--json", aj], timeout=300)
            an = json.load(open(aj)) if os.path.isfile(aj) else {}
            sr = toolpaths.run([cb, "score", truth, out, "--json", sj], timeout=900)
            sc = json.load(open(sj)) if os.path.isfile(sj) else {}
            fails = [f.get("code") for f in an.get("findings", []) if f.get("severity") == "fail"]
            sk = sc.get("skeleton") or {}
            rec = {
                "id": aid,
                "kind": info.get("kind"),
                "upright": info.get("upright"),
                "limbs": {l["name"]: len(l["bones"]) for l in info.get("limbs", [])},
                "anatomy_pass": bool(an.get("pass")),
                "anatomy_fails": fails,
                "joints_pct": sk.get("joint_error_pct"),
                "missing_chains": len(sk.get("missing_chains") or []),
                "trunk_joint_error_pct": sk.get("trunk_joint_error_pct"),
                "skin_mean_pct": (sc.get("skin") or {}).get("mean_pct"),
                "bones": len(info.get("bones", [])),
            }
            rows.append(rec)
            print(
                f"{aid:14s} {str(rec['kind']):11s} limbs={','.join(f'{k}:{v}' for k, v in rec['limbs'].items()):60s} "
                f"anat={'pass' if rec['anatomy_pass'] else 'FAIL ' + ' '.join(fails):28s} "
                f"joints={rec['joints_pct']}% miss={rec['missing_chains']} bones={rec['bones']}"
            )
    ok = [r for r in rows if "error" not in r]
    print(
        f"\nN={len(ok)}: kinds={{{', '.join(f'{k}: {sum(1 for r in ok if r['kind'] == k)}' for k in sorted({r['kind'] for r in ok}))}}}; "
        f"anatomy pass {sum(1 for r in ok if r['anatomy_pass'])}/{len(ok)}; "
        f"joints median {med([r['joints_pct'] for r in ok])}%, missing-chain animals {sum(1 for r in ok if r['missing_chains'] > 0)}/{len(ok)}"
    )
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "joints_median": med([r['joints_pct'] for r in ok])}, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
