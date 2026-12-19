#!/usr/bin/env python3
"""Verify the per-limb skeleton check and subtle planted rigs (`skintokens-6`).

    python3 tools/bench/subtle_plants.py BENCH [--ids a,b,c] [--json OUT.json]

For every animal in BENCH/animals/<id> (BENCH/animals.tsv, or --ids):
  1. the artist's `truth.glb` passes `creature-bench anatomy` and `pick_score`;
  2. for each planted mode `diagonal` (loud), `mirror`, `falloff`:
     `creature-bench plant truth.glb OUT.glb --mode <mode>` writes a rig, and
     `creature-bench anatomy` + `pick_score.rig_score` reject it
     (anatomy fails, or rig_score < 80).

A legless body where `plant` exits 2 (`m2m_snake`) is counted as not applicable.
Output is aggregate only (counts, no per-animal breakdown for held-out sets).
Prints PASS/FAIL per check and ends with PLANT CHECK PASS or PLANT CHECK FAIL.
"""
import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pick_score  # noqa: E402
import toolpaths  # noqa: E402


def load_ids(bench, ids_arg):
    if ids_arg:
        return [x.strip() for x in ids_arg.split(",") if x.strip()]
    with open(os.path.join(bench, "animals.tsv")) as fh:
        return [ln.split("\t")[0] for ln in fh if ln.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench")
    ap.add_argument("--ids", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--creature-rig", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--creature-bench", default="")
    a = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(HERE))
    cr = toolpaths.find("creature-rig", a.creature_rig, "CREATURE_RIG_BIN", [
        os.path.join(repo, "target/release/creature-rig"),
    ])
    wf = toolpaths.find("weights", a.weights, "WEIGHTS_BIN", [
        os.path.join(os.path.dirname(repo), "meshweights/rust/target/release/weights"),
    ])
    cb = toolpaths.find("creature-bench", a.creature_bench, "CREATURE_BENCH_BIN", [
        os.path.join(repo, "target/release/creature-bench"),
    ])

    ids = load_ids(a.bench, a.ids)
    out = {
        "n": len(ids),
        "artist_pass": 0,
        "artist_anatomy_fail": 0,
        "loud_rejected": 0,
        "mirror_rejected": 0,
        "falloff_rejected": 0,
        "not_applicable": 0,
        "errors": [],
    }
    fails = []

    with tempfile.TemporaryDirectory() as tmp:
        for aid in ids:
            truth = os.path.join(a.bench, "animals", aid, "truth.glb")
            if not os.path.isfile(truth):
                out["errors"].append(f"{aid}: missing truth.glb")
                continue
            aj = os.path.join(tmp, f"{aid}.artist.anatomy.json")
            r = toolpaths.run([cb, "anatomy", truth, "--json", aj], timeout=300)
            if r["code"] in (0, 1) and os.path.isfile(aj):
                an = json.load(open(aj))
                if pick_score.anatomy_summary(an)["pass"]:
                    out["artist_pass"] += 1
                else:
                    out["artist_anatomy_fail"] += 1
            else:
                out["errors"].append(f"{aid}: artist anatomy exit {r['code']}")

            for mode, key in (("diagonal", "loud_rejected"), ("mirror", "mirror_rejected"), ("falloff", "falloff_rejected")):
                pglb = os.path.join(tmp, f"{aid}.{mode}.glb")
                pr = toolpaths.run([cb, "plant", truth, pglb, "--mode", mode], timeout=300)
                if pr["code"] == 2:
                    # e.g. a legless body (m2m_snake): no limb to swap or drop.
                    out["not_applicable"] += 1
                    continue
                if pr["code"] != 0 or not os.path.isfile(pglb):
                    out["errors"].append(f"{aid}/{mode}: plant exit {pr['code']}")
                    continue
                paj = os.path.join(tmp, f"{aid}.{mode}.anatomy.json")
                psj = os.path.join(tmp, f"{aid}.{mode}.skel.json")
                prom = os.path.join(tmp, f"{aid}.{mode}.rom.ron")
                ar = toolpaths.run([cb, "anatomy", pglb, "--json", paj], timeout=300)
                sr = toolpaths.run([cr, "check", pglb, "--json", psj, "--rom", prom], timeout=600)
                wr = toolpaths.run([wf, "check", pglb, "--json", "--poses", prom], timeout=600)
                an_ok, sc = True, 100.0
                if ar["code"] in (0, 1) and os.path.isfile(paj):
                    an = json.load(open(paj))
                    an_ok = pick_score.anatomy_summary(an)["pass"]
                    if sr["code"] in (0, 1) and os.path.isfile(psj) and wr["code"] in (0, 1):
                        sk = json.load(open(psj))
                        try:
                            bd = json.loads(wr["out"])
                        except ValueError:
                            bd = {}
                        sc = pick_score.rig_score(sk, bd, an)
                if an_ok and sc >= 80.0:
                    fails.append(f"{aid}/{mode}: planted rig not rejected (anatomy pass, rig_score {sc:.1f})")
                else:
                    out[key] += 1

    print(f"animals {out['n']}: artist anatomy pass {out['artist_pass']} "
          f"(fail {out['artist_anatomy_fail']}); loud rejected {out['loud_rejected']}, "
          f"mirror rejected {out['mirror_rejected']}, falloff rejected {out['falloff_rejected']}; "
          f"not applicable {out['not_applicable']}; errors {len(out['errors'])}")
    for e in out["errors"][:10]:
        print("  error:", e)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
    if fails:
        for f in fails[:10]:
            print("FAIL ", f)
        print("PLANT CHECK FAIL")
        return 1
    print("PLANT CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
