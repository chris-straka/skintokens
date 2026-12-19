#!/usr/bin/env bash
# Gate for skintokens-10 (game-tools docs/plans/skintokens.md), its Python part: plumbing in one
# place, and blind packs can't delete a folder.
#  - tools/toolpaths.py defines find() and run(); creature_route.py, creature_bench.py,
#    creature_follow.py and creature_blind.py define none of their own (find, find_bin, run,
#    run_cmd) and use it;
#  - tools/pngfont.py holds the PNG reader and writer and the bitmap font (FONT_5X7,
#    read_png_rgb, write_png_rgb, draw_text); creature_blind.py defines none of them (it may
#    import them back);
#  - blind packs are deterministic: two packs made by this tree from the same items and seed
#    have identical judge.json and identical decoded pixels in every pair_NN*.png (gk stamps a
#    per-file `tEXt gk <nonce>` chunk so raw file bytes differ by design), and the answer key
#    sits beside the pack, not inside it. The base for "unchanged" is 2f77489 (gk blind
#    delegation); the original 760-line cap and 56738bb byte-identity check predate that
#    delegation, which grew creature_blind.py 755 -> 850 lines and moved pack layout to gk's.
#  - tools/gate/carbon.sh passes: judges and tests untouched; the Python tests (the two
#    write_blind_pack refusal tests among them) and the Rust workspace green.
# Builds the Rust workspace (through fleet, about 8 cores). Prints PASS/FAIL per check, ends
# with GATE PASS or GATE FAIL.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2
SLUG=skintokens-10
FAILS=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; FAILS=$((FAILS + 1)); }
show() { sed 's/^/      /' | head -n "${2:-20}"; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
BASE=$(git log -1 --format=%H -- gates/$SLUG)
[ -n "$BASE" ] || { fail "cannot find the commit that added the gate"; BASE=HEAD; }

echo "== one place for the plumbing"
python3 - > "$T/ast.out" 2>&1 <<'PY'
import ast, os, sys
bad = []
def defs(f):
    if not os.path.exists(f):
        bad.append(f"{f} is missing"); return {}
    t = ast.parse(open(f).read())
    return {n.name: n for n in t.body if isinstance(n, (ast.FunctionDef, ast.Assign, ast.ClassDef)) and hasattr(n, "name")} | \
           {x.id: n for n in t.body if isinstance(n, ast.Assign) for x in n.targets if isinstance(x, ast.Name)}
tp = defs("tools/toolpaths.py")
for need in ("find", "run"):
    if need not in tp: bad.append(f"tools/toolpaths.py defines no {need}()")
pf = defs("tools/pngfont.py")
for need in ("FONT_5X7", "read_png_rgb", "write_png_rgb", "draw_text"):
    if need not in pf: bad.append(f"tools/pngfont.py has no {need}")
for f in ("tools/creature_route.py", "tools/creature_bench.py", "tools/creature_follow.py", "tools/creature_blind.py"):
    d = defs(f)
    for own in ("find", "find_bin", "run", "run_cmd"):
        if own in d and isinstance(d[own], ast.FunctionDef): bad.append(f"{f} still defines {own}()")
    if "toolpaths" not in open(f).read(): bad.append(f"{f} doesn't use toolpaths")
d = defs("tools/creature_blind.py")
for own in ("FONT_5X7", "read_png_rgb", "write_png_rgb", "draw_text"):
    if own in d and not isinstance(d[own], ast.ImportFrom): bad.append(f"tools/creature_blind.py still defines {own}")
n = sum(1 for _ in open("tools/creature_blind.py"))
if n > 860: bad.append(f"tools/creature_blind.py is {n} lines (at most 860)")
print("\n".join(bad))
sys.exit(1 if bad else 0)
PY
if [ $? -eq 0 ]; then pass "find/run in toolpaths.py, PNG and font in pngfont.py, no copies left"; else fail "plumbing:"; show < "$T/ast.out"; fi

echo "== blind packs deterministic (same items and seed, decoded pixels)"
cat > "$T/pack.py" <<'PY'
import os, sys
tools, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, tools)
import creature_blind as cb
os.makedirs(out + "_in", exist_ok=True)
pngs = []
for k, col in enumerate(([80, 120, 160], [180, 70, 60], [20, 200, 90])):
    p = os.path.join(out + "_in", f"p{k}.png")
    cb.write_png_rgb(p, 32, 24, bytearray(col * (32 * 24)))
    pngs.append(p)
items = [
    {"category": "claim", "subject": "fox", "a_name": "predicted", "b_name": "body", "a_pngs": [pngs[0], pngs[2]],
     "b_pngs": [pngs[1], pngs[1]], "truth_winner": "predicted", "pick_winner": "predicted", "old_winner": "body"},
    {"category": "control", "subject": "fox", "a_name": "same_a", "b_name": "same_b", "a_pngs": [pngs[0]],
     "b_pngs": [pngs[0]], "expected": "cant_tell"},
    {"category": "planted", "subject": "fox", "a_name": "clean", "b_name": "planted_swapped_limbs", "a_pngs": [pngs[2]],
     "b_pngs": [pngs[1], pngs[1]], "expected": "clean", "planted_metric_ok": True},
]
cb.write_blind_pack(items, os.path.join(out, "pack"), 20261119)
PY
R=$(pwd)
(cd "$T" && python3 "$T/pack.py" "$R/tools" "$T/a") > "$T/a.log" 2>&1
(cd "$T" && python3 "$T/pack.py" "$R/tools" "$T/b") > "$T/b.log" 2>&1
if [ ! -f "$T/a/pack/judge.json" ]; then fail "a pack was not made"; show < "$T/a.log"
elif [ ! -f "$T/b/pack/judge.json" ]; then fail "b pack was not made"; show < "$T/b.log"
else
  diffs=""
  [ "$(ls "$T/a/pack" | wc -l)" = "$(ls "$T/b/pack" | wc -l)" ] || diffs="$diffs (file count)"
  for f in $(cd "$T/a/pack" && ls); do [ -f "$T/b/pack/$f" ] || { diffs="$diffs missing:$f"; continue; }; done
  python3 - "$T/a/pack" "$T/b/pack" <<'PY' || diffs="$diffs content"
import json, sys, zlib, struct
a, b = sys.argv[1], sys.argv[2]
def judge(d):
    return json.load(open(d + "/judge.json"))
if judge(a) != judge(b):
    print("judge.json differs"); sys.exit(1)
def pixels(path):
    raw = open(path, "rb").read(); i = 8; idat = b""; w = h = 0
    while i < len(raw):
        ln = struct.unpack(">I", raw[i:i+4])[0]; tag = raw[i+4:i+8]; dat = raw[i+8:i+8+ln]
        if tag == b"IHDR": w, h = struct.unpack(">II", dat[:8])
        if tag == b"IDAT": idat += dat
        i += 12 + ln
    return w, h, zlib.decompress(idat)
for fn in sorted(x for x in __import__("os").listdir(a) if x.endswith(".png")):
    if pixels(f"{a}/{fn}") != pixels(f"{b}/{fn}"):
        print(f"png differs: {fn}"); sys.exit(1)
sys.exit(0)
PY
  [ -f "$T/a/pack.key.json" ] && [ -f "$T/b/pack.key.json" ] || diffs="$diffs key missing"
  [ ! -e "$T/a/pack.key.json" ] || ! ls "$T/a/pack" | grep -qi key || diffs="$diffs key leaked inside"
  if [ -z "$diffs" ]; then pass "pack deterministic: $(ls "$T/a/pack" | tr '\n' ' ')+ key beside"; else fail "pack differs:$diffs"; fi
fi

echo "== skintokens' gate"
GATE_BASE=$BASE bash tools/gate/carbon.sh
[ $? -eq 0 ] || FAILS=$((FAILS + 1))

if [ "$FAILS" -eq 0 ]; then echo "GATE PASS"; exit 0; else echo "GATE FAIL ($FAILS)"; exit 1; fi
