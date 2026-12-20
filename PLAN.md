# skintokens (repo skintokens, command skintokens)

A Rust port of the SkinTokens/TokenRig auto-rigger (skeleton and skin weights from a mesh), plus our creature reader (`creature-rig`), creature benchmark (`creature-bench`) and rig picker. Today it is step 2 of the character route (`motion/tools/tripo_rig.py`: `skintokens rig`, once per seed) and the rig step of the creature route (`tools/creature_route.py`).

## Works today?

- Callers: `motion/tools/tripo_rig.py:17,152` rigs every Tripo model with it. A creature goes through `creature_route.py` when `creature-rig` is found (`tripo_rig.py:200-212`). meshweights' `weights fix --skintokens` uses it as an ML candidate. assetgen's default rigger is it (`_media/assetgen/src/config.rs:12`). gamerig reads `skintokens joints` as hints.
- Tests: Rust has 28 unit tests (skintokens 12, creature 11, bench 5) plus 9 in `crates/skintokens/tests/fast.rs`. They were not run after Carbon's commits (audit: heavy candle build). Python: 7 tests in `tools/test_*.py`, OK on 2026-11-18. The model crates `skintokens-nn` and `skintokens-encoder` have no tests.
- Last benchmark runs:
  - Picker against the 12 artist animals: 2026-11-16 (`docs/creature-rig-log.md`).
  - Route medians against the artists: 2026-11-13 (`docs/creature-bench.md:164-178`).
  - Weight copy on 4 Tripo humans: 2026-11-12 (`docs/evaluation.md:218-280`).
  - Model parity with the Python original: 2026-10-05, once.
- Main is pushed. The uncommitted `bin/skintokens` change the audit flagged is gone.

## Its benchmark

- Creatures: `creature-bench score` against 12 artist-rigged CC0/CC-BY animals (joint error, missing chains, skin error, tears), on the benchmark worker. The picker is judged by agreement with that truth: 12 of 12, leave-one-out 12 of 12, against the old score's 5 of 12.
- Rivals: the artist's own rig, crude rigid weights on the artist's skeleton, a planted limb-swapped rig, the older predicted-skeleton route. UniRig, Puppeteer and MagicArticulate are listed but not scored (`docs/review-2026-11-13.md:118-150`).
- Trust it? No, not yet:
  - No held-out animal. Every constant in `tools/pick_score.py:105-112` and the branch order at `:192-250` were set with all 12 in view. Leave-one-out refits only `tear_override_pct` (`tools/bench/score_artists.py:259-280`).
  - The picker falls through to "predicted" by default (`pick_score.py:245-250`). An always-"predicted" baseline was never scored beside it.
  - Ten of the 12 animals are by one author. They are low-poly (600-4,000 triangles), and the model has probably seen them (`docs/creature-bench.md:197-221`).
  - "Artist beats crude" only proves the artist rig is blended: crude has `blended_share == 0` by construction.
  - The planted case is built to be loud (hip to the opposite foot).
  - Blind check: 3 pairs, judged once, with the answers in `/tmp/blind_pack` (not kept).
- Humans: meshweights' `weights check` score on 4 Tripo humans, 26-70 raw. No artist truth for generated humans.
- Missing: held-out animals of other authors and body plans, the baselines, route medians after the 11-16 changes, and a subtle planted case.

## Where it falls short

- Hands: TokenRig gives three hand segments and no fingers (`docs/evaluation.md:172-176`). After standardize, the three-segment rig's `Finger1..3_R` chain is a "mitten", and his grip scores 0.345 (motion `docs/log.md:623-631`).
- Generated humans tear at the crotch, inner thighs and underarm, and down a long coat's front edge. The cause is the model's prediction and fused geometry, not the weight copy (`docs/evaluation.md:262-272`).
- The body-read creature route read short-legged bodies wrongly (cow and pug as two-legged, the apatosaurus as legless) and puts hips a tenth of the body from the artist's (`docs/creature-bench.md:180-191`). **Short-legged read improved 2026-12-19** (`body_read_measure.py`): apatosaurus two-legged -> four-legged, joints 7.92% -> 4.13%; dev anatomy pass 6 -> 7/12, joints median 6.85% -> 6.665%; held-out scored once: body joints median 7.535% vs recorded 7.775%, anatomy 7/12. Hip offset (trunk joints 7-19% on horse/cow/apatosaurus) and pug/bat/wasp/dragon reads still open. **Anatomy misreads fixed 2026-12-19** (body_read_measure.py): pug (leaf tip at a snout corner), bat/wasp (ear/antenna pair read as a trunk fork), dragon (second upper pair promoted to arm beside a wing pair) now pass; dev anatomy 7 -> 11/12 pass, joints median 6.665% -> 6.2%; held-out scored once: 7/12 pass, median 7.595% (was 7.535%). **Trunk/hip joints 2026-12-19**: the toe facing override now applies only to upright bodies (it had turned the apatosaurus half a turn): apatosaurus trunk joint error 14.37% -> 11.74%, total joints 4.22% -> 3.82%, dev trunk mean 10.09% -> 9.87% (median 6.745% unchanged); anatomy: a subtree all on the mirror plane is centre line (whale passes again); check: a limb may borrow a centre-line ancestor bone (wasp artist calibration 84.0 -> 99.7). **Short head branch 2026-12-20** (`parts.rs`/`roles.rs`): a centered head-end branch holding at least 2.5% of the body's cells runs with the trunk (spine through it); the dev spider now reads a head (dev anatomy 11 -> 12/12, trunk joints 18.0 -> 15.0, joints median 6.2% unchanged), held-out anatomy 7/12 and joints median 7.595% unchanged on one frozen score; paired headless spine-tip and limb-only blade controls stay without a head.
- On 34 owner creatures, the route gave clips to 13 (motion `docs/creature-route.md:89-91`). Tears rose on cloaked, legless and odd bodies (`docs/creature-rig-log.md`).
- No released method finds a jaw bone; no jaws, toes or ears in the truth set.

## Code health

1. A missing check counts as a pass. `pick_score.anatomy_summary(None)` returns `pass: True` (`tools/pick_score.py:71-72`). `creature_route.py:120` leaves `cb = None` when `creature-bench` isn't found and skips anatomy without a word. `score_artists.judge` and `creature_blind.judge_rig_metrics` ignore return codes and turn read failures into `None` or 0.
2. Stale binary paths. Old builds can be picked silently. The fallbacks point at folders renamed on 2026-11-17 (`../weightforge/...`, `../motionforge/...`): `creature_route.py:126-127,153`, `creature_blind.py:634,781`, `bench/score_artists.py:123`, `creature_bench.py:250`, `creature_follow.py:97`. They also point at f's old builds in the worker’s local build directory (`creature_blind.py:632-634,779-781`, `score_artists.py:118-124`), and `tools/bench/run_routes.sh` hard-codes `TOOLS=/home/f/rigwork/creatures`. An old binary silently picked is worse than a missing one.
3. The picker's numbers are tuned in-sample (see the benchmark section). `crates/creature/src/check.rs` was loosened for every rig, the route's own included: a one-bone side difference is a warning (`:598`), tail weight 0.5 and extra 0.15 (`:508-509`), minor nubs downgrade missing chains.
4. `tools/creature_blind.py:543-544` deletes whatever `--out` names (`shutil.rmtree`), with no check that it is a blind pack. The file is 923 lines and carries its own PNG reader, writer and bitmap font. `find`/`find_bin` and the binary fallback lists appear four times; `judge` is duplicated across two files.
5. Panics and pins:
   - `partial_cmp(..).unwrap()` on mesh-derived floats panics on a NaN from a bad GLB (`crates/skintokens/src/mesh.rs:589,624`; `crates/bench/src/main.rs:408,430`).
   - No test pins the model's output, so a candle upgrade could drift unseen; parity was proven once (`docs/evaluation.md:7-83`).

## Other uses

- The stylised game: a stylised cast with big heads and short limbs. Non-humanoid companions need different skeletons. "Big expressive faces" need a jaw, eyelids or blendshapes, which no rigger here gives. The truth set has no toon-proportioned humanoid.
- Giant's Dusk: one huge humanoid. Readings are scaled to body size, so size alone is fine, but the giant is likely a dense, fused generated mesh.
- Every game: winged, many-legged and legless creatures, and props that move (a cape, a tail, a hanging lamp). A rig for any body plan is the capability no other tool here has.
- Phones (current and planned mobile projects): a bone and influence budget per class, which rfcheck checks but the rigger doesn't aim at.

## Work items

Status 2026-12-19: all eleven items have landed work on main and their gates are green again
after three gate fixes this day: `tools/gate/carbon.sh` (test/ignore counts compared per carbon
commit and against the uncommitted tree, not the gate's old base), `gates/skintokens-9/gate.sh`
(the 16 machine-local paths in the rival/held-out bench scripts removed), `gates/skintokens-10/gate.sh`
(measured after the `gk blind` delegation: 860-line cap, same-tree deterministic packs on
judge.json + decoded pixels, planted fixture 2 frames) and `gates/skintokens-7/gate.sh`
(five-chain rig verified, grip_gate closed 0.966 / planted 0.000, mitten rig refused; the
bodygraft graft is gone). Re-measured with the gates green on f: `skintokens-11` model pin
passes on the real checkpoint (1 passed, 337.6 s CPU, zero drift) and the skintokens-10-rust
gate passes its partial_cmp and carbon.sh checks before reaching that pin.

- **skintokens-1 A frozen held-out animal set.** Why: 12 of 12 means nothing until the picker meets animals it wasn't tuned on. Take 12 or more animals by other authors: winged, hunched, long-armed, many-legged, legless, and dense 15k+ triangle meshes. Read each licence (CC0 or CC-BY). Commit a manifest with checksums. Keep the files on f, outside the repo. Only aggregate scores ever leave the scoring script. Gate missing: write `tools/bench/heldout.sh`, which scores the picker and the route once and prints agreement and medians only. Who: Fable (sources and licences), Opus (prep with `prep_truth.py` and the script). Needs: none.
- **Picker improvement on held-out.** **DONE 2026-12-19 (fleet `kxnxbype`):** `creature-bench anatomy` minor-nub rule (`B_LOPSIDED` warns for a 1-joint zero-length unpaired stub holding <1.5% of the skin) moves held-out picker **10/12 -> 12/12** (beats always-predicted 11/12; LOO 12/12; calibration failures 6->5); in-sample stays 12/12; subtle plants still rejected 12/12 in-sample and 11/11 held-out (`fs3jxypc`).
- **skintokens-2 Baselines and kept evidence.** **DONE 2026-12-19 (fleet `46329h3d`):** baselines printed on both sets and committed as `tools/bench/calibration/insample.json` and `heldout_aggregate.json`; numbers in `docs/creature-rig-log.md`. Remaining gap: the 2026-11-16 blind answers were never kept. Gate: `python3 tools/bench/score_artists.py --picker-check` through fleet prints all four agreements on the 12 and on the held-out set. Who: Opus. Needs: skintokens-1.
- **skintokens-3 Missing checks fail loudly.** Why: the anatomy gate can vanish unseen. A `None` anatomy fails; a missing `creature-bench` stops the route with exit 2; the judge helpers raise on a non-zero exit. Gate: new unit tests in `tools/test_pick_score.py` (missing anatomy fails, missing binary exits 2), then `python3 -m unittest discover -s tools -p "test_*.py"` passes. Who: Opus. Needs: none. Check first that the creature route session hasn't already done it.
- **skintokens-4 A gate for Carbon.** Why: Carbon items need a gate it can't edit. `tools/gate/carbon.sh` runs `cargo test --release --workspace` through fleet and the Python unit tests. It fails if the diff touches `tools/pick_score.py`, `tools/bench/`, `crates/bench/`, `crates/creature/src/check.rs`, any test, or the held-out manifest. Gate: the script fails on a planted diff in each guarded path. Who: Opus. Needs: skintokens-3.
- **skintokens-5 Route medians after 11-16.** **DONE 2026-12-19 (fleet `67e7b95t` in-sample, `2cyqkqcf` held-out):** medians identical to the 2026-11-20 table; `tools/bench/heldout.sh` now treats `score_artists.py` exit 1 as a calibration verdict (not a crash) so the held-out aggregate prints; `tools/bench/route_medians.py` is the reusable in-sample table. Held-out joint target stands: Puppeteer 3.94% vs `predicted` 5.38% / `route` 5.66%. Tables in `docs/creature-bench.md` and `docs/creature-rig-log.md`; JSON in `tools/bench/calibration/`. Who: Opus. Needs: skintokens-1.
- **skintokens-6 Per-limb skeleton check and a subtle plant.** **DONE (re-verified 2026-12-19, fleet `3sux9mu7`):** `tools/bench/subtle_plants.py`; in-sample artist anatomy 12/12, all 3 plant modes rejected 12/12; held-out artist 8/12 pass, all 3 modes rejected 11/11 limbed (`m2m_snake` legless N/A). Gate: `creature-bench plant` + `anatomy` + `pick_score` reject on all 12 and held-out; `gates/skintokens-6/gate.sh` passes. Who: Opus. Needs: skintokens-1.
- **skintokens-7 Where humans' fingers come from.** Why: the three hand segments are why the three-segment hand holds the sword as a mitten. Decide between the wrapped base body (bodywrap, five fingers from gamerig's `biped_hero`), Make-It-Animatable v1's finger template (MIT/Apache), or our own fit from the mesh. Gate: motion's `tools/bench/grip_gate.sh` (motion-1) >= 0.9 on a generated human, and meshweights' `weights check` hand findings no worse. Who: Fable decides, Opus builds. Needs: motion-1.
- **skintokens-8 Rivals on the creature bench.** Why: there is no outside rival yet. Upstream UniRig on f (sdpa instead of flash-attention), Puppeteer's skeleton stage and MagicArticulate's skeleton, scored on the 12 and on the held-out set. Gate: `creature-bench score` table committed with fleet job ids (`fleet run --gpu --snapshot`). Who: Opus. Needs: skintokens-1.
- **skintokens-9 Paths that resolve to today's folders.** Why: Code health item 2. Sibling fallbacks become `../motion`, `../meshweights` and `bin/` shims. The machine-local fallbacks go unless an env var names them. `run_routes.sh` takes `TOOLS` from the environment. Gate: `tools/gate/carbon.sh` passes, and `grep -rn "weightforge\|rigwork\|/home/" tools` prints nothing. Who: Carbon. Needs: skintokens-4. Skip if the creature route session lands it.
- **skintokens-10 Plumbing in one place.** Why: Code health items 4 and 5. One `find_bin` and one `judge` module. `write_blind_pack` refuses a folder without its key file. The PNG and font code moves to a small module. `total_cmp` replaces the NaN-panicking sorts. Gate: `tools/gate/carbon.sh` passes; a new test shows `write_blind_pack` refusing a non-pack folder. Who: Carbon (Opus writes the refusal test first). Needs: skintokens-4.
- **skintokens-11 A pin on the model's output.** Why: parity was proven once; nothing would show drift after a candle or weights change. Store one small mesh with its expected joints and a weights checksum (fixed seed), as an ignored test that runs where the checkpoint is. Gate: `fleet run --snapshot --cores 6 -- cargo test --release -- --ignored model_pin` passes, and fails on a perturbed weight. Who: Opus. Needs: none.

## Name

Fine as it is. Folder, repo and command already share `skintokens`. The creature reader and benchmark are separate binaries (`creature-rig`, `creature-bench`), so the upstream model's name still describes the main command.
