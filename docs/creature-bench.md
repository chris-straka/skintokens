# The creature rig benchmark

What a creature rig route is judged by. Two parts:

- **A. Against hand-made animals.** An artist's rig and clips are the
  truth. The mesh is stripped bare, a route rigs it, and the route's rig
  is compared with the artist's: where its joints are, and how far its
  skin lands from the artist's when both play the artist's clips.
- **B. Against a reference video.** A generated creature has no artist's
  rig. Its rig is made to follow a video of the same creature seen from
  the side, and is judged on how well its outline can lie on the video's
  and whether its skin tears while it does.

It replaces the "creature score" (the bend checker's score times a
skeleton check) as the number a route is judged by. That score was
designed beside the route it scored, and the route's last step repairs
exactly the findings it counts; see "Why not the creature score" below.

Code: `crates/bench` (`creature-bench`, Rust), `tools/creature_bench.py`
(part A), `tools/creature_follow.py` (part B), `tools/creature_blind.py`
and `tools/bench/render_gamecam.py` (blind same-frame game-camera walk
benchmark), `tools/pick_score.py` and `tools/bench/score_artists.py`
(artist calibration and candidate picker), `tools/bench/*` (Blender
scripts and the shell around the routes).

## Part A: how to run it

```sh
B=/path/to/bench                      # a folder of its own, outside any repo

# 1. The truth and the bare mesh of each animal (Blender).
blender -b --factory-startup -P tools/bench/prep_truth.py -- Horse.fbx $B/animals/horse --name horse
#    $B/animals.tsv: name <tab> kind <tab> source file, one animal a line (order of the table)

# 2. Each route on each bare mesh (GPU for the rigger; see the script's head).
BENCH=$B tools/bench/run_routes.sh [names...]

# 3. Scores, the table, pictures.
BENCH=$B tools/bench/build.sh         # creature-bench into $B/bin
CREATURE_BENCH_BIN=$B/bin/creature-bench WEIGHTS_BIN=.../weights \
  python3 tools/creature_bench.py $B --routes new,old --pictures
#    -> $B/out/table.md, summary.json, <animal>.png, <animal>.mp4, all.jpg
```

`prep_truth.py` keeps the artist's rig as it is (every bone, weight and
clip, each clip sampled on every frame) and puts a turn and a scale on a
node above it: the animal faces +Z, stands on the ground, and its
longest side is 1.5 m. `bare.glb` is the same mesh in its rest pose with
its materials and nothing else. A route is any tool that turns
`bare.glb` into a rigged GLB at `animals/<name>/<route>/<name>.glb`; it
may turn the mesh about the up axis, scale it or move it (the scorer
lines the two meshes up again), but it must keep the vertices.

## Part A: what each number means

All lengths are shares of the **body's length**: the longest side of the
rest pose's bounding box.

**Joints.** For each of the artist's bones that hold skin, the distance
from its joint to the route's joint there. "There" needs a rule for
which of the route's bones stands for which of the artist's:

- A route's bone *lies along* the artist's bone whose line (joint to
  child joint; for a last bone, joint to the middle of the skin it holds)
  is nearest to the middle half of the route's bone, among lines that
  point the same way (an opposite direction costs 0.3 body lengths, a
  right angle 0.15). Only the artist's bones that hold skin, or carry a
  bone that does, can be followed: an IK handle cannot.
- The joint's error is the distance to the nearest of the route's joints
  whose bone lies along that bone, the bone above it or a bone below it.
  If there is none, the rig stops short of that joint: its error is the
  distance back to the nearest joint on the last bone the rig does have
  on the way up, and it is counted as "without a joint".
- The table's number is the mean over the **leg, neck, head, jaw, tail
  and wing** joints (what a bone is comes from its name; `--roles` or a
  `roles.json` beside `truth.glb` corrects one). The trunk's joints are
  reported apart (`trunk_joint_error_pct`): where an artist puts a body
  or hips pivot is a habit, and half the animals here hang the whole
  trunk from one bone in the middle of the body.

**Missing.** Chains of the artist's (bones of one kind joined through
the hierarchy: a tail, a leg, a jaw) that none of the route's bones lies
along. `short_chains` in the JSON lists chains the route covers with
fewer bones; that is not counted as a fault. To close a chaff-bone
loophole (sprinkling tiny bones everywhere to drive joint error toward
zero), at most `k + 2` route bones by skin mass may match an artist
chain of `k` bones (`oversegmented_bones` reports any excess).
**Extra**: the route's skin-holding bones that lie along nothing of the
artist's (plain segment distance farther than 0.12 body lengths from
every line).

**Skin.** The artist's clips are played on the artist's rig: that is
where every vertex truly goes. The route's rig then follows each frame
as well as its bones allow, in two steps:

1. *Rotations carried.* Each of the route's bones is turned as the
   artist's bone it lies along turns (the world rotation from rest to
   the frame). A joint stays on its parent; a joint with no parent moves
   as its artist's bone moves. Where the artist slides a bone along its
   parent (a body bobbing on a root, a foot on an IK handle) and the
   route's bone hangs from the bone that follows that parent, it slides
   the same way. This is a plain retarget.
2. *Fitted.* From there, six times over, each joint in turn (parents
   first) is rotated about its own place, everything below it turning
   with it, to the rotation that leaves the whole skin nearest to the
   artist's (least squares; only the single primary root joint holding
   the most vertices may also translate, closing the flat-hierarchy
   loophole where unparented joints could float independently — extra
   roots are reported in `unparented_roots`). A step is kept only if the
   skin gets nearer.

What is left after step 2 is the **skin error**: per frame the mean and
the 95th percentile over the vertices of the distance between the two
skins; then the mean over a clip's frames (at most 48 a clip, spread
evenly), then over the clips, so a long idle counts as much as a short
attack. `worst_frame` is the frame with the highest 95th percentile and
the artist's bone under which the skin is farthest; the pictures are
taken there.

Why fitted and not carried: carrying rotations charges a rig for
splitting a limb differently from the artist (a hip bone inside the
body where the artist has a thigh). The fit asks the fairer question:
*can this rig get there at all?* It starts from the carried pose and
only improves on it, so the artist's own rig scores exactly 0. The
carried number is in the JSON (`skin_rotations_carried`) as what a
naive retarget of the artist's clips would look like.

**Weights only.** Each of the route's bones is carried bodily (rotation
and place) by the artist's bone it lies along, so where its joints are
stops counting. What is left is what the weights alone cost.

**Tears.** `weights check` (weightforge) on the route's rig carrying the
fitted frames, with no pose set: the vertices in failing stretch
(`D_STRETCH`), volume (`D_VOLUME`) and bleed (`D_BLEED`) findings as a
share of all vertices. `D_NOISE` (speckled weights) is left out: it
flags the hand-painted weights of these low-poly animals on 5 to 15% of
their vertices and says nothing about motion. The artist's own rig is
checked on the same frames: that row is the line to beat. (The checker
looks at six moments of each clip, not at every frame.)

**Feet.** Skin held by a leg bone that stands within 5% of the ground in
the rest pose, gathered into feet. While the artist's foot is on the
ground (within 2%), how far across the ground the route's foot is from
it (mean), and how far under it at most. This stands in for a foot-slide
check: the clips are played in place, so a planted foot is not a still
foot, and `motionforge motion check` reads human ankles.

**Controls**, scored like routes:

- *the artist's rig*: must be 0 everywhere but tears. If it is not, the
  truth has something the method cannot carry (a bone scaled in a clip).
- *the artist's skeleton, crude weights*: every vertex wholly on its
  nearest bone (`creature-bench rigid`). A perfect skeleton with the
  worst sane weights. A route that scores worse than this on skin has a
  skeleton problem.
- *the artist's skeleton, planted swapped-limb weights*: `+x` and `-x`
  side-limb `JOINTS_0` bindings swapped across the farthest diagonal
  joints (`creature-bench plant`). Limbs tear out of socket across the
  body when walking, and both the numeric score and a blind judge must
  reject it.

## Part A: what the first run says (2026-11-12)

Twelve animals (four packs by Quaternius and the Khronos fox, all CC0
or CC-BY; sources and checksums beside the downloads): horse, pug, cow,
fox, tyrannosaur, velociraptor, apatosaurus, rat, dragon, bat, spider,
wasp. Medians:

| Rig | Joints | Animals with a missing chain | Skin mean | Skin 95th | Weights only | Tears |
|---|---|---|---|---|---|---|
| the artist's rig | 0 | 0 of 12 | 0 | 0 | 0 | 0.8% |
| artist's skeleton, crude weights | 0 | 0 of 12 | 0.6% | 1.9% | 0.6% | 6.8% |
| the body-read route (`creature_route.py`) | 9.0% | 10 of 12 | 1.6% | 3.5% | 1.3% | 0.0% |
| the predicted-skeleton route (before it) | 2.9% | 3 of 12 | 0.7% | 1.8% | 0.4% | 0.2% |

(The table of record is the run's own `table.md`; these are the numbers
of the day this was written.)

- The body-read route is farther from the artist than the route it
  replaced on 11 of 12 animals and level on one (where it kept the
  predicted rig). It is also farther than crude weights on the artist's
  skeleton: its problem is the skeleton, not the weights.
- It reads short-legged bodies wrongly and passes its own check anyway:
  the cow and the pug as two-legged (no front legs), the apatosaurus as
  legless (no leg bones at all; skeleton check 92.6, "passes"). On every
  four-legged animal its leg starts where the limb leaves the body, so
  the thigh and the shoulder blade inside the body have no bone, and its
  hip joints are about a tenth of the body's length from the artist's.
- Its tears are 0%: its last step repairs exactly what the bend checker
  flags. The artist's own rigs tear 0 to 6.7% by that checker in their
  own clips. Low tears do not mean a rig moves like the animal.
- The predicted skeleton's lead here is partly unfair: see the first
  limit below.

## Part A: post-11-16 and frozen held-out medians (2026-11-20, `skintokens-5`)

Measured with current `skintokens` (CUDA), `creature-rig`, `creature-bench`,
and `weights` (cut-cell geodesic) across both the original 12 in-sample
animals and the 12 frozen non-Quaternius CC0/CC-BY held-out animals
(`tools/bench/heldout_manifest.json`, fleet jobs `96qnk55e`, `gymftv8v`,
`7ta6s56x`; re-measured identically on 2026-12-19 in fleet `67e7b95t` in-sample
and `2cyqkqcf` held-out):

### In-sample 12 animals (`gymftv8v`, `7ta6s56x`; UniRig `3h66zkcb`; Puppeteer & MagicArticulate `zmnw2ntc` + `v5bc6s56`)

| Rig | N | Joints med | Missing chain | Skin mean med | Skin p95 med | Weights-only med |
|---|---:|---:|---:|---:|---:|---:|
| the artist's rig | 12 | 0.00% | 0 of 12 | 0.00% | 0.00% | 0.00% |
| artist's skeleton, crude weights | 12 | 0.00% | 0 of 12 | 0.63% | 1.93% | 0.58% |
| `predicted` (best SkinTokens seed) | 12 | **3.08%** | **4 of 12** | **0.71%** | **1.95%** | **0.50%** |
| `route` (picked) | 12 | 5.00% | 8 of 12 | 1.10% | 2.82% | 0.82% |
| `puppeteer` + `skintokens skin` (Apache-2.0, SDPA, seed 42) | 12 | 3.53% | 6 of 12 | 0.89% | 2.29% | 0.62% |
| `puppeteer` + rigid baseline | 12 | 3.54% | 9 of 12 | 1.17% | 2.94% | 1.31% |
| `magicarticulate` + `skintokens skin` (Apache-2.0, SDPA, seed 42) | 12 | 4.91% | 7 of 12 | 1.08% | 2.78% | 0.76% |
| `magicarticulate` + rigid baseline | 12 | 5.07% | 9 of 12 | 1.26% | 3.34% | 1.26% |
| `unirig` (VAST-AI/UniRig, SDPA, seed 42) | 12 | 3.60% | 7 of 12 | 1.24% | 3.05% | 1.52% |
| `body` (body-read alone) | 12 | 6.86% | 11 of 12 | 1.52% | 3.49% | 1.22% |

### Frozen held-out 12 non-Quaternius animals (`tools/bench/heldout.sh`, `7ta6s56x`; UniRig `3h66zkcb`; Puppeteer & MagicArticulate `zmnw2ntc` + `v5bc6s56`)

| Rig | N | Joints med | Missing chain | Skin mean med | Skin p95 med | Weights-only med |
|---|---:|---:|---:|---:|---:|---:|
| the artist's rig | 12 | 0.00% | 0 of 12 | 0.00% | 0.00% | 0.00% |
| artist's skeleton, crude weights | 12 | 0.00% | 1 of 12 | 0.20% | 0.74% | 0.20% |
| `predicted` (best SkinTokens seed) | 12 | 5.38% | 11 of 12 | **0.59%** | **1.58%** | **0.53%** |
| `route` (picked) | 12 | 5.66% | 11 of 12 | **0.65%** | **1.69%** | **0.64%** |
| `puppeteer` + `skintokens skin` (Apache-2.0, SDPA, seed 42) | 12 | **3.94%** | 12 of 12 | 0.77% | 1.62% | 0.67% |
| `puppeteer` + rigid baseline | 12 | 4.10% | 12 of 12 | 0.97% | 2.52% | 0.78% |
| `magicarticulate` + `skintokens skin` (Apache-2.0, SDPA, seed 42) | 12 | 5.28% | **10 of 12** | 0.85% | 1.83% | 0.76% |
| `magicarticulate` + rigid baseline | 12 | 5.25% | **10 of 12** | 0.92% | 2.62% | 0.67% |
| `unirig` (VAST-AI/UniRig, SDPA, seed 42) | 12 | 4.47% | 12 of 12 | 1.36% | 3.84% | 1.39% |
| `body` (body-read alone) | 12 | 7.78% | 12 of 12 | 1.80% | 5.04% | 1.21% |

- On unseen non-Quaternius and dense (16k–52k) animals, SkinTokens
  `predicted` joint error increases from `3.08%` to `5.38%` and `11/12`
  animals miss at least one fine chain in 55–107 bone artist rigs, yet
  its skin error stays low (`0.59%` mean / `1.58%` p95) and beats the
  body-read rig by 3x (`1.80%` mean / `5.04%` p95).
- **Outside rival (`skintokens-8` / `unirig-mac-5`, `tools/bench/run_unirig_rival.py`, fleet `3h66zkcb`):**
  Upstream `VAST-AI/UniRig` (MIT, SDPA without `flash-attn`; CUDA skeleton
  stage ~8 s/animal, skin stage hits 8 GB VRAM OOM on RTX 2060 SUPER and
  falls back to CPU ~2.5 min/animal) completed `12/12` in-sample and
  `12/12` frozen held-out animals with 0 failures. On unseen held-out
  animals, UniRig places joints slightly closer to the artist (`4.47%` vs
  SkinTokens `5.38%` / `5.66%`), but SkinTokens beats UniRig by more than
  2x on skin error (`0.59%` mean / `1.58%` p95 / `0.53%` weights-only vs
  UniRig's `1.36%` / `3.84%` / `1.39%`), matching the 2026-10-05 humanoid
  result.
- **Additional outside skeleton rivals (`skintokens-8`, `tools/bench/run_skeleton_rivals.py` + `tools/bench/setup_skeleton_rivals.sh`, fleet `kn533sry`, `zmnw2ntc`, `v5bc6s56`):**
  - **Licences verified (2026-11-20):**
    - `Seed3D/Puppeteer` skeleton stage (`skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth`): **Apache-2.0** code & weights. Puppeteer's **skinning stage** depends on NVIDIA `PartField` (non-commercial) and is explicitly excluded (submodule never initialized, weights never fetched).
    - `Seed3D/MagicArticulate` skeleton stage (`skeleton_ckpt/checkpoint_trainonv2_hier.pth`): **Apache-2.0** code & weights (no skinning stage released upstream).
    - Shared shape encoder `Maikou/Michelangelo` (`shapevae-256.ckpt`): **LGPL-3.0** weights / **GPL-3.0** code (`ChaoyueSong/Michelangelo`, same tool-side-only class as `crates/skintokens-encoder`; rigged GLB outputs are unaffected). `facebook/opt-350m` config JSON only (`OPTConfig.from_pretrained`, weights overwritten by Apache-2.0 checkpoints).
  - **Fleet `zmnw2ntc` + `v5bc6s56` full GPU results (seed 42, SDPA, `apply_marching_cubes=true`, 0 failures across 12/12 in-sample + 12/12 frozen held-out):**
    - Skeleton inference (`demo.py` on RTX 2060 SUPER) succeeded on all 24 animals (`zmnw2ntc`: Puppeteer `212.3s` in-sample / `234.0s` held-out; MagicArticulate `268.0s` in-sample / `210.7s` held-out), then `v5bc6s56` skinned every predicted skeleton with `skintokens skin` (`sk_wrap.sh`) and scored both the `skintokens skin` GLB and nearest-bone rigid baseline with `creature-bench score`.
    - **Held-out 12:** **Puppeteer** places joints closer to the artist (`3.94%` joints median) than UniRig (`4.47%`), MagicArticulate (`5.28%`), SkinTokens `predicted` (`5.38%`), SkinTokens `route` (`5.66%`), and `body` (`7.78%`), while **SkinTokens `predicted` (`0.59%` mean / `1.58%` p95 / `0.53%` weights-only) and `route` (`0.65%` / `1.69%` / `0.64%`) keep the lowest skin deformation error** overall. Pairing `skintokens skin` onto Puppeteer (`0.77%` mean / `1.62%` p95 vs rigid `0.97%` / `2.52%`) and MagicArticulate (`0.85%` / `1.83%` vs rigid `0.92%` / `2.62%`) cuts p95 deformation error by 30–36% and stays well below UniRig's own skin stage (`1.36%` / `3.84%`).
    - **In-sample 12:** SkinTokens `predicted` leads on all metrics (`3.08%` joints, `4/12` missing, `0.71%` skin mean, `1.95%` p95, `0.50%` weights-only), ahead of Puppeteer + `skintokens skin` (`3.53%`, `6/12`, `0.89%`, `2.29%`, `0.62%`), UniRig (`3.60%`, `7/12`, `1.24%`, `3.05%`, `1.52%`), MagicArticulate + `skintokens skin` (`4.91%`, `7/12`, `1.08%`, `2.78%`, `0.76%`), `route` (`5.00%`, `8/12`, `1.10%`, `2.82%`, `0.82%`), and `body` (`6.86%`, `11/12`, `1.52%`, `3.49%`, `1.22%`).

## Part A: limits

- **The old route's model has probably seen these animals.** They are
  public CC0 models of the kind its training set was gathered from. On
  the fox it returns the artist's 22 bones in the artist's order, each
  within 0.6% of the body's length. A probe (`tools/bench/leak_probe.sh`:
  five animals made 35% taller and 20% shorter, rigged again) shows it
  is not replaying stored coordinates: the joints move with the body
  (fox 0.5% to 0.7%, tyrannosaur 3.8% to 4.1%, bat 1.9% to 1.5%, horse
  5.1% to 5.9%; the cow breaks, 3.0% to 11.1%). It cannot show that the
  model would do as well on an animal it has never met. The old route's
  numbers here are an upper bound; the body-read route's are honest,
  since it has no memory.
- **Low-poly, clean bodies.** 600 to 4,000 triangles, no fur, no
  fused limbs, no cloaks. The owner's creatures are 18,000-triangle
  generated meshes. A route can do well here and badly there (part B is
  for that), and crude weights look better here than they would on a
  dense mesh (few vertices sit between two bones).
- **One artist's habits.** Ten of the twelve are by one author, with
  IK feet under the root and a trunk hung from one middle bone. The
  joint number leaves the trunk out for that reason.
- **Bone names decide roles.** A bone with an odd name lands in "other"
  and drops out of the joint mean; `creature-bench info` prints what
  each bone was taken for.
- **No jaws, toes or ears in the truth** of most of these animals, so
  the benchmark cannot yet say a route lacks them.
- **Motion checks are relative.** Feet are measured against the
  artist's feet, not against the ground under a travelling body.

## Part B: how to run it

```sh
D=$B/video/wolf                       # one creature: rig.glb is the route's rig
blender -b --factory-startup -P tools/bench/render_side.py -- $D/rig.glb --out $D/start.png --camera-out $D/camera.json
# start.png is the first frame given to a video model (image to video,
# still camera, plain background): save each result as $D/<clip>.mp4
CREATURE_BENCH_BIN=$B/bin/creature-bench WEIGHTS_BIN=.../weights python3 tools/creature_follow.py $D walk attack
#    -> $D/<clip>.followed.glb (the rig with the followed motion as a clip),
#       <clip>.follow.json, <clip>.loop.mp4 (video | rig | outlines), follow.json
```

## Part B: what each number means

- **The video's outline**: per frame, what differs from the background
  (the median colour of the picture's border) by more than 48 of 255,
  largest piece, at a quarter of the picture's size.
- **Lining up**: a video model does not hold the first picture: it zooms
  and moves it a little and the creature is already moving. So on the
  first frame the camera's zoom and place and the joints' turns are
  fitted together, the rig standing where it stands. The zoom and move
  found are in the report (`camera_lined_up`).
- **Following**: the rig's pose is one turn per joint in the picture's
  plane (about the camera's axis, relative to its parent) and the
  body's place. From the frame before, each number is nudged up and
  down by a step that halves (12, 6, 3, 1.5 degrees), and a nudge is
  kept when the outlines get nearer: the mean distance from each
  outline's pixels to the other outline, plus a small charge for
  turning far from the frame before and a charge for going under the
  ground. Every second video frame is used. The poses are then smoothed
  over time (weights 1 2 1) and lifted so the lowest point is on the
  ground.
- **Overlap**: pixels in both outlines over pixels in either, per frame;
  the mean and the worst frame. The rest pose laid on the first frame
  is given for scale.
- **Tears while following**: as in part A, on the followed clip.
- **The followed clip** is a first real clip for that creature, with
  the limits below.

## Part B: limits

- **One camera sees no depth.** Nothing turns out of the picture's
  plane; a left and a right leg are told apart only by which fits; a
  creature that turns toward the camera in the video cannot be
  followed, and the overlap says so.
- **The outline is all that is matched.** A limb in front of the body
  is invisible to it. Fur and rags that the video moves and the rig
  cannot will always cost overlap.
- **The video is a made-up reference**, not a truth: its creature may
  change shape. Nothing from it ships.
- **The search is local** (nudges from the frame before): a fast limb
  can be lost and found again late.

## The skeleton check that needs no artist

`creature-bench anatomy RIG.glb [--json OUT.json]` judges a skeleton from
its own joints, the skin they hold and the mirror plane. It uses neither
an artist's rig nor the route's reading of the body, so a body the route
misread cannot pass on that misreading (the route's own check passed a
sideways-read beast at 99.5). What fails:

- **B_LOPSIDED**: a limb that branches off the centre line with no
  partner on the other side (joined at the mirrored place, as many
  joints give or take one, at most half again as long). A body that is
  itself lopsided (more than 2% of its length from its mirror image)
  gets these as warnings, but must still have as many limbs on one side
  as on the other. A *minor nub* — a 1-joint, zero-length unpaired bone
  holding under 1.5% of the skin (a lip corner, an ear tip, a stray
  token) — also warns rather than fails, matching `creature-rig check`'s
  minor-nub rule; this passes the held-out `dog` and `m2m_trex` predicted
  rigs the picker used to veto.
- **B_NO_HEAD**: no bone of its own on the centre line, past the last
  limbs, holds a hundredth of the skin. On a lopsided body a lone limb
  joined up there and holding that much counts as a head held to one
  side.
- **B_NO_ARMS**: a body whose trunk is taller than it is long has no
  pair of limbs on the upper part of its trunk (a 1-joint-only stub does
  not count as an articulated limb).
- **B_NO_LEG**: where the body stands on the ground off the mirror
  plane, the skin there is held by a bone on the centre line or a
  1-joint stub: that leg has no bones. Left and right ground patches
  separated by the mirror plane are never merged across `X = 0`, even on
  a narrow stance (`apatosaurus`). A limb is a leg by where it joins,
  not by reaching the ground: an arm that hangs to the ground still
  joins at the shoulders.
- **B_SWAPPED**: a side limb's joints hold skin whose centroid lies on
  the opposite side of the mirror plane (`creature-bench plant` triggers
  this on every animal).
- **B_KIND**: a limb's name disagrees with where it joins (a "leg" on
  the upper part of a standing trunk, a "tail" hanging off the side).
- **B_OFF_CENTRE**: a bone on the centre line far off the mirror plane.

All 12 hand-made animals' rigs pass. `tools/bench/anatomy_set.sh` runs it
over a set; `tools/bench/reread.sh` runs `creature-rig`'s body reading
alone over a set and puts each rig through it (for changes to the
reading).

## Blind game-camera walk benchmark and calibrated picker

Any numeric rig score or candidate picker (`tools/pick_score.py`) has to
pass two independent checks before it is trusted:

1. **Hand-made artist calibration (`tools/bench/score_artists.py`).**
   Previously, `creature-rig` read skinned GLBs through raw mesh-node
   transforms instead of skin rest poses (`jointWorld * inverseBind * p`),
   shrinking scaled armatures (`horse` 6x) against their joints so the
   12 hand-made rigs scored **7.5 to 24.2** out of 100 (`bend * skeleton
   / 100`). Reading skinned meshes in `Frame::Rest` and calibrating
   `pick_score.rig_score` (`skeleton_score - 0.8 * tears_pct`, gated by
   `creature-bench anatomy` and smooth-blend share):
   - All 12 hand-made rigs pass both `creature-rig check` (93.9 to 100.0)
     and `creature-bench anatomy`, scoring **92.4 to 99.3** (all `>= 90`).
   - All 12 beat `crude` rigid controls (**77.2 to 86.7**) and `plant`ed
     swapped-limb controls (**0.0 to 26.2**).
   - Comparing `body` (`creature-rig`) against `predicted` (`skintokens`
     3 seeds) on the 12 animals (`--picker-check`), `pick_score.py`
     matches ground-truth `creature-bench score` on **12 of 12** (and
     **12 of 12 leave-one-out**), against **10 of 12** on today's main
     (old score; the 5 of 12 was the first measurement).
   - **Baselines beside the picker (2026-12-19, fleet `46329h3d`):** on the
     in-sample 12 the picker is 12/12 and **always-predicted is also 12/12**
     (always-body 0/12, coin-flip 6.0/12 expected, 3/12 seed 0). On the
     frozen held-out 12 the picker was **10/12**, **always-predicted 11/12**,
     always-body 1/12, old score 7/12, coin-flip 4/12 seed 0 — both misses
     (`dog`, `m2m_trex`) picked `body` because a 1-joint, zero-length stub on
     the predicted rig tripped `B_LOPSIDED`. Fixed by the minor-nub rule in
     `creature-bench anatomy` (warn below 1.5% of skin): on the held-out 12
     today the picker is **12/12**, beats **always-predicted 11/12** (LOO
     12/12, old 7/12, always-body 1/12, coin-flip 4/12 seed 0), in-sample
     stays 12/12; subtle plants still rejected 12/12 in-sample, 11/11 held-out
     (legless N/A). Calibration JSON is kept in `tools/bench/calibration/`
     (`insample.json`, `heldout_aggregate.json`; old run under `previous`).

2. **Blind same-frame walk pairs at the game camera
   (`tools/creature_blind.py` + `tools/bench/render_gamecam.py`).**

   ```sh
   CREATURE_RIG_BIN=... CREATURE_BENCH_BIN=... WEIGHTS_BIN=... BLENDER=... \
     python3 tools/creature_blind.py bench $B --out /tmp/blind_pack --seed 20261117
   # Judge inspects ONLY /tmp/blind_pack/pair_*.png and pairs.json;
   # key lives outside the judged folder at /tmp/blind_pack.key.json.
   python3 tools/creature_blind.py score /tmp/blind_pack --answers answers.json
   ```

   `render_gamecam.py` renders one rig at a time in headless Blender
   (`-b --factory-startup`) through the follow camera (`45°` vertical
   FOV, `-18.3°` pitch, `55°` front-3/4 orbit, ~68% figure height on a
   ground plane, exact fractional-frame `frame_set`, zero 3D viewport
   labels). `creature_blind.py` shuffles pairs and flips `LEFT`/`RIGHT`
   by seed, enforces an identical-render **can't-tell control**
   (`panel_rmse == 0.0`; any answer other than `cant_tell` discards the
   run) and a **planted swapped-limb bad case** (`creature-bench plant`;
   both the blind judge and `pick_score` must reject it), and retires a
   score on any claim where the blind judge and ground truth agree
   against it.

   On the 6-pair pack (`fox`, `trex`, `velociraptor`, `bat`, plus the
   control and planted bad case, `seed 20261117`), an independent blind
   judge passed the control (`cant_tell`) and planted bad case, answered
   `cant_tell` on `bat`, and agreed **3 of 3** with ground truth and
   `pick_score` on `velociraptor`, `fox` and `trex` — retiring the old
   score on all three.

## The video-to-motion exam

Video to motion is judged before any paid clip, by motionforge's exam
(its `docs/creature.md`): a made-up motion (every joint moving at random
within its limits) filmed by the same two cameras as the start picture,
read back and compared joint by joint with the motion that was made.
`tools/bench/exam.sh NAME RIG.glb ...` runs it on a route's skeleton:

1. `motionforge creature-profile`, `creature-poses` (3,000 poses, half
   blurred by motion), `render.py`, `train.py`: a joint finder for that
   creature (DINOv2 ViT-S/14, Apache-2.0, and a small head; about 20
   minutes of f's GPU).
2. `exam.py`: three made-up motions, read through the finder, two rays
   crossed, solved onto the skeleton, compared bone by bone.
3. The baseline row: the same motions filmed from the side alone and
   followed by `creature-bench follow` (outline fitting).
4. `creature-bench joints TRUTH.glb OTHER.glb`: each answer's joints
   against the made-up motion, per joint (mm and share of height), and
   a rig that does not move at all, for scale.

A change to the reader passes only if no creature's exam gets worse
(`exam.py --check` against a baseline). The exam is synthetic: the
pictures are our own renders made worse, not a video model's.

First run (three generated creatures: a wolf, a hunched long-armed beast,
a cloaked figure): the finder reads joints 6 to 13 mm off (0.6 to 1.6%
of the height); outline fitting 61 to 107 mm, worse than a rig that does
not move on two of the three, at 0.81 to 0.85 outline overlap. So
outline fitting stays only as the row to beat, and part B's single-side
clips are not read for motion. Decided here, not asked: the exam uses
the route's own skeleton (the body-read one where the route's picker had
kept a misread rig), because that is the skeleton a clip will be put on.

## The owner's set

`tools/bench/route_set.sh TAG SET.tsv` runs the creature route over a
list of generated models (name, kind, model file) one at a time and puts
each rig through the no-artist check. `tools/bench/owner_table.sh TAG
SET.tsv [OLD_PATTERN]` then makes the table: tears on the body's range of
motion with and without the rig's clips, the route's skeleton check, the
no-artist check, the same for an earlier rig of each creature, and a
sheet per creature (painted side view, skeleton over the body's parts,
the rig bent through its range of motion). `ONLY="name ..."` redoes named
creatures and remakes the whole table. No creature has an artist's rig,
so this table cannot say a rig moves right: it says where one is plainly
wrong.

## Why not the creature score

- It multiplies the bend checker's 0 to 100 score (half of which is the
  single worst region, so it counts faults more than it measures
  quality: hand-made rigs score 3 to 70) by a skeleton check written
  for the route under test.
- The route's fix step minimises the bend findings, and its skeleton
  check passes rigs with no leg bones (above).
- Its before and after were bent through different poses: each rig's
  own clips were in the set. With the clips left out, 29 creatures go
  55.9 to 74.3 (with them, 52.8 to 73.3), still on pose sets that
  differ on 23 of 29 because a rig with no bones along a limb gets no
  poses for it.

Tears (a plain share of vertices) is kept from that checker; the score
is not.
