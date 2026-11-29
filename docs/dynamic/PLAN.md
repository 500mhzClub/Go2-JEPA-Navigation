# Dynamic environments and a continuous action contract (plan, draft for review)

Branch `feature/dynamic-continuous`. This follows the frozen static-maze baselines (round trips of 100: C1 72, C5 71,
C6 71, C7 70, C8 70; C3 50/60, C4 55/80) and `docs/ACTION_CONTRACT.md`.

## Questions

1. With moving obstacles, which parts of the navigation harness break, and which can a world model take over?
2. How much does the six-action contract cost once the scene moves? What do continuous commands, with a planner that
   searches them (CEM, MPPI, hierarchical), buy back?
3. Does H-JEPA's long horizon start to matter? A static maze could not show it, and dead reckoning wins there.

As before, the aim is functional baselines for each arm, not 1:1 rigour. We measure what breaks before replacing it.

## Starting point: what the static harness assumes

| Assumption | Where | What happens with moving obstacles |
|---|---|---|
| Six actions, 400-ms commit after a 300-ms prefix | `planning/actions.py`, `planning/dispatch.py` | No slowing, side-stepping or backing away. A 0.3 m/s obstacle moves 0.21 m during the 700 ms before a plan ends |
| The locomotion policy knows nine fixed commands | `configs/locomotion/contract_ppo.yaml` | Commands off those points are untested |
| Safety limits: forward ±0.3 m/s, lateral 0, yaw ±0.5 rad/s; guard stops a mission above 0.3 m/s | `locomotion/safety.py`, `sim/contacts.py` | These cap any wider command range |
| The map accumulates occupied cells and never clears them | `perception/mapping.py` | A moving obstacle leaves a trail of permanent walls, which blocks routes and frontiers |
| The dispatch check sees only fresh depth within 1 m | `planning/dispatch.py` | This still works: the reactive layer sees current obstacles |
| Any contact other than the feet on the floor stops the mission | `sim/contacts.py` | An obstacle walking into a stationary robot counts as the robot's failure |
| Selection, latches, terminal and deadlock rules are keyed on action names | `planning/selection.py`, `planning/planner.py` | Continuous commands need a category (turn in place, translate, arc, hold) for these rules |

## Decisions proposed (to confirm)

1. **Command range for the new locomotion policy.**
   - Forward -0.25 to 0.45 m/s, lateral ±0.20 m/s, yaw ±0.8 rad/s.
   - The safety block and guard rise to match (guard 0.5 m/s).
   - This contains every current primitive. It stays moderate because perception (10-Hz visual odometry, 2.5-Hz
     mapping) was tuned for 0.2 m/s; faster driving is checked rather than assumed.
2. **Obstacles are scripted, kinematic and polite in the first condition.**
   - Cylinders about 0.35 m across and 0.9 m tall, textured, so the depth layer (3-65 cm) sees them.
   - They walk the maze's passage graph from cell centre to cell centre at 0.15-0.35 m/s, with pauses.
   - An obstacle stops when the robot is within 0.8 m ahead on its path, and turns back after 3 s blocked.
   - Every episode stays solvable; the difficulty is timing, prediction and ghost trails. Obstacles that do not yield
     come later, as a harder condition.
3. **Contact attribution.**
   - Any contact still ends the mission, as now.
   - The evaluator also records whether the robot was commanded to move and which body was moving into the other. The
     failure analysis can then separate unavoidable hits from controller faults.
4. **One new corpus,** recorded after both the policy and the obstacles exist: moving obstacles plus commands across
   the whole range. The static corpus is not re-recorded on its own.
5. **C3 and C4 stay on the six primitives** as static references. Their V-JEPA forecasters cost about 30 minutes a
   mission with six candidates, and retraining them on a new corpus is out of scope. C1, C2 and C5-C8 move to
   continuous commands.

## Phases and gates

**Stopping an evaluation once its answer is clear (decided 6 November).** Mission rounds are checked every 20 missions,
and a cohort, or the rest of a round, stops as soon as one of these holds:
- **Bar decided.** A bar set beforehand can no longer change: a count bar ("at most k") is already exceeded, or a floor
  ("at least k") cannot be reached even if every remaining mission succeeds. Only a fail can be called early; a pass
  needs every mission. Once one bar of a step fails, the step's other cohorts are not run unless they answer a different
  question, said before they are skipped.
- **Question answered.** A diagnostic or comparison run states its deciding count before it starts (for example, a
  failure seen in one arm and never in the other); it stops when the count is met on matched missions, or when a one-sided
  exact test on the matched pairs gives p < 0.01.
- **Broken.** A failure mode the bars never anticipated (a new kind of contact, a crash path) in at least 5 of the first
  20 missions: stop, diagnose, and report before running more.
A stopped run is reported as stopped, with how many missions ran and which rule stopped it.

### P1. Locomotion policy on command ranges (about a day; independent of P2)

- **Training:** command sampling becomes a mixture, which keeps the old points well tracked while covering the range:
  - 50% uniform over the range;
  - 30% the primitive bank;
  - 20% hold.
  - More iterations if needed (501 now, about 8 min).
  - Resampling stays every 4 s, and switches mid-episode are also trained.
- **Safety limits and guard:** follow the new range (decision 1).
- **Benchmark:** `locomotion.benchmark` gains a lattice over the range (forward x lateral x yaw) and continuous random
  switching, alongside the nine primitives.

| Gate | Test |
|---|---|
| M1 | Tracking RMS across the lattice within 0.05 m/s and 0.1 rad/s, no resets |
| M2 | The nine primitives track no worse than the current policy (benchmark `--compare`), on normal floor and friction 0.3 |
| M3 | C1 on R4 and R6 reference (40 missions) on the new policy is level with its static record (sign test), with C1's command model refitted if needed |

M3 keeps the static baselines meaningful on the new policy.

### P2. Moving obstacles in the simulator (2-3 days; independent of P1)

- **Spike:** move kinematic Genesis entities every physics step on the CPU backend. Check determinism (a rerun matches
  bit for bit), contact reporting against the robot, and rendering in both cameras.
- **`sim/obstacles.py`:** paths seeded from the episode, polite behaviour (decision 2), and the trace recorded for
  replay and evaluation.
- **Evaluation:** contacts attributed per object; minimum clearance to obstacles kept separate from walls; waiting
  time; a taxonomy row for each new failure type.
- **R7 benchmark (`r7_moving_obstacles`):**
  - R4's episodes with one and then two obstacles (40 missions per arm per level), paired with R4.
  - Run as-is on the current harness and primitives with C1, C5 and C7 (C6 and C8 if cheap). This is the
    failure-analysis input.

| Gate | Test |
|---|---|
| D1 | Determinism: a mission rerun reproduces its trace exactly |
| D2 | Solvability: the oracle C0 completes at least 95% of R7 |
| D3 | The taxonomy covers every R7 failure: no "unclassified" |

### P2b. Freezing the non-learned baseline (approved 24 October)

**Why a rule.** Hand-built planners that treat moving agents as obstacles, or predict them independently, hesitate
and freeze as density rises: the "freezing robot problem" (Trautman and Krause, 2010). Learned crowd-navigation
policies beat classical baselines such as ORCA mainly in dense scenes (Chen et al., 2019). In static scenes,
classical stacks stay competitive with learned ones (Mishkin et al., 2019), which matches the static 60/60.

So harness rules will reach diminishing returns as the scene gets busier. The comparison needs the baseline frozen at
a point set in advance, not whenever ideas run out. (References from memory; check them before any write-up.)

**A defensible baseline has:**
1. The standard non-learned parts for moving obstacles, and no more:
   - an occupancy map that clears and forgets transient cells (R7c);
   - a deadlock escape (R7d probe);
   - a constant-velocity track of observed obstacles in the clearance check.
     - This is the usual non-learned motion-prediction baseline (Schöller et al., 2020).
     - No arm predicts obstacle motion now. Without it, the comparison with a world model trained on moving
       obstacles could be dismissed as "the baseline ignores motion".
2. **Static parity:** R4 and R6 reference level with their records (paired, no losses).
3. **Tuned on development mazes, evaluated on held-out ones.**
   - Rules are tuned only on dev_tune and validation (mazes 00-29) with obstacles.
   - The frozen baseline is then run once on prelim_test 30-49, episodes 0 and 1, with obstacle seeds not used before.
   - The rules so far (clearing, forgetting, the escape) were diagnosed on 30-49 episode 0. The held-out run is what
     makes the final numbers defensible.
4. **No defect-class failures left.** Every remaining failure is classified, and none is a crash, an audit artefact
   or an implementation bug.

**Stop iterating on rules at the first of these** (paired on the development mazes against the previous round):
- **Diminishing returns:** two rounds in a row each gain fewer than 3 net missions of 40, or have sign-test p > 0.1.
- **Trading failures:** a change's losses reach half its wins.
- **Budget:** three rounds after R7c (round 1 is the R7d probe's rules; constant-velocity tracking is round 2).

**Before handing anything over: a continuous-command baseline (agreed 24 October).** The frozen baseline chooses
among six primitives, so part of its freezing may be the action set (no slowing, side-stepping or backing away), not
perception or prediction. Analysing its failures as they stand could hand a module to the world model when the limit
was the action set. So, before the failure analysis:
1. P5 step 1 (command representation; no behaviour change).
2. A continuous baseline: C1 scoring a command lattice, as the dynamic window approach does (Fox, Burgard and Thrun,
   1997), with C1's command model refitted on recordings across the whole range. Tuned and frozen under the same rule,
   then the same held-out evaluation. The gap between the two baselines is what the action set alone is worth.
3. The density curve and oracle substitution below run on the continuous baseline (the stronger one, which the
   world model must beat); the six-primitive baseline stays as the reference.

**C0 is dropped from the continuous work (agreed 24 October).** Its what-if branches cost about 12 times more per plan
with a 75-command lattice, and far more under tape search. It runs once more on six primitives in the frozen
baseline's held-out evaluation, then not in the continuous baseline's rounds, the density curve or P5. The oracle
substitution's "own motion forecast" row uses the six-primitive C0-C1 gap. C0 comes back for one final evaluation before
a paper draft, as an upper bound.

**Then hand parts over by evidence, not by intuition:**
- **Density curve:** the frozen baseline at 0, 1, 2 and 4 obstacles, at two speeds. The slope is the harness's
  structural limit, and the point where it freezes.
- **Oracle substitution, one module at a time:**
  - the map: true walls and obstacle positions;
  - the pose: the true pose instead of visual odometry;
  - obstacle prediction: true future obstacle positions in the clearance check;
  - the robot's own motion forecast: C0, already.
  - Each oracle's gain bounds what learning that module can give. The largest gain is the first part to hand to the
    world model.
- **The C0-C1 gap** is the share of failures that better motion forecasting alone can fix.

### P3. Corpus v2 (about 10 h of collection)

- Recorded on the new policy, with obstacles.
- **Explore units:** continuous perturbations (random commands across the range) replace the six-action
  substitutions.
- **Free units:** the scripted driver samples the whole range, including lateral moves and reversing.
- **Mission units:** C1, as before.
- Lateral is kept in the stored command blocks.

| Gate | Test |
|---|---|
| L0 | As for the static corpus, plus coverage of the command range |
| L0 dynamic | Share of frames with an obstacle in view, and with an obstacle moving relative to the robot |

### P4. World models (about 14 h each)

- **LeWM** with span8w's settings and an action block of 15 values (forward, lateral and yaw over five ticks), then
  **H-JEPA** with the merged configuration. Same gates as before (L1-L4, H1-H4).
- **The displacement test split by condition:** contact, low friction, near walls, obstacle in view. Here a world
  model can beat dead reckoning.
- **New: forecasts of switching command tapes.** The planners in P5 search tapes whose command changes every 100 ms,
  while the static corpus held mostly one primitive per tape. Gate: the displacement test on tapes with several
  switches (forward, then an arc, then the other arc), not only constant commands, and with lateral commands.
- **New: obstacle forecasting.**
  - Probe obstacle position relative to the robot from level-1 rollouts and from upper-level predictions, against
    obstacle persistence.
  - This is the first place H-JEPA's 1.6-12.8 s horizon can matter: whether a corridor will be free in 3 s.
- **Mover gate (set 27 October, before the final models were scored).** Probe: `go2nav.eval.mover_probe`;
  supervised ceiling: `go2nav.eval.mover_ceiling`, a CNN trained on the frames themselves (the ceiling below is
  the better of its plain and regularised runs, per measure).
  - What the ceiling showed: the frames localise a mover to 0.156 m (median; the world models' latents read about
    0.24 m), but even supervised, nothing forecasts the walkers' turns and pauses beyond persistence; they are random
    by construction. Event skill is therefore reported, not gated.
  - **Response (the gate):** on the validation mazes, through the rollouts under the hold and advance tapes, the
    ridge head's response gain above 0.12 at 1.6 s and 3.2 s, with its 95% interval above 0.12 and response R2 above
    0 (the predicted responses carry more signal than noise). This is the give-way decision the failure analysis
    found to be the limit, and only a command-conditioned model can supply it.
  - **Localisation:** the h = 0 readout within 1.25 x the ceiling's median error.
  - **Velocity:** velocity skill (1 - error / persistence's error on windows where the mover walks straight, so
    constant velocity is exact) at 0.8 s at least half the ceiling's.
  - Reported for LeWM's encoder and rollouts, and for H-JEPA's level 1 and its 1.6 s level.
  - **If no model passes the response gate:** propose a representation change (patch-level prediction, or the mover
    positions as an auxiliary training target, never an input) and its compute, and meanwhile build P5's hybrid
    (tracked movers for mover state, the world model for the robot's own motion, give-way kept as a rule).

### P4b. Patch-grid LeWM (proposed 27 October, after the mover gate failed)

**Why.** LeWM v2 failed the mover gate on all three measures. Its encoder's patch tokens localise movers within 16%
of the supervised ceiling, but the [CLS] latent the predictor works on is 65% worse (STATUS, P4). The information is
in the encoder and lost at the bottleneck. So the state keeps a coarse grid of patch tokens, and the predictor
forecasts the grid as well as [CLS]: predicting where each region's content goes next is also a direct training
signal for motion, which the velocity measure needs.

**Model** (`grid` in the config; everything not listed is go2_v2's):
- **State per frame:** [CLS]'s z (192) as now, plus G = 12 grid tokens. The 12 x 16 patch tokens are average-pooled
  over 4 x 4 blocks to 3 x 4, and each goes through a shared BatchNorm projector to 192 (the [CLS] projector's shape,
  its own weights).
- **Predictor:** the same transformer (6 blocks, width 192) over the history's 4 x 13 tokens, with a spatial position
  embedding (13) added to the temporal one. Attention is block-causal: a token sees every token of its own frame
  and of earlier frames. Every token of a frame is conditioned on that frame's action (AdaLN, as now). Each position
  predicts the matching token of the next frame; rollouts are autoregressive as now.
- **Loss:** the teacher-forced and 8-step rollout MSE on [CLS] plus the same on the grid (mean over tokens), weight
  1 each. SIGReg on [CLS] and on each grid position (the batch as samples), averaged. Inverse dynamics on [CLS] only,
  as go2_v2 (spans 1 and 8, weight 100), so the robot's own motion stays where C5-C8 read it.
- **Not chosen first:** the movers' positions as an auxiliary target. It uses privileged labels, and it would teach
  [CLS] where movers are without giving the predictor a reason to move them. It stays the fallback if the grid
  model localises but its response test fails.

**Compute.**
- Per sample, go2_v2's encoder does about 30 times the predictor's work (12 frames x 193 tokens through 5.5M
  parameters, against about 36 predicted [CLS] tokens through 10.8M).
- Thirteen tokens per frame raise the predictor to about 40% of the encoder. That gives about 1.4 x go2_v2's
  0.49 s/step: about 0.7 s/step, **about 12 h** for 60k steps.
- A 6 x 8 grid would be about 2.5 x (about 20 h).
- A 30-minute smoke run first measures throughput and memory under the 85% cap; encoder block checkpointing is
  available if memory runs short.
- The R9700 cannot hold it beside H-JEPA v2 (25 GB), so it starts when H-JEPA v2 finishes.

**Probe and gates.**
- `mover_probe` reads grid models from [CLS] and the 12 grid tokens: the ridge and MLP heads on the flattened
  tokens, and the patch head on the 3 x 4 grid, at h = 0 and through the rollouts.
- The mover gate is unchanged. L1-L4 are scored on [CLS] and must not fall below go2_v2's, so the robot's own motion
  does not regress.
- If 3 x 4 misses localisation, 6 x 8 is next (the patch tokens passed at 12 x 16).

**Planning cost.** A rollout pushes 13 tokens per frame through the predictor instead of one, about 10 times
go2_v2's cost per candidate (the encoder runs once per decision). This is measured before P5 sets candidate counts.

**H-JEPA** stays on [CLS] until the grid model passes; then its upper levels can read the pooled grid.

### P4c. Frozen-target grid LeWM (approved 29 October, after the grid model failed the mover gate)

**Why.** The grid LeWM fails the gate as go2_v2 does (STATUS, P4b). Its encoder still holds the mover (its patch
tokens pooled to 3 x 4 localise at 0.156 m), but its grid projector writes one frame-wide signal into every cell
(spread across cells 0.37 before it, 0.12 after), and the cells lose the mover (0.228 m). This is the failure
Sobal et al. (2022, arXiv 2211.10831) predicted for JEPAs with variance-style regularisers: features that differ
between episodes and are predictable over time (layout, texture, the robot's own motion) fill SIGReg's quota at no
prediction cost, so a small, partly random walker only costs error and is dropped. SIGReg is per cell, so nothing
stops the cells sharing that code. Any loss on a learned target can be met by removing the information; the remedies
that worked in the literature use a target the model cannot change (pixels or depth in object masks, frozen
features as in DINO-WM, arXiv 2411.04983), a discriminative constraint, or object slots.

**Model** (`configs/lewm/go2_v2_frozen_grid.yaml`; everything not listed is go2_v2_grid's):
- **Encoder:** go2_v2's ViT and [CLS] projector, loaded from its checkpoint and frozen (eval mode, no gradients):
  the state's [CLS] is go2_v2's z exactly.
- **Grid:** go2_v2's patch tokens average-pooled to 3 x 4, with no grid projector (`grid_projector: false`). Frozen,
  they localise the mover at 0.132 m with the patch head (STATUS, P4b), so the target holds it by construction.
- **Loss:** the teacher-forced and 8-step rollout MSE on [CLS] and on the grid, weight 1 each. No SIGReg and no
  inverse dynamics: nothing upstream of the predictor trains, so neither can act. Only the predictor, the action
  encoder and the two output projectors learn.
- Same seed, data stream and schedule as go2_v2_grid.

**Compute.** No encoder backward pass and no encoder checkpointing: a 30-minute smoke run measures throughput and
memory first; expected about 0.4-0.5 s/step, **6-8 h** for 60k steps.

**Probe and gates** (set before the model is scored):
- The mover gate and its pass marks are unchanged. The ridge and MLP heads on the flattened state stay as they are.
- **Grid readout (new, alongside):** the patch head (`mover_ceiling`'s convolutional head and training) on the 3 x 4
  grid tokens of frames t-3..t plus the state at t+h, true or rolled out under the executed, hold and advance tapes,
  predicting the mover's position at t (h = 0) and its displacement to t+h. It is scored as the probe's heads,
  including the response test. A grid model passes a measure if either readout passes it; both are reported.
- The same readout is scored on go2_v2_grid (final) for comparison.
- L1-L4 on [CLS] cannot regress: [CLS] is go2_v2's encoder; the rollouts are scored as usual.

**What this does not fix.** Velocity: no frozen per-frame representation reaches the mark (go2_v2's raw 12 x 16
patch tokens 0.079 against 0.126). If the rollouts still miss velocity and the response test, the next steps are,
in order:
1. The movers' positions as a training-only auxiliary target per grid cell, from corpus v2's `dynamic.npz` (the
   probe then partly measures that supervision; the transfer split and the response test carry the evidence).
2. Motion in the encoder's input (two-frame tubelets or a frame-difference channel).

Depth supervision (arXiv 2607.16314, on LeWM) would need depth images re-rendered for corpus v2, which stored RGB only.

### P4d. Grid LeWM with training-only mover supervision (approved 29 October)

**Why.** The frozen target (P4c) keeps the mover in the state but caps it at go2_v2's encoder: from four frames its
pooled tokens reach velocity skill 0.100 against 0.126, and the encoder cannot improve. Training jointly lets the
encoder sharpen its mover features; a fixed label target closes the trap P4c describes, since no latent can meet it
by dropping the walker. Precedent: object or position supervision on JEPA world models' latents (arXiv 2609.30214,
which reports SIGReg alone losing pose information that the supervision keeps, against LeWM; 2609.04264; and the
theory of 2509.12249: when the dynamics and auxiliary losses reach zero, frames that differ in the auxiliary target
cannot share a latent); privileged training-only information in world models (Scaffolder, arXiv 2405.14853; informed
POMDPs, 2306.11488; MILE's BEV supervision, 2210.07729).

**Labels** (`go2nav.data.mover_labels`, from corpus v2's records; never a model input): per frame and per image column
of the 3 x 4 grid, whether a walker is in view there (the mover probe's view test: within 5 m, inside the field of
view, centre not hidden by the walls) and the nearest such walker's position in the body frame. A column is the
walker centre's bearing projected through the primary camera (78.3 degrees across, four equal image columns). Frames
with fewer than 200 obstacle depth pixels have none.

**Model** (`configs/lewm/go2_v2_grid_movers.yaml`): go2_v2_grid (trainable encoder, grid projector, SIGReg, inverse
dynamics) plus a mover head, an MLP shared by the four columns that reads a column's three grid tokens of the
encoder's state (and the column's index): a presence logit and the position (scaled by 3 m). Loss `mover`: binary
cross-entropy on presence plus the squared position error where a walker is present, weight 1, on every frame of the
window. **Only the encoder's state is supervised:** the predictor and its rollouts see no labels.

**Evidence** (set before training):
- Localisation at h = 0 is now partly supervised: reported, not evidence.
- Evidence: the forecasts through the rollouts (velocity skill at 0.8 s, displacements to 3.2 s), the response test,
  and the transfer split, read by both the probe's heads and the grid readout, against the same pass marks.
- The final verdict is P5's missions against lv2.
- L1-L4 on [CLS] must not fall below go2_v2's.

**Compute:** labels on the CPU (all 4,000 units, in a process pool); training as go2_v2_grid, about 15 h.

### P4e. The give-way gate (declared 29 October, before P4c's and P4d's models are scored)

**Why.** The mover gate checks that a representation holds the movers; it is not a navigation requirement. Its marks
are relative to the supervised ceiling (velocity skill 0.126 is a median gain of under 2 cm over persistence at
0.8 s), it pools medians over every distance to 5 m, and its baselines are not what lv2 already has. The module
oracles (STATUS, failure analysis) found that true futures of every mover change nothing for lv2 (49 against 49,
4 / 4), since lv2 already predicts tracks at constant velocity; the limit is the give-way decision (hold, back off,
or take another way) with a mover near and ahead. A world model can add only what constant velocity cannot: how a
mover responds to the robot's choice.

**Test** (`mover_probe.give_way`, both readouts' rollout heads, the probe's evaluation windows):
- **Windows:** the mover at t within 1.5 m, ahead (x > 0) and within 0.75 m of the path (|y|), with a
  counterfactual.
- **Tapes:** hold, advance (0.3 m/s) and a new retreat tape (-0.10 m/s, the lattice's reverse), through the same
  rate limits; the truth from `branch` (the walkers against a kinematic robot), as the response test.
- **Contrasts:** retreat minus hold, and advance minus hold, of the mover's position at 1.6 s and 3.2 s; the model's
  from its rollouts under each tape, read by the rollout heads.
- **Scores:** the AUC of the predicted contrast's size for whether the true one exceeds 5 cm (the mover responds to
  the choice), with a 95% interval over units; and the contrast's R2. lv2's constant velocity has no contrast: AUC
  0.5, R2 0.

**Pass** (beats lv2's assumption where the decision is made): for the retreat contrast at 1.6 s and at 3.2 s, the
AUC's 95% interval above 0.5 and R2 above 0, on the validation and the transfer windows, by either readout. The
advance contrast is reported. Missions stay the final verdict; this gate chooses which models earn them.

The validation labels are regenerated with the retreat tape (the windows and every other label unchanged); models
already probed are re-scored on their evaluation latents with the new tape.

**Ceiling** (added 29 October, before P4c's MLP and patch rollout readouts were read; its ridge readout had been).
Walkers look alike, and whether one responds depends on state the camera shows only through its motion (stopped for
the robot or pausing at a cell, its heading while stopped, its politeness), so the gate's attainable score depends on
the history a predictor sees. `eval.give_way_ceiling` fits supervised heads on the give-way windows from privileged
inputs: the mover's and the robot's true tracks over 0.3 s (a world model's 4 frames), over 3 s, and the 3-s tracks
plus the walker's internal state (an oracle). The pass mark above is unchanged. A model scores also as a share of
the 0.3-s ceiling. If the 0.3-s ceiling itself fails the pass mark, a 4-frame model's failure is uninformative about
its predictor, and the next model change is the history (a longer context or a recurrent state), not the objective;
if the 3-s ceiling passes and the 0.3-s one does not, that is the measured case for it.

**Ceiling result and the bar** (29 October). The 0.3-s ceiling passes (retreat AUC 0.87 [0.81, 0.92] validation,
0.85 transfer at 1.6 s; R2 0.61 / 0.32), and 3 s adds little: history is not the limit. A mover stopped for the robot
responds to a retreat in 85-97% of windows, a moving one in 15-42%, so a one-line rule (the mover near and ahead is
still) scores AUC 0.80 / 0.77. Raising the bar to the rule was considered and not adopted (approved 29 October): a
lower bound above 0.80 is about the privileged ceiling's own, and the rule has no magnitude or timing. The bar stays
at 0.5; each model's gate report carries the rule's AUC beside it, and the rule is tested where it matters, in
missions (P4f): if lv2 with a give-way rule beats lv2, it becomes the baseline a world model must beat there.

### P4f. The give-way rule in missions, and a give-way top-up of the corpus (approved 29 October)

**Why.** P4c (the frozen-target grid LeWM) keeps the mover (localisation 0.096 m) but fails the give-way gate with
an inverted ranking (retreat AUC 0.25-0.40 on validation): its rollouts carry movers' current motion on and leave
still ones still. In corpus v2, when a mover waits for the robot near and ahead (24.6k training windows), the robot
holds or turns in place in 93% of the next 1.6 s, backs off in 4.3% and advances in 2.3%: the predictor has rarely
seen a waiting mover answer a retreat. Two follow-ups, one per side of the comparison:

1. **lv2 with a give-way rule** (`configs/experiments/give_way_probe.yaml`, `planner.give_way`). A confirmed track
   standing still within 1.5 m ahead (within 0.75 m of the heading) while the selection does not advance makes the
   robot back off at 0.10 m/s, with the scripted backup's checks (observed floor, 0.40 m of stored clearance), until
   it is 1.3 m away, moves or is lost (at most 8 steps; then 10 plans without the rule; 3 back-offs per track).
   Validation mazes 10-29, episodes 0 and 1: static and one and two movers, paired with lv2; and with mover trails on,
   one and two movers, paired with the trail probe's lattice cohorts (their residual is the mover in view on the only
   path). 200 missions. One probe round, like the trail probe: it asks whether the decision the module oracles named
   yields to a hand rule. If it wins, lv2 with the rule is frozen as the mission baseline (held-out run as P2b) before
   any world model is compared in missions.
2. **A give-way top-up of corpus v2** (`lewm_corpus_v2`, kind `giveway`): one free unit per training maze (1,200,
   600 frames each), with two to four movers (half the units non-polite), driven by `GiveWayDriver`: encounters
   weighted to 65%, each two to four decisions while the mover stays in sight (approach to 0.6-1.1 m, wait 0.3-1.2 s,
   then retreat at -0.10 m/s 50%, advance 20%, hold 20%, turn away 10%), under the free driver's stand-off rule. A
   six-unit pilot at a first setting (wait to 2 s, retreat 40%, a fifth non-polite) put 14% of one unit's waiting
   windows before a retreat; at this one, 25.7% (advance 12.4%) over 638 waiting windows (pilot units discarded). Then P4c retrained on corpus v2
   plus the top-up (`go2_v2_frozen_giveway`: the same seed, frozen encoder, model and schedule; only
   `data.train_kinds` differs), probed and read out as P4c, and scored on the mover and give-way gates.
   - **Gate on the data first:** among the top-up's give-way windows with a mover waiting, the share followed by a
     retreat within 1.6 s at least 25% (against 4.3%).
   - **Compute:** collection about 5 h on the CPU (rendering on the R9700, after P4d's training), training about 6 h
     on the GPU, probe and readout about 4 h on the CPU.

**What the outcomes mean.** If the retrained model passes the give-way gate, the predictor learns the reaction once
the data contain it: the path is data that exercises the decision, not a new objective. If it still fails with an
inverted ranking, the predictor's prior (carry motion on) wins even with the data, and the next step is supervising
the predicted states (P4d's labels on rollouts). If the rule wins in missions and the model passes too, the model must
beat lv2 with the rule there.

**The first rule did not back off (30 October).** It scored 38/40, 31/40 and 15/40 against lv2's 38, 31 and 18, which
says little about backing off: of its 255 triggers, 109 took no reverse step, six moved the robot 10 cm or more, none 30
cm, and the median was 3 mm. 97 ended on the scripted backup's rule against passing more than 1 cm closer to a wall than
the robot stands (94 of them had the 0.40 m of clearance), and 130 when the track moved or was lost. Against the true
positions, the mover was standing still at 40% of the triggers, and 216 of the 255 had walked 0.3 m within 6 s, polite
walkers turning back on their own; the robot had then moved 0.3 m in 14% of those.

So the rule now commits (`configs/experiments/give_way_commit.yaml`): once triggered the robot backs off 0.40 m whatever
the track does, at most 25 steps, and a step needs only observed floor and the footprint's 0.45 m of clearance. (At the
scripted backup's 0.40 m, inside the planner's footprint, a rear calf hit a wall in 2 of the first 7 missions, ending
both, 4 and 17 frames after a back-off stopped at that floor; those runs are `gwct_*`.) Mover trails on, one and
two movers, paired with the trail probe's lattice cohorts (`tp_lat_obst*`): their residual is the mover in view on the
only path, and without trails a mover that leaves still seals the passage with its ghost trail. 80 missions, replacing
the runs of the first rule with mover trails, stopped at 9 of 80 because the rule they tested changes the robot's motion
by millimetres. The first rule's cohorts (`gw_*`) are at dc5e21a.

**Outcome (31 October).** The committed rule does not beat mover trails, and the frozen-target model on the top-up fails
the give-way gate with its rankings still inverted (STATUS). The step named above for that outcome, P4d's labels on
rollouts, is deferred: a rule at AUC 0.80 gained nothing in missions, so a model that matches it has no clear route to a
gain. Next, the mover-trails baseline's failures are sorted by what sealed the passage, and the fix is chosen from that.
Mover prediction returns if failures remain that need a mover's reaction.

### P4g. The close-up rule (31 October)

**Why.** The sorted failures (STATUS) show the map right and the response wrong: a walker anywhere on the only route
leaves no goal or frontier, and the robot scans where it stopped, with more than 2 m clear for about half of that time.

**Rule** (`close_up`, `routing.close_up`, off by default so lv2 is unchanged). When the route is cut, search again with a
0.10-m footprint, which passes beside the walker, and follow that route to its furthest cell the 0.45-m footprint reaches
and at least 1 m from every track. A walk under 0.25 m keeps the cut, so the robot scans there as before. It uses only the
robot's own map and tracks; the forecasts and contact checks still apply to every step.

**Test** (`configs/experiments/close_up_probe.yaml`, cohorts `cu_obst*`): 80 validation missions with mover trails, paired
with `tp_lat_obst*` (54 of 80), about 3 h on the GPU. Set before it runs: the rule is adopted if it has no collisions and
wins at least twice as many missions as it loses, with the sign test reported. Also read: sealed seconds per mission, and
whether the robot closes up on walkers that then clear, or stands off and waits as long as before.

**Outcome and last round (approved 31 October).** The rule scored 60 of 80 (STATUS), and losses reached half the wins, so
this round goes past P2b's stop, by decision, and is the last one. The stand-off counted every track, so a brief track on
a wall took the target away until it was lost again; only confirmed tracks hold the robot off now.

1. **Fix check** (`configs/experiments/close_up_fix.yaml`, cohorts `cuf_obst*`): the same 80 missions, paired with
   `cu_obst*`. Set before it runs: the fix is kept if it has no collisions, wins at least twice as many missions as it
   loses, and fewer than 15 of the 80 missions spend 60 s or more turning between the cut and scanning within 0.4 m of one
   spot. Otherwise the rule goes back to its first version. Also read: the closest approach to a true walker.
2. **Four walkers** (`configs/experiments/close_up_four_walkers.yaml`): 40 missions paired with `dn_obst4_c1` (5 of 40),
   for information only.
3. **Held-out evaluation** (`configs/experiments/close_up_fix_heldout.yaml`, cohorts `cufh_*`): once, on the rule with the
   fix, paired with lv2's 112 of 140 (cohorts `lb_*`).

**The fix is kept by decision (31 October).** It missed step 1's bar (STATUS), and that rule said the first version
stays. The user overrode it after seeing the result: the mission-by-mission comparison shows the gains coming from the
loop going away, and 13 changed missions are too few to settle a 2-to-1 bar. The held-out mazes have seen neither version,
so the choice does not bias that result, provided one version runs once. Step 2 ran on the first version.

**Outcome (1 November).** Step 3 scored 125 of 140 against lv2's 112 (17 gained, 4 lost, p 0.007) with no collisions (STATUS).
The rule stays on: it is the working planner and the end of hand-rule rounds on this branch.

### P5. Planning over continuous commands

1. **Command representation.** A command tape with a derived category replaces the action names, so the harness rules
   still apply. The six primitives become six points of the space. Gate: with only those six candidates, every static
   arm reproduces its R4 missions exactly.
2. **Richer candidate sets.**
   - A fixed lattice (for example forward 5 x lateral 3 x yaw 5) scored by each arm's forecaster through the existing
     selection score and clearance checks.
   - C1's ridge model already takes commands. C5-C8 batch the candidates on the GPU.
   - C2 needs a continuous reactive rule (for example sampled commands checked against fresh depth).
3. **CEM and MPPI** for the JEPA arms: optimise the command tape through the world model, rolled out and decoded,
   against the same objective (waypoint progress plus clearance).
   - This includes timing: an 800-ms tape replanned every 400 ms, and shorter commits once dispatch allows it.
   - Compare against the lattice at equal compute, and against **C1 with the same tape search** (CEM through C1's
     command model, which also forecasts any tape). Otherwise a win measures the search, not the world model.
4. **Hierarchical planning with H-JEPA.**
   - Offline first: CEM over L3/L2 macro-actions from a start frame to a goal frame 12.8-25 s later, checked against
     the macro-actions taken.
   - Then online: subgoals for level 1. Goal-aware training comes in if the cost geometry is still line-of-sight
     (docs/hjepa/STATUS.md).

Each step runs on R4 (static), R6 reference and R7, so a gain in dynamic scenes cannot hide a loss in static ones.

### P6. Handing the walkers to the world model (approved 1 November)

**Why.** The aim is to absorb the hand-built planner into the world model, one part at a time, judging each handover by
parity with the part it replaces. The robot's own motion is already handed over (C5: 91 of 120 against lv2's 87). The walkers
are next: the hand tracker finds them from the depth map and assumes constant velocity. Predicting how a walker reacts stays
parked: three models failed that gate and a rule that scored well on it gained nothing in missions. True walker futures also
changed nothing for lv2 (the module oracles), so this round expects parity, not a gain.

**The order of handover** (each by parity, in missions):
1. The robot's motion forecast. Done.
2. Finding and forecasting walkers. This round.
3. The short-range clearance checks: measured this round, the hand checks keeping authority.
4. The occupancy map.
5. Responses to walkers.
6. Routing and exploration, including the close-up rule.

Steps 4 to 6 need memory the model does not have: it sees 0.3 s. The planner's hard limits, such as the depth stop and a limit
on blind reversing, stay outside the model until a handover shows them unnecessary.

**Finder and tracker** (`go2nav.controllers.walkers`). The model's mover head reads each image column of the four latest
frames. The hand tracker's association and velocity fit stay on top of the detections, so this is a partial handover.

**Shadow run** (`configs/experiments/walker_shadow.yaml`, cohorts `ws_*`): 120 validation missions, C5 with the close-up rule and
mover trails, the hand tracker driving and go2_v2_grid_movers logging its walkers beside it. Scored by `eval.walker_compare`
plan by plan against the true walkers, on walkers within 2 m in the primary camera's view.
- **Bar, set before scoring:** the model finds at least 90% of the share the hand tracker finds, with no more false alarms
  per 100 plans, and a median position error at most 1.25 times the hand tracker's.
- **The hand tracker on the 80 `cuf_*` missions, for scale:** found 68% (95% interval 65-72%), 0.59 false alarms per 100 plans,
  position error 0.148 m, velocity error 0.067 m/s. The bar itself is read from the shadow run's own hand tracks.
- The shadow's walker cohorts are the live test's reference: they change the forecaster from C1 to C5 and nothing else.

**Combined model** (`configs/lewm/go2_v2_walkers.yaml`, `outputs/lewm/go2_v2_walkers`): go2_v2_grid_movers warm-started, 30k steps,
about 7.5 h, corpus v2 plus the give-way units. Its mover labels also apply to the rolled-out states, so the predictor is
taught to carry the walkers (P4f's deferred step), and a free-space head reads 16 rays to 1.5 m (`data.free_labels`) from
encoded and rolled-out states. Labels are never an input. Read offline on validation and transfer: the walker
forecast through rollouts against constant velocity on true positions, the free rays' error, and L1-L4's rollout error against
go2_v2's. C5's decoder needs a refit on this model; until then go2_v2 keeps forecasting the robot.

**Which model drives** (set before the new model is read): go2_v2_walkers, if on the same validation units through the same
tracker it finds at least as many walkers as go2_v2_grid_movers with no more false alarms; otherwise go2_v2_grid_movers.

**Live test** (`configs/experiments/walker_live.yaml`, cohorts `wl_*`): the 80 walker missions with the model's tracks driving
the planner and the mover trails, the hand depth stop left in place.
- **Bar, set before scoring:** at most 3 fewer round trips than the shadow's reference, no collisions. Eighty missions check
  parity loosely, and the sign test is reported beside it.

**Rerun, positions only** (`configs/experiments/walker_held.yaml`, cohorts `wh_*`): the same missions and the same bar, after the
live test failed on false speeds. It passed, so the model gives the planner its walker positions and the planner gets no speeds.

**One model for both jobs** (`configs/experiments/walker_one.yaml`, cohorts `wo_*`): the same 80 missions with go2_v2_walkers also
forecasting the robot, through `go2_v2_walkers_heads`.
- **Bar, set before scoring:** at most 3 fewer round trips than the rerun's 68, no collisions.
- This is a measurement. A switch to one model would be its own piece of work, merged on its own.

**Four walkers** (`configs/experiments/walker_four.yaml`, cohorts `wf_*`): 40 missions paired, the hand tracker against the model's
positions. For information only: no bar and nothing tuned on it.

**If a step fails.** The shadow failing does not stop training, which targets that weakness: the new model repeats the shadow
run instead of driving. Training failing leaves the live test to the existing model, if it passed. The live test failing
leaves the hand tracker in charge, with the reason recorded. No held-out mazes are used in this round.

**One piece at a time.** Each handover is one branch, merged to main before the next starts, so each change has its own
before-and-after in missions. Memory for the model is deferred until this handover is merged.

### P7. One model in the working setup (approved 1 November)

**Why.** The one-model test (`wo_*`) showed go2_v2_walkers can forecast the robot and find the walkers at parity, but missions still
named two models and ran two copies. This piece adopts it and clears two crashes that have ended missions in every round since P2.

**What changes.**
- **One model, one pass.** The forecaster's model also finds the walkers, and both read one encoding of the frames
  (`models.lewm.PacketEncoder`). The hand tracker no longer runs when the model's tracks drive: they replaced its output.
- **The working setup is one file,** `configs/working.yaml`. A cohort takes it with `base:`. Code defaults stay off, so old records reproduce.
- **Crash: a view recovery across a mission phase change.** The port raised where the original drops the recovery
  (`veto_view_round_trip_development.py`). It now drops it.
- **Crash: no floor plane at frame 0** (maze 26 episode 0, one walker). Not a marginal floor as recorded earlier: about 5,770 points
  (53% of the pool) were found, and `dominant_height_cluster` dropped them whole because pruning had not converged in 8 rounds. The
  first frame now retries with `floor.START_REFINEMENTS`, only where the mission would otherwise have ended, so no other
  mission changes. A later frame keeps the 8 rounds: the pose is carried over such a frame.

**Checks, set before anything runs** (`configs/experiments/single_model_check.yaml`, cohorts `smc_*`):
1. **Reproduction.** Six `wo_*` missions, from 104 s to a 480-s timeout, must equal their records exactly: `planning.json`,
   `requests.json`, `walker_shadow.json` and the physics trace. Loading once and encoding once cannot change a number, so this
   replaces the 80-mission rerun proposed earlier. If they differ, the 80 missions run, against 68 with at most 3 fewer and no collisions.
2. **Crash fixes.** The two crashed `wo_*` missions rerun and must pass their crash points. Their results update the record for
   these 80 missions; no other mission can change.

**Held-out evaluation** (`configs/experiments/single_model_heldout.yaml`, cohorts `smh_*`): once, the same 140 missions as `cufh_*`,
the first unexamined evidence for the walker handover. No hand rule changes here, so spent mazes 30-49 are still fair for a model version.
- **Bar, set before scoring:** at most 5 fewer round trips than `cufh_*`'s 125 (the 3-of-80 allowance scaled to 140), no collisions.
  The sign test is reported beside it, against `cufh_*` and against lv2's 112.

**One reference from here on.** The bar's reference moved each round (67, then 68), and an 80-mission bar passes a change truly 3
missions worse 61% of the time, so small losses can add up unseen. From this piece, each handover is measured against the same
record, this piece's 80 missions, with a running total, and the 3-mission allowance applies to that total.

### P8. What the working planner owes to each part (approved 1 November)

**Why.** An audit of the records and code found the evidence for what comes next is thin:
- In `held` mode the model's positions reach two places only, the close-up stand-off and mover-trail marking. The clearance check never
  sees them, and walkers on the map and the depth stop still come from depth. No run shows what these are worth.
- The module oracles that set the handover order were measured on lv2, before close-up and mover trails.
- Every mission so far had polite walkers, which stop for the robot. "No collisions" and "prediction changes nothing" are shown only for those.

This piece adds no capability and changes nothing in the working setup, so it can run before P7 merges. Its results choose the next handover.

**Runs** (`configs/experiments/working_measures.yaml`, cohorts `wm_*`, 80 missions a group unless noted, on the validation mazes):
- **No tracks** (`wm_none_*`): the working setup with the planner given no tracks and no trails, one and two walkers, paired with the
  fixed record (`wo_*` with P7's crash fixes). The same missions are used so that it pairs with that record directly.
- **Module oracles on the current planner**, two and four walkers (40 each), on C1 with the hand tracker so that they run at 14 missions at
  once; C1 and C5 are level on this planner and these modules do not depend on the forecaster. C1 references: `cuf_obst2_c1` and
  `wm_ref_obst4_c1` (40 new missions, the fix included, which `cu_obst4_c1` lacks).
  - `wm_pose_*`: the true pose.
  - `wm_map_*`: the true map (`map_oracle: full`).
  - `wm_true_*`: every walker's true position in place of the tracks, no speeds (`walker_mode: truth`): the ceiling for what P6 handed over.
- **Walkers that do not yield** (`wm_rude_*`, `obstacle_polite: off`), one and two walkers: the hand tracker driving with its speeds and
  straight-line forecast (`walker_mode: shadow`) against the model's positions (`held`), paired.

**Reading, set before anything is scored.**
1. **No tracks.** At most 3 fewer than the fixed record means the walker handover is not shown to change missions at this resolution, and the
   record says so. No bar; nothing is switched off on this result alone.
2. **Next handover.** The oracles are read pooled over the 80 missions, against the C1 references. The pose goes next if the pose oracle has
   the largest net gain, at least 4 missions, with wins at least twice the losses. Otherwise memory goes next, as planned. A map gain
   points to memory too, since the map needs it.
3. **Speed.** It stays parked unless, without yielding, the hand tracker beats the model by more than 3 of 80 or has at least 3 fewer contact stops.

**Compute.** About 7.5 hours on the GPU (the three 80-mission C5 groups) and about 3 hours of C1 missions, one after the other behind P7's
held-out run. C1 is not run beside C5: it is untested, and the machine runs unattended overnight.

### P9. Memory: the walkers the robot no longer sees (approved 6 November)

**Why.** Nearly every walker contact stop on record has been the robot's blind rear: reversing or turning in place into a walker out
of the camera's view. The map does not hold such a walker (`mover_trails`: a track's cells revert to floor out of view), the
hand tracker forgets it after 1.2 s, and the deployed model sees 0.3 s. Of the 8 contact stops out of view with the model's
positions and walkers that do not yield (P8), 6 were with a walker last seen 7.6-11.7 s before, 2 never seen; P6's and P7's
four were seen 3.8-60 s before. A memory of about ten seconds could reach most of them; one that has never seen the walker cannot.

**What is handed over.** What is behind the robot: out of the camera's view, the planner's clearance checks read where the
model remembers walkers, in place of the rule that out of view there is nothing. The geometry (where a remembered place
moves when the robot moves, from the visual odometry's pose) is given; what is there, how long it stays and where a walker
goes are learned (`models.memory`).

**Steps.**
1. **Labels and baselines** (`data.memory_labels`, `eval.memory_baselines`): every corpus v2 unit with walkers, a
   body-frame grid (0.2-m cells, ±1.6 m) of where walkers are, in view or not; scored on the cells out of view, by
   average precision, against what the robot could know without learning (forget after 1.2 s, hold where last seen,
   walk on at the last velocity, a per-cell prior), from true sightings and the true pose, so upper bounds.
2. **Probe H-JEPA v2** (`eval.memory_probe`): its upper levels' snapshots (level 2: 1.6 s apart over 3.2 s, level 3:
   12.8 s), read into the same grid. Stop here if they already remember.
3. **Train the memory.** A body-frame grid (±3.2 m) of learned features, moved by the pose change each step and updated
   at 5 Hz by a convolutional GRU from the world model's state (`training.memory`). Stage A on the deployed model's fixed
   states, to show it learns; stage B jointly with the encoder and the world model's own objectives
   (no frozen level 1 in what is deployed).
4. **Missions.** The planner's clearance checks (forecast paths, turns, the stopping projection and the dispatch depth
   stop: the 1-cm cells) also see each remembered walker out of the camera's field of view, as a disc of the walker's
   radius at the probability-weighted centre of each connected group of cells above `τ`. Routing does not see them. `τ`
   is fixed before any mission: the lowest threshold whose out-of-view precision on 200 training units is at least 0.5.

**Bars, set before anything is scored.**
- **The memory (step 3):** average precision out of view above the best baseline's on the validation units, and in view no
  worse than the deployed state read one frame at a time (the probe's `now`) on the same frames.
- **Missions (step 4),** walkers that do not yield (80, `wm_rude_model_*`'s missions): contact stops with the walker in contact out
  of the forward view at the stop at most 3 (8 in P8 by this count), round trips at least 11. Four walkers (40, `wf_held_c5`'s): contact stops at most 2, round trips at least 21.
  The fixed record (80): within the running allowance of 3 below 70, no contacts. Walkers that do not yield are in every
  acceptance test from here on (decided 6 November).

### P9b. The planner reads the memory as a veto (approved 6 November, after P9's missions failed)

**Why.** P9's memory passed its bar, but its walkers in the 1-cm cells turned a walker held beside the robot into a robot
inside its own footprint, and the turn exits then measured against the walker instead of the walls: 20 contact stops with
walls, none with the memory off (STATUS, "P9: memory, steps 3 and 4").

**The change** (`--walker-memory veto`; P9's use stays as `on`): remembered walkers no longer enter the map's cells. A last
selection stage (`selection.remembered_veto`) rules out any action whose forecast brings a point of the body nearer to a
remembered walker than now, once within 0.45 m, and takes the best clear action left, else hold. The memory, its threshold
and the jointly trained world model are P9's, unchanged.

**Test and stopping** (PLAN "Phases and gates"). First the 80 missions with walkers that do not yield (`memv_rude_*`),
against P9's bars there: out-of-view walker contacts at most 3, round trips at least 11. Stop and report if wall contact
stops reach 5 (P9: 20, memory off: 0), or as soon as either bar is decided. Only if both pass, the four-walker (40) and
fixed-record (80) cohorts against P9's bars.

**Result and what is deferred (6 November).** The veto removed the wall contacts but failed the out-of-view walker bar after
8 missions (STATUS, "P9b"). Piece 3 closes as a measured negative result: the memory exists, passes its offline bar, and is
not yet good enough at the body to keep walkers off. **To revisit after the pose piece** (decided 6 November): the memory
near the body (finer cells within about 0.8 m of the robot, more loss weight there, and the walker's motion rather than a
still position, so the veto can be read against where the walker will be), then P9b's missions again with the same bars and
stopping rule. Better poses from the next piece also sharpen the memory's warp.

### P10. The world model carries the pose through frames visual odometry cannot measure (approved 6 November)

**Why.** With walkers that do not yield, pose loss ends more missions than anything else: 35 of 80 with the model's
positions, 31 with the hand tracker (P8), and about half of P9's and P9b's. In all 66 of P8's, visual odometry raised "neither
camera measures the current frame" with a walker parked about 0.55 m ahead, and **the robot was standing still**: zero commands
and no movement over the last 2 s in every one. The missions ended at a median 166 s of 480, so time was left. Today a frame that
no pass measures ends the mission (`perception.visual_odometry`, `PoseLost`), however briefly the view is blocked and however
little the robot has moved. With polite walkers the true pose bought only 2 of 80 (P8), so whether the pose is worth handing over
turns on walkers that do not yield.

**What is handed over.** Where the robot is while the cameras cannot say: during an outage the pose is carried by the world
model's prediction of its own motion under the commands actually applied, and visual odometry restarts from the carried pose
once frames measure again. Rotation stays with the gyro, as in visual odometry today; what is learned is the translation.

**Steps.**
1. **The upper limit, and how long outages last** (GPU, about 2.5 h). The 80 missions of `wm_rude_model_*` (C5, model positions,
   walkers that do not yield) with the true pose (`wm_pose_rude_*`), visual odometry running beside it in shadow. When the shadow
   loses the pose, it logs the outage and restarts at the true pose on the next frame it can measure, so each mission records
   every outage: its length, how far the robot moved and turned during it, and where the walker was.
2. **The carrier, offline** (GPU, about 1-2 h). On corpus v2's validation units, windows shaped like step 1's outages (length
   and motion; a walker within 0.8 m in the forward view), each frame's position carried by one 100-ms forecast of the applied
   commands from the frames before it, yaw from the gyro. Three carriers on the same windows: the world model (C5's rollout
   and decoder), C1 (the ridge command model, as the bridge) and the commands integrated as if executed exactly (the floor).
3. **The code** (`perception.carried` or similar, unit tests). On `PoseLost` the controller enters a carried outage instead
   of ending: each frame's pose is the carrier's; mapping and planning go on from it. Every frame a fresh visual odometry is
   started there; once it measures 4 frames in a row, its poses, composed with the carried pose at its start, replace the
   carrier, and floor registration reads them as before. The outage ends the mission as now if the robot moves farther during
   it than the distance at which step 2's carrier reaches 5 cm of error at the 90th percentile. Off by default
   (`--pose-carry off|model|c1`).
4. **Missions** (GPU, about 6.5 h): walkers that do not yield (80, the same missions), then the fixed record (80) and four
   walkers (40, `wf_held_c5`'s).

**Bars, set before anything is scored.**
- **Gate after step 1.** The pose goes on only if the true pose gains, against `wm_rude_model_*` (11 round trips), at least 4
  net with wins at least twice the losses (P8's rule for the pose). If not, P10 closes there: pose losses would only turn into
  timeouts or contacts, and the record says so.
- **The carrier (step 2).** The world model carries the pose if its error at the end of the windows is at most 5 cm at the 90th
  percentile, and its median no worse than C1's. If only C1 passes, C1 carries it, and the record says the pose is bridged,
  not handed over.
- **Missions (step 4).** Walkers that do not yield: missions ended by pose loss at most 9 (35 now), round trips at least 11 plus
  half the true pose's net gain from step 1 (rounded down), contact stops at most 13 (10 now). Over every carried outage, the
  position error against the truth when visual odometry takes over again at most 10 cm at the 90th percentile. The fixed
  record (80): within the running allowance of 3 below 70, no contacts. Four walkers (40): contact stops at most 2, round
  trips at least 18 (`wf_held_c5` 21, less 3).
- **Stopping** ("Phases and gates"): every 20 missions. Step 1 stops early only if the gate can no longer be met. Step 4 stops
  when a bar is decided; a new failure in at least 5 of the first 20 (a position jump at takeover, a crash in the carrier) stops it
  as broken.

**Compute.** About 11 GPU-hours, at most 6 world-model missions at once, mazes 10-29 only (50-89 stay held). Step 1 needs only the
shadow log, so it can run while steps 2 and 3 are written.

**Result (7 November).** The gate failed: stopped by the stopping rule after 74 missions, the true pose 3 won, 5 lost against
`wm_rude_model_*` (STATUS, "P10"). Pose losses become timeouts and contacts with walkers out of view. Offline, the deployed world
model fails the carrier bar (90th percentile 28.5 cm) and C1 passes (1.7 cm, limit 0.05 m of carried path). P10 closes as a
negative result; steps 3 and 4 do not run, and `--pose-carry` stays off.

### P11. Getting out of the way of a walker that waits (approved 7 November)

**Why.** A walker that does not yield walks up to the robot and waits for it to leave its path (`sim.obstacles`: it stops while
the robot is within 0.625 m ahead of it, and never turns back). The planner treats the walker as an obstacle and waits too. In
P10's 74 missions with the true pose (a walker "waits on the robot" when it has stood still at least 1 s within 0.70 m with the
robot ahead of its last heading):
- all 40 timeouts end in such a stand-off; it covers a median 81% of the mission, its longest stretch a median 222 s, and the
  robot stands still 94% of it and reverses 2%;
- 22 of the 24 contacts with walkers are with a still walker that had been waiting on the robot, 12 of them out of view in the
  last second, so out-of-view contacts are a symptom of the stand-off;
- no mission with a stand-off of 60 s or more made a round trip: 0 of 55 (P8's runs: 0 of 57).
During stand-offs the walker is within 60° of the heading 86% of the time and in the forward view 71%, so the model's tracks
see most of them. P4f's back-off rule (`planner.give_way`, off in the working setup) backs off 0.40 m at most 3 times per track,
and a walker that does not yield just follows it.

**What changes, and why it is a hand rule first.** This piece adds a response, it does not hand one over: the corpus barely
contains the decision (with a mover waiting near and ahead the robot holds or turns in 93% of the next 1.6 s, P4f), and P4f's
model ranked retreats inverted even after a give-way top-up. So the rule comes first, its encounters become the data, and P12
hands the decision to the world model.

**The rule** (`planner.vacate`, `--vacate on`, off by default).
- **Trigger:** a confirmed track (the model's walkers, `held`) within 0.9 m and in the front half that has stayed within 0.15 m
  of one spot for at least 4 s. Polite walkers turn back after 3 s, so they should rarely trigger it.
- **Retreat:** back along the robot's own travelled path (breadcrumbs every 0.10 m, known floor), facing the walker so that it
  stays in view. Each plan takes the reverse lattice candidate (-0.10 m/s, yaw -0.45 to 0.45 rad/s) whose world-model forecast
  ends nearest a point 0.5 m back along the path, among those whose forecast path stays on observed floor with the footprint's
  0.45 m of clearance from everything but that walker, and ends no nearer it.
- **End:** no confirmed track within 1.2 m for 2 s (the walker has turned off; the planner resumes), or the path runs out, or
  5 plans in a row with no admissible step, or 120 s. Then 10 plans before it can trigger again.
- **Records:** every encounter (its trigger, steps, end and the walker track) is logged in `planning.json`, the seed of P12's data.

**Steps.**
1. **Code and unit tests** (CPU): the rule, `--vacate`, per-mission counts in `cohort`.
2. **Walkers that do not yield** (`vacate_rude_obst{1,2}_c5`, 80, GPU about 3.5 h): the working setup with the rule, paired with
   P8's `wm_rude_model_*` (11 round trips, 10 contact stops).
3. **The fixed record** (`vacate_obst{1,2}_c5`, 80, about 3.5 h): polite walkers, paired with the fixed record (`wo_*` with
   P7's two crash fixes, 70 of 80).
4. **Only if step 2 fails:** the same 80 missions with the true walker positions (`walker_mode: truth`), to tell the rule from
   the tracks.

**Bars, set before anything is scored.**
- **Step 2:** round trips at least 21 (net gain at least 10) with wins at least twice the losses, contact stops at most 10.
- **Step 3:** within the running allowance of 3 below 70, no contacts.
- **Stopping** ("Phases and gates"): every 20 missions; stop when a bar is decided, or as broken if a new failure (a crash, a
  wall contact during a retreat) appears in at least 5 of the first 20.

**Compute.** About 7 GPU-hours, at most 6 world-model missions at once, mazes 10-29 only (50-89 stay held). Step 3 runs only
once step 2 passes.

**Result (7 November).** Stopped during step 1: in six smoke rounds (21 missions where the rule could act) the robot never
got out of the walker's way, and no round trip came of it (13 timeouts, 4 pose losses, 4 contacts; STATUS, "P11"). The
waiting walker stands inside the cameras' blind zone (its face about 0.1 m from the lenses, under the 0.2-m depth minimum),
so the map, the model's walker head and visual odometry all lose it once the robot moves. All 35 "walker gone" endings
checked against the truth were wrong. The robot stops wedged just past a corner, and the true pose does not rescue it.
Steps 2-4 do not run; `--vacate` stays off. The rule as finally coded is in STATUS and `planning/planner.py`.

### P12. The world model decides when to give way (planned; after P11 merges, if P11 passes)

*Superseded (7 November)* by the project review's plan (`docs/REVIEW_2026-11-07.md`, section 6): data that contain the
decision, the world model as the decision-maker, and range sensing as an observation. The sketch below is kept for the
record.

The rule's when and how far become the model's. Sketch, to be set out in full for approval when P11 closes:
1. **Data.** A corpus v2 top-up of kind `vacate`: free units with non-polite walkers, driven like `GiveWayDriver` but with P11's
   retreat in its repertoire and its choices varied on purpose (hold for 2-30 s, retreat for 0.3-3 m, step forward), so that
   the same stand-offs end in different ways: a walker that keeps waiting, one that follows, one that turns off. P11's mission
   encounters say which situations to weight. Gate on the data: at least 25% of the stand-off windows followed by the walker
   moving off the robot's path within 10 s.
2. **Model.** The world model learns what each response leads to: whether the robot's way ahead is clear after H seconds under
   hold or under retreat, either from rollouts read by the mover head or from a response head on the latent, trained with the
   encoder as before. Offline bar: it ranks hold against retreat better than the rule's trigger on held-out units.
3. **Missions.** The model's choice replaces the rule's trigger and end (when to back off, when to go again), on P11's missions;
   bar: no worse than the rule, no more contacts.

The memory near the body (P9b's deferred follow-up) waits until after P12, and returns only if contacts with walkers out of
view remain.

### P13. Review phase A: observations that can show the problem (approved 7 November)

The project review (`docs/REVIEW_2026-11-07.md`, approved 7 November with its plan) puts the world model in charge:
phases A-E. This is phase A. It builds what the later phases need to observe, collect and judge, and changes no
behaviour of the working setup by default. Branch `feature/phase-a-observations`.

**1. A range sensor** (`go2nav/sim/range_sensor.py`, `--range-sensor on`).
- **Model:** after the Go2's L1 LiDAR, 360° in azimuth, idealised to one horizontal ring:
  - 720 beams (0.5° apart) from a mount 0.30 m forward and 0.12 m above the base origin;
  - ranges 0.05-20 m, Gaussian noise σ 1 cm (seeded), one scan with each 10-Hz frame;
  - cast analytically against the wall boxes and the walkers' cylinders, never the robot's own body.

  The walls and walkers are vertical prisms, so one ring sees what a 90° fan would. The real L1's floor returns and
  self-occlusion are left out, and the record says so.
- **Recorded** in each frame's packet as `range` (ranges and validity), so phase B's corpus has it.
- **Tests:** casts against a box and a cylinder, the minimum range, noise that replays exactly.

**2. The hand reference with the sensor.** With `--range-sensor on`, the planner gets the sensor's returns:
- returns within 1 m join the dispatch check's obstacle cells;
- every return joins the map's occupied 1-cm cells at the frame's pose.

Floor and free space still come from the cameras, so routing is unchanged. This is the reference phase D is measured
against, with the same sensor.
- **Measure, no pass mark:** P10's 80 missions with walkers that do not yield (`rs_rude_obst{1,2}_c5`), the working setup
  plus the sensor, paired with `wm_rude_model_*` [P8's run, 11 round trips, 10 contact stops]. Read: round trips;
  contact stops by kind (walker in view, walker out of view, wall); timeouts; pose losses; stand-off seconds. About 3
  GPU-hours.
- The other two reference suites phase D needs (the fixed record's 80 missions, four walkers' 40) run before phase D,
  about 4.5 GPU-hours.

**3. Reactive walkers** (`sim/obstacles.py`, `behaviour: reactive`, alongside polite and non-polite):
- They walk the passage graph as now, but steer round the robot and each other.
- They pass where the gap allows their radius plus 5 cm, and otherwise wait.
- Each walker draws a patience (2-20 s), after which it turns back, and a yielding share decides whether it stops for
  the robot as a polite walker does.
- They never move into the robot (5-cm gap, as now). Their draws are recorded in the placement, so a mission replays
  exactly.
- **Tests:** passing in a wide corridor, waiting then turning back in a narrow one, exact replay.

**4. Layout families** (`go2nav/mazes/families.py`). Every family stays on a cell grid with axis-aligned walls, so the
walkers' passage graph, the scene builder and the casting work unchanged. The pitch becomes a per-layout value, read from
the specification's `evaluation_layout.pitch_m` (every registered set already records it) by the walkers, the scene and
the episode builder.
- **Family A:** today's 4×4 tree mazes, 1.3 m pitch.
- **Family B (development):** 4×4 grids, pitch drawn from 1.1, 1.3 and 1.6 m. A spanning tree plus 2-3 extra passages
  (loops), and one or two 2×2 rooms with their inner walls removed. (5×5 was planned, but the layout identity's exact
  canonical form takes at most 24 cells; the LeWM corpus is already on 5×4 trees.) Set `loops_rooms_v1`: dev_tune 0-9,
  validation 10-29, two episodes each.
- **Family C (held out for good):** offices, a different construction, on a 6×4 grid at a pitch of 1.2 or 1.4 m. A
  corridor along one row; below it rooms of 2×1 cells; above it a 2×2 room or an outer 2×1 room with an inner one behind;
  one door each, sometimes two. Set `offices_v1`: 20 layouts, two episodes each. It is never used for collection,
  tuning, training or smoke tests, and is run only for a claim the user approves.
- **Tests:** connectivity, identities and exclusions as today's sets, walls matching the passages, the pitch read
  through.
- The hand planner gets a few smoke missions on family B. Failures there are information, not something to tune.
  Family C gets none, to stay unseen: its code paths are family B's and the generator's, covered by unit tests and by
  its exact regeneration.

**5. Metrics** (`eval/cohort.py`). Per mission:
- time to the beacon and home;
- path length;
- stand-off seconds (from the true walker states, as `outputs/vacate/standoff.py`);
- contacts per kilometre.

Per comparison, the exact sign test as now, under the stop rule. Each suite's fixed anchor (the run every later one
pairs with) is named in the suite's configuration.

**Gate to phase B.** All five items built and unit-tested, the full suite green, the reference measure reported in
STATUS, and family B smoke-tested with the hand reference. Then this branch merges, and phase B (data that
contain the decision) is set out on its own branch.

**Compute.** About 2-3 days of building, mostly CPU, longer than the review's 1-2 days because of the layout families.
GPU: about 3 hours for the reference measure, then about 4.5 hours for the other reference suites before phase D. At
most 6 world-model missions at once, EGL_DEVICE_ID=1, mazes 50-89 of family A still held.

### P14. Review phase B: data that contain the decision (proposed 8 November; preparation approved 8 November)

**Why.** In corpus v2, when a walker waited near the robot, the robot held or turned in place in 93% of the next 1.6 s
(P4f). The stand-offs that end every failed mission with walkers that do not yield (P11) were almost never resolved in
the data. A model that learns only from observation cannot learn from that what a retreat or a step aside leads to. This
phase records those outcomes, and adds the range sensor to everything the model will see. Nothing in it changes how the
robot is controlled. Branch `feature/phase-b-data`.

**1. Range scans for corpus v2, cast offline** (`go2nav.data.range_backfill`; approved and running 8 November as
preparation). Every frame of corpus v2's 5,200 units gets the scan the range sensor would have given, from the recorded
pose, the walkers' recorded positions and the maze's walls. The output is written to `go2nav_lewm_v2_range`; the corpus
is never touched. Check against the units' own truth labels (`free_rays.npy`): on 24 units the forward and backward beams
differ from the labels by a median of 0.7 cm, 2.1 cm at the 95th percentile.

**2. A family B training set** (`configs/mazes/loops_rooms_corpus_v1.yaml`; preparation). 1,300 layouts with loops and
rooms on 5×4 grids, the corpus mazes' size: lewm_train 0-1199, lewm_val 1200-1299. It excludes every family B evaluation
layout and the held-out family C.

**3. The stand-off driver** (`StandoffDriver`, kind `standoff`). It extends `GiveWayDriver`; its encounters are
stand-offs:
- **Approach.** It faces the nearest walker in sight, then either walks to 0.6-1.1 m from it or stops in its path and
  lets it come.
- **Wait.** It holds for 2-30 s, drawn log-uniform, so both short and long stand-offs occur.
- **Resolve,** chosen at random:
  - retreat along its own path, 0.3-3 m (35%);
  - step aside into the side with most room (20%);
  - turn away and walk off, 1-3 m (20%);
  - hold on, 5-20 s (15%);
  - advance (10%).
- **Safety.** Every command passes the free driver's stand-off rule on the true walls and walkers, so the driver never
  touches anything.
- **Role.** The driver only makes sure the outcomes are observed. No model is trained to imitate it.

**Revised in four pilots** (7 November, collection approved; 48 units each, mazes 0-23 of both families; each set
aside on the data drive, `_set_aside_standoff_*`). The first 69 units of the collection as designed met the gate on
nothing: against walkers that do not yield, 43 stand-offs, none resolved, none with the robot 1 m away. Such a walker
follows a robot that only backs off (both moved 0.4 m and stayed 0.62 m apart), so in a corridor the move that lets it
pass is to get out of its lane at a junction. The driver now:
- **gives way** (35%): back along its own path at 0.25 m/s to the first side opening (0.3-4 m), line up with the
  opening's middle, turn to it at 0.8 rad/s and go 1.0-1.5 m into it at 0.30 m/s;
- waits 1-6 s before resolving (corpus v2 already holds 6.7 h of stand-offs in which nothing happens; *hold on* keeps
  long ones), and retreats at 0.10 or 0.20 m/s; resolutions: give way .35, retreat .15, aside .15, walk off .15,
  hold .10, advance .10;
- **unsticks:** a driver commanding motion that has not got 0.20 m from where it was 6 s ago, with a walker within
  0.8 m, gives way (alternately walks off), and an escape step is kept 1.5 s. 86% of pilot 2's stand-off frames were the
  driver stuck under its own stand-off rule, turning in place for up to 60 s or stepping back and forth;
- **ends a pinned unit:** stuck three times on one spot (between two walkers that do not yield, or a walker and a
  wall: walkers that never give up make that permanent), the unit ends ('PINNED', frames kept).
Free starts also use the layout's own pitch now (they used 1.3 m, so on family B the robot could start against a wall),
and the stand-off units run the no-slip pass (P13 item 6).

| Pilot | Resolved within 10 s, stand-offs | Same, frames | Robot moved 1 m away | Contact stops |
|---|---|---|---|---|
| First 69 units (family A) | - | 7.9% | 4.3% | 1 |
| 1: give way | - | 8.6% | 9.2% | 1 |
| 2: faster | - | 3.7% | 15% | 0 |
| 3: unstick | 21% | 12% | 26% | 1 |
| 4: no progress, pinned | 20% | 5.7% | 31% | 2 (4%) |

**End to end, one unit** (8 November, scratch root; family B maze 5, two reactive walkers): 900 frames, no contact,
40% of the frames in stand-off segments. Its live range scans equal the offline cast at the same recorded poses
exactly (largest difference 0.0 m), so item 1's backfill is the live sensor. Its walkers passed or waited beyond 0.70
m, so the audit counted no stand-offs in it.

**4. A stand-off top-up** (`collect --kinds standoff`).
- **Units:** 1,200 training and 100 validation units of 900 frames each.
- **Layouts:** half on corpus v2's family A mazes (lewm_sets_v1, 5×4 trees), half on family B (loops_rooms_corpus_v1).
- **Walkers:** one to three per unit, 40% of units reactive, 40% non-yielding, 20% polite.
- **Recorded:** everything corpus v2 records, plus `range.npz` from the live sensor, plus each walker's internal state
  (waiting, behaviour, yielding, patience) as labels for probes.
- **Compute:** about 8 hours of collection on the CPU, rendering on the R9700. It runs after the phase A reference
  suites, or beside them with fewer workers if the first minutes stay healthy.

**Gate on the data, set before collection, read before any training.** A stand-off window is a walker standing still
for at least 1 s within 0.70 m with the robot ahead of its last heading.
- At least 20% of stand-offs resolve within 10 s: the walker is out of the stand-off and more than 1.0 m from the
  robot. **Amended 7 November after the pilots** (approved; it first read "at least 25% of stand-off frames"). Counted by
  frames, a few long stand-offs decide the share: 12% and 6% in pilots 3 and 4, whose drivers differ only in how they
  get unstuck, against 21% and 20% counted per stand-off. What a world model can learn from is the number of distinct
  resolutions it sees, not how long the unresolved waits last. `standoff_audit.gate` checks the amended conditions.
- At least 20% of stand-offs see the robot move at least 1 m away from where it stood, further from the walker.

Corpus v2 against the gate (`go2nav.data.standoff_audit`, all 5,200 units; `outputs/phase_a/standoff_audit_v2.json`):

| Corpus v2 | Stand-offs | Stand-off frames | Resolved within 10 s | Robot moved 1 m away |
|---|---|---|---|---|
| All | 3,740 | 241,193 (6.7 h) | 2.6% | 4.1% |
| Walkers that do not yield | 3,374 | 98% of them | 0.9% | 2.2% |
| Polite walkers | 366 | 2% | 88% (they turn back) | 22% |

The corpus already holds 6.7 hours of stand-offs with walkers that do not yield, and under 1% of them resolve: the model
has watched stand-offs in which nothing happens. The give-way top-up's retreats (0.1-0.3 m) did not change that.
- Every walker behaviour is drawn for at least 15% of the units, and both layout families supply at least 15% of the
  stand-off frames. Non-yielding and reactive walkers each supply at least 15% of the stand-off frames. Polite walkers
  stop 0.8 m away and turn back after 3 s, and yielding reactive ones wait 0.40 m short of the robot's outline (a
  centre about 0.95 m away), so under the 0.70-m definition they make few stand-off frames by design.
- Contact stops in at most 5% of units, as corpus v2's gate.

If the gate fails, the driver's weights change and a small top-up runs again, measured the same way. No training starts
on data that fails it. The collection runs with pilot 4's driver (2de1826); pilot 4's 48 units are its first.

**Collected 7-8 November.**

The first full collection, at ed0cbb5 with 1,300 units, failed the gate:

- 18.7% of its 1,623 stand-offs were resolved, against the 20% the gate requires.
- Non-yielding walkers' stand-offs resolved 15.6% of the time, reactive walkers' 24%.
- 127 non-yielding units ended pinned. They held 542 of the 1,192 non-yielding stand-offs, and 5% of those resolved.
- 102 of the 171 pinned units ended in a dead end with a non-yielding walker at its mouth. That walker never turns back, so no move can resolve the stand-off.

The fifth revision was approved on 8 November (89ef678). When the driver is stuck and every way out with 1 m of room runs into a walker within 1.3 m, it is now pinned at once rather than after three tries. The 527 non-yielding units were set aside in `_set_aside_standoff_ny_ed0cbb5` and recollected; pilot 5 (mazes 0-59) was their first 51.

On the same 527 units, the revision resolved the same number of stand-offs (186) out of fewer recorded (945 against 1,192). It records fewer hopeless repeats; it adds no resolutions. Contact stops fell from 17 to 3.

The reactive and polite units stay at ed0cbb5. The revision changes nothing there until a driver is stuck with a walker at the robot. A reactive walker turns back after its patience, so a later collection with reactive walkers should limit the rule to walkers that do not yield.

**The gate on the corpus: passed.**

| | Result | Gate |
|---|---|---|
| Stand-offs resolved within 10 s | 22.1% of 1,376 | ≥20% |
| Robot moved ≥1 m away | 27.9% | ≥20% |
| Stand-off frames, non-yielding / reactive | 74% / 25% | ≥15% each |
| Stand-off frames, families A / B | 46% / 54% | ≥15% each |
| Contact stops, `standoff` / `standoff_b` | 25/650 (3.8%) / 14/650 (2.2%) | ≤5% |

198 units ended pinned.

Indexed 8 November: 6,500 units and 4,963,265 windows of 12 frames; the 31 October index is kept as `index_12_pre_p14.*`.

In the corpus audit, two of corpus v2's accepted shortfalls now pass:

- 38,194 rest-start windows;
- an obstacle in view in 23.7% of frames.

The lateral share is 9.5% of blocks, against its gate of 10%; it was accepted at 8.9%.

**Compute.** Preparation (items 1-2): CPU, under an hour. The driver and the collector: about a day of building. The
collection: about 8 CPU-hours. Mazes 50-89 of family A and all of family C stay unused.

### P15. Review phase C: a model that predicts the interaction (proposed 8 November; approved 8 November: proprioception from the IMU and the commands, heads with stop-gradient, family C untouched)

**Why.** P14 gives data in which a stand-off's outcome follows the robot's choice. Phase C asks whether a
self-supervised predictor learns that outcome. Corpus v2's models scored AUC 0.19-0.40 on the give-way contrast,
inverted, against a privileged ceiling of 0.87. This phase decides the thesis (docs/REVIEW_2026-11-07.md). Branch
`feature/phase-b-data` until P14 merges.

**0. Control** (approved and running, 8 November). `go2_3level_v2`, unchanged, on corpus v2 plus the stand-off units,
with their clips at the upper levels (configs/hjepa/go2_3level_p14_control.yaml). It is scored on the gates below. It
separates the effect of the data from that of the new inputs.

**1. Model: `go2_3level_c`.** H-JEPA as `go2_3level_v2`, levels at 100 ms, 1.6 s and 12.8 s, trained jointly. Upper
gradients flow into level 1, and nothing is frozen.
- **Range input.** Each frame's 720-beam ring (`range.npz`: P14's own units, and corpus v2's backfill in
  `go2nav_lewm_v2_range`) goes into a small 1-D convolution with circular padding, pooled into 8 sectors of 45°. The
  sectors become 8 tokens in the ViT's sequence, with their own position embeddings, so [CLS] attends to the camera
  and the ring together. Invalid beams read as the maximum range, with a mask channel.
- **Proprioception.** The corpus has no joint states. One more token carries what an IMU and the policy give the
  real robot:
  - body angular velocity (`twist`);
  - projected gravity (from the pose's orientation);
  - the applied command history (`applied_history`).

  The base's linear velocity is left out, since hardware has no direct sensor for it. Adding joint states would mean
  recollecting the corpus (about 20 CPU-hours).
- **Rollouts at the upper levels.** Level 2 (1.6 s) adds a 6-step autoregressive rollout loss to the teacher-forced
  one, as level 1 already has with 8 steps. The loss averages every step from 1 to 6, so it covers the 2-6 steps of
  the review, at one fixed shape for the compiled loss; its weight equals the teacher-forced loss's. Level 3 (12.8 s)
  stays teacher-forced: a 257-frame clip holds only its 3 states, and longer clips would cut the stand-off units
  (900 frames) to a few clips each.
- **Heads, with stop-gradient.** They read the latent and never shape it, so the representation stays
  self-supervised:
  - contact at the frame (the gate reads the head on the model's 0.8-s rollout);
  - the robot's own motion over one step and over 1.6 s;
  - walker presence (a walker within 2 m, in view).

  Their labels are privileged and used in training only, from the recorded pose, walls and walkers:
  - contact means the body outline's true clearance falls under 0.10 m (a rectangle of 0.70 x 0.32 m);
  - the number of positives is counted before training, and reported: about 8% of frames in a sample of 30 units.

  Built 8 November (`data.observations`, `data.head_labels`, `models.lewm.ObservationTokens`, `models.hjepa.Heads`,
  configs/hjepa/go2_3level_c.yaml). The give-way probe now replays reactive walkers and family B's pitch, so the
  stand-off validation units are labelled: 11,425 windows from 353 units.

**2. Gates.** Fixed before any model is scored, offline, on the validation units (both families) and the transfer
units. Family C stays untouched until phase D's held-out missions:
1. **Give-way.** P4e's probe (`mover_probe.give_way`), with labels for the new stand-off validation units. The
   retreat-minus-hold contrast must rank the walkers that respond with AUC ≥ 0.80, at 1.6 s and at 3.2 s.
   - At the 12.8-s level: whether the robot's way is clear after a 2-3 m retreat (from `branch`, with a retreat tape
     of that length), AUC ≥ 0.75.
2. **Contact.** The contact head, AUC ≥ 0.9 at 0.8 s.
3. **Own motion at standstill.** The one-step motion head's bias on held frames (zero command) stays under 1 mm a
   frame. P10 found 3-4 mm.
4. **Walkers.** Localisation no worse than LeWM v2's 0.216 m.

L1 health and action sensitivity must not fall below `go2_3level_v2`'s. The control is scored the same way.

**How each gate is read** (`eval.phase_c_gates`, written 8 November before any model is scored):
- **Splits.** `val` is the validation units of both families, every kind but transfer. `transfer` is the held-out
  looks.
- **Gate 1, give-way.** It passes if one rollout readout (ridge or MLP) at one level (1 or 2) reaches retreat AUC
  ≥ 0.80 at both 1.6 s and 3.2 s, on `val` and on `transfer`.
- **Gate 1, the 12.8-s part (revised 8 November, before any model was scored).** From a give-way window, the
  kinematic robot makes the side step (`mover_probe.side_step_tape`), the move P14's driver uses against a walker that
  does not yield:
  - it backs along its own recorded path at 0.25 m/s to the first side opening (at least 0.3 m and at most 2.5 m
    back);
  - it turns to face the opening and goes 1 m in;
  - it holds.

  After 25.6 s (two level-3 steps), the way is clear if no walker is within 0.5 m of the segment from where the robot
  ends to 1 m ahead of where it stood (`mover_probe.way_clear`).
  - The model's input: level 3's states at t - 12.8 s and t, and two steps of its predictor under the side step's
    macro-actions.
  - Read by ridge and MLP readouts fitted on the training units' labels.
  - It passes at AUC ≥ 0.75 on both splits by one readout.
  - Reported beside it: the same readouts on the state at t alone, and the base rates.

  **Why it was revised.** The gate first used a straight 2.56-m retreat over 12.8 s. A straight retreat is the wrong
  move against a walker that does not yield, because the walker follows it. On 80 validation units the straight
  retreat cleared the way where holding did not in 10% of such walkers' windows; the side step does so in 28% (36%
  clear, against 12% after holding). The straight retreat's label is kept and reported.
- **Gate 2, contact.** Windows every fifth frame, with 4 frames of history and 0.8 s after. The contact head reads the
  model's 8-step rollout under the executed commands, against contact at t + 0.8 s. It needs AUC ≥ 0.9 on both splits.
  - The control has no heads, so it is read by readouts fitted on frozen latents. With stop-gradient heads that is
    the same test.
- **Gate 3, own motion at standstill.** On windows whose action blocks at t - 1 and t are zero, the norm of the mean
  planar error of the one-step motion head must stay under 1 mm a frame, on `val`.
  - The same head must also beat a zero prediction where the robot moves (skill above 0). A smoke run showed that an
    untrained head reading almost zero everywhere has a 0.09-mm bias.
  - This check was added 8 November, before any model was scored.
- **Gate 4, walkers.** The probe's MLP localisation at h = 0 (median error), on corpus v2's own validation kinds, which
  are the windows LeWM v2's 0.216 m was measured on.
- **Health.** Level 1's L2 and the upper levels' H2 pass, from `evaluation.json`.

**Before data: `go2_3level_v2`, 8 November** (corpus v2 without P14's units; the gates' first run on a trained model).
It fails the give-way gate (retreat AUC 0.40-0.59 on every readout and level), the 12.8-s gate (0.73 val, 0.59
transfer, no better than the state at t alone: 0.73, 0.56), contact (0.90 val, 0.68 transfer) and own motion (skill
-0.27). It passes walkers (0.175 m) and health. Its rollout heads move the walker where it does not respond: the
spurious response is 0.17 m at 3.2 s.

**The give-way gate can be passed** (checked 8 November, after the first score, before the control's and phase C's).
The same label, fitted from the simulator's state at t in the give-way windows (the walker's position, velocity, speed,
whether it waits, the previous command) instead of a latent, scores retreat AUC 0.95/0.95 (1.6/3.2 s) on val and
0.94/0.91 on transfer with a logistic fit, and 0.98/0.97 and 0.98/0.95 with an MLP. Adding the walker's type changes
nothing. Most of it is whether the walker is waiting for the robot (92% of waiting walkers respond to a retreat, 19% of
the others) and how near it is. So a model that predicted the reaction would pass by a wide margin. The gate reads the
contrast of the model's own rollouts, not a classifier on its state, so it is a harder test than this ceiling
(`outputs/phase_c/give_way_ceiling.py`).

**Why the control and `go2_3level_v2` miss the reaction** (9 November, from the gate runs' cached probe features;
`outputs/phase_c/leakage_and_budget.py`). Validation give-way windows, levels 1 and 2, 1.6 and 3.2 s.
- The readout's predicted contrast (tape minus hold) does not depend on the walker's true reaction. Regressed on the
  true contrast and on the robot's own displacement under the tape, the response coefficient is -0.03 to 0.05. The
  leak coefficient is +0.12 to +0.34, and it alone explains R2 0.58-0.79. The model moves the walker with the robot, by
  a quarter to a third of the robot's displacement, whether the walker reacts or not. For example, the control at
  level 1, 3.2 s, under retreat: -0.030 m for walkers that do not react, -0.033 m for those that do; their truth is
  -0.296 m, because a reacting walker follows the robot.
- Without any readout, the size of the latent contrast |z_tape - z_hold| does not separate reacting walkers from
  the rest: AUC 0.40-0.55.
- The rollout's latent error is the same where the walker reacts as where it does not (control, level 1, 1.6 s: 0.34
  against 0.33 of the latent's change). The reaction is too small a part of the latent change to show in the loss.
- The stand-off data did not change any of this (the control against `go2_3level_v2`).

So the latent's response to an action is the robot's own motion and the scene's, never the walker's. The objective
does not pay for the reaction, as it did not pay for the robot's own motion before inverse dynamics. Correction to
the hypothesis of 8 November: the leak is a walker drawn along with the robot, not one reported relative to it.

If gate 1 fails on these data, the thesis has a clean negative result: the self-supervised predictor does not learn
the reaction even when it is observed. The next choice is then supervision on predicted states (P4d's labels on
rollouts) or route 1. The record will say which, and why.

**3. Order and compute.**
1. Build and test: about a day, beside the control.
2. A 30-minute smoke run measures throughput and memory under the 85% cap. The 9 extra tokens a frame add about 5%
   to the encoder.
3. Training: about 15-16 h for 60k steps. It starts when the control finishes, since the R9700 holds one of them.
4. Probes on the CPU.

**4. Result: the run is void as a test of the thesis (review of 9 November, `docs/REVIEW_2026-11-09.md`; approved).**
- **`go2_3level_c` learned its command history.** Permuting one input across 960 validation frames, the 1.5-s
  applied-command history in the proprioception token sets 89% of the latent's variance, the camera 4%, the ring 11%
  (the control: the camera 100%). The history recorded at frame t+1 holds the command of step t, so the
  inverse-dynamics loss is solved by copying (0.168 in the control, 0.0029 here), and walker localisation went from
  0.13 m to 0.43 m. The health checks pass on such a model.
- **The gates do not isolate prediction.** The give-way AUC is matched by a classifier on the command history alone
  (0.77 / 0.73 on val) and passed by the walker's distance alone (0.91 / 0.90 val, 0.87 / 0.83 transfer). (P16's first
  scores add: with the command history held constant the model still ranks responders at 1.6 s, as well as the walker's
  distance does, so part of its score came from the scene.) The 12.8-s
  readout scores the same without its rollout. "In contact now" scores 0.92 on the contact gate. The valid measure is
  the leakage script's slope of the predicted reaction on the true one: between -0.03 and 0.09 in every model.
- **What stands.** The control and `go2_3level_v2` do not predict the reaction, and the stand-off data did not change
  that. `go2_3level_c` says nothing either way. Stopping it at about 50,000 steps was approved; its 20k and 40k
  checkpoints and their gate runs are kept. This is not the clean negative result this section promised, and the
  thesis's base case, a planner on the model, is still untried.
- The review's next steps replace phases D and E's order: P16, P17 and P18 below, each its own piece.

### P16. Measures that isolate prediction (review step 2; approved 9 November)

**Why.** P15's gates were fixed before scoring but never checked against a model that predicts nothing. Every later
model is judged by these measures, so they come first. Branch `feature/prediction-measures`, cut from
`feature/phase-b-data` (phase A is merged; phase B was not yet).

**1. Nulls and a ceiling beside every score** (`go2nav/eval/measures.py`). Fitted on the training units' labels,
scored on the same windows as the model:
- **scene-blind:** a readout on the robot's applied-command history and the tape alone;
- **present-only:** the model's own readout on its states at t, with no rollout and no tape;
- **ceiling:** a readout on the simulator's state at t (`outputs/phase_c/give_way_ceiling.py`, moved into the package).

**The pass mark is one rule for every AUC** (`half_gap`): the model closes at least half the gap between its best null
and the ceiling, on val and on transfer. No bar is a chosen number.

**2. The reaction, read by its slope on matched windows** (`reaction`). *Revised later on 9 November, before any model was
scored.* The text first approved read the slope inside a "stand-off stratum" (the walker still and within
1 m, the robot's commands zero for 1.5 s). Counted on the labels, that stratum cannot carry it: 93-98% of its windows
respond to a retreat alike, so the slope would rest on the few that do not, and transfer holds 85 windows.
- **Matched windows:** give-way windows where the robot's applied commands were zero over the last 1.5 s and just
  before t, whatever the walker does. The command history and every tape are then identical from window to window, so
  a scene-blind model's predicted contrast is a constant, and whatever varies in a model's contrast comes from the
  scene. Val: 1,329 windows from 81 units, 76% responding to a retreat at 1.6 s (81% at 3.2 s). Transfer: 172 from 30
  units, 51% (56%).
- **Slope:** the predicted contrast (the readout on the tape's rollout minus on hold's) regressed on the true one with
  an intercept; 1 for a correct model; 95% interval over units.
- **Offset:** the intercept's size in metres, what the model moves every walker by whether it reacts or not (P15's
  leak); 0 for a correct model.
- **Pass:** for the retreat tape, at 1.6 and 3.2 s, on val and transfer, the slope's interval lies above 0.5 and the
  offset is under 5 cm (the size that counts as a response), by one readout (ridge or MLP) at one level (1 or 2).
- **Reported:** the same for the advance tape (41 responding windows on val at 1.6 s, too few to decide), and the AUC
  of the contrast's size for whether the walker responds, whose null is 0.5 by construction and whose ceiling is a
  classifier on the simulator's state.

**3. Decisions, read as the advantage of one tape over another in the same state.**
- **The side step over holding, at 25.6 s** (`advantage`): the label is "the side step leaves the way clear and
  holding does not" (P15's `clear_side` and `clear_hold_long`; 16% of val windows and 17% of transfer). One readout is
  fitted on both tapes' rollouts against each tape's own outcome, so it tells them apart only through the rollout; the
  score is its value under the side step minus under hold. Nulls: scene-blind (the side step's tape is planned on the
  true walls, so it carries some of the scene, and the null shows how much) and present-only (no tape: 0.5 by
  construction). Ceiling: the same fit on the simulator's state at t with the tape. It sees the nearest walker only, so
  a model can pass it.
- **New contacts within 0.8 s** (`new_contacts`): only windows not in contact at t (1.4% of val windows become
  contacts, 2.3% of transfer). The model's head, or readouts, on the rollout under the executed commands. Nulls:
  present-only (the same reader, and readouts fitted for the future label, on the state at t) and scene-blind (the
  command history and the executed commands). The ceiling is 1: under the executed commands the future is set by the
  present, up to the walkers' draws.
- **Reported beside the advantage:** a critic on the state (one readout per tape on the states at t). If it matches
  the rollout, the predictor adds nothing and the decision can still be read from the state.

**4. A health check with an upper limit** (`training.lewm.validate`, `training.hjepa`).
- `input_shares`: how much of the latent each input sets, by permuting one input across the validation batch
  (the review's check, in the package).
- `action_share`: the share of the latent one step's action sets (one step predicted with shuffled actions against
  the true ones, over twice the latent's variance). Camera-only models read 0.02-0.04 at every validation of their
  runs; `go2_3level_c` read 0.27 at its first, 5,000 steps in, and 0.41 at 50,000. A run above 0.25
  (`runtime.max_action_share`) stops after that step's checkpoint: it would have ended `go2_3level_c` 19 hours earlier.

**5. First scores:** `go2_3level_v2`, the control and `go2_3level_c`'s 40k checkpoint, the reaction from their cached
probe features. They are expected to fail; they show what each measure reads on models whose behaviour is known.

**Compute.** About a day of building. The side step's tapes are planned once per labels file on the CPU
(`measures tapes`). Scoring a model: minutes for the reaction; the advantage and the contact windows are encoded again
on the GPU.

**6. First scores (9 November; STATUS P16).** No model passes any measure, and the measures read as intended.
- **Reaction:** no readout of any model has one cell with the slope's interval above 0.5. Level 1, ridge, retreat at
  1.6 s on val: `go2_3level_v2` 0.03, the control -0.04, `go2_3level_c` at 40k 0.07.
- **New contacts:** the rollout scores what the state at t scores, in every model (skill 0.00-0.14).
- **The advantage measure cannot be used as built.** Its ceiling (0.76 val, 0.72 transfer) does not clear its
  scene-blind null (0.76, 0.73): the side step's tape, planned on the true walls, tells as much as the nearest walker's
  state adds. `half_gap` now gives no skill where the ceiling is within 0.05 of the null (added after these scores; no
  verdict changes). **Agreed 9 November and applied:** the ceiling is 1, as for contacts, since the label is the
  replay's own outcome; the state readout stays in the report. Under it the first scores' skills are -0.41 / 0.25
  (`go2_3level_v2`, val / transfer), -0.28 / -0.06 (the control) and -0.20 / -0.09 (`go2_3level_c`), against a pass
  mark of 0.5: no verdict changes. P17's planner on the true model is the real ceiling for decisions.
- **A correction to the review.** On matched windows, where the command history is constant, `go2_3level_c` still
  ranks the walkers that respond at 1.6 s (AUC 0.82 on both splits; the walker's distance alone scores 0.84 and 0.89).
  So part of its rise on P15's gate came from the scene, not only from the command history. Its predicted reaction is
  4-7% of the true one, on top of 3-4 cm applied to every walker. The verdict on the run is unchanged.

### P17. The planner and its cost, first on the true model (review step 3; approved 9 November; set out 9 November before any run)

**Why.** The cost, the critic and the planner have never been built, and no agent has shown what the suites with walkers
that do not yield allow. With the true model in the planner, a failure is the cost's, the horizon's or the test bed's,
never the prediction's. Branch `feature/planner-true-model`.

**1. A kinematic world** (`go2nav/sim/kinematic.py`). No rendering, no physics engine, the CPU only.
- **The robot** moves exactly as commanded: the request passes the continuous block's bounds and rate limits once per
  100 ms, as in missions, and is integrated at 2 ms. It tracks perfectly, which the real robot does not.
- **The walkers** are the simulator's own (`sim.obstacles`: polite, not yielding, reactive), stepped every 2 ms against
  the robot's pose, from the placement a mission of the same set, maze, episode and count draws. Their walks replay the
  missions' draws; their meetings with the robot differ, since the robot does.
- **Contact** ends the mission, as in missions: the body outline (0.70 by 0.32 m) touching a wall or a walker.
- **The task** is the missions' own (`planning.mission.RoundTripMission` on the true position): the beacon, then home,
  each held within 4 cm for a second at a zero command, inside 480 s.

**2. The planner** (`go2nav/planning/sampling.py`): a sampling planner over command tapes, replanned every 0.4 s.
- **Proposals.** Plain MPPI draws Gaussian noise round one tape, and cannot find a manoeuvre of 20 s (back out, turn
  into a branch, wait, return). So beside Gaussian perturbations of the last plan, the proposals include tapes that
  walk to a nearby cell (any within three passages), wait there 2, 5, 10 or 20 s, and then make for the target, driving
  forwards or backing; a hold; and a straight approach near the target. They are a prior over tapes, built from the
  layout's distances alone. They hold no rule about walkers: which tape runs is the cost's choice.
- **The model** predicts the robot's path from the tape, and the walkers by stepping copies of them against that path,
  at 100 ms. The copies carry the walkers' random generators, so the model also knows their future draws. That makes
  the result an upper bound, generous on two counts: perfect tracking and foreknowledge.
- **The intrinsic cost,** in seconds, three terms, fixed for every run:
  - time: each step not yet at the target;
  - clearance: up to 2 s a second as the outline's clearance falls from 0.20 m to 0.08 m; under 0.08 m a tape is
    discarded. The floor is 0.08 m because a walker that does not yield stops 0.10 m from the outline, and 0.057 m is
    what squeezing past one in a 1.22-m passage would leave;
  - progress: the distance still to walk from where the tape ends, at 0.3 m/s.
- **The terminal distance is the variable under test** (the review's "what critic does the decision need"):
  - `static`: the distance through the walls alone;
  - `walkers`: the distance with the walkers, where the tape leaves them, as obstacles. A sealed way costs 200 s more.
    It is a critic in the simplest form: the time to go if the world froze at the horizon.

**3. Runs.** Validation mazes 10-29, two episodes each, as P13's reference suites.
- **Walkers that do not yield** (80 missions: one and two walkers): horizons 1.6, 6.4 and 25.6 s, each with both
  terminal distances. Six runs.
- **Polite walkers** (80) and **four walkers** (40): the configuration that does best above, and the cheapest.
- **Reactive walkers** (80), if their cost allows: a reactive walker's step takes 50 times a plain one's.

**4. What is read.** No pass mark: this piece measures.
- Round trips per suite and configuration, beside P13's hand reference (7 of 80; 65 of 80; 21 of 40). The best is the
  suite's upper bound.
- Which horizon and which terminal distance the stand-off needs: the smallest configuration within 3 round trips of
  the best.
- Timeouts that end pinned (the robot in a dead end with a walker that does not yield at its mouth): what no planner
  can resolve.
- The lowest clearance each mission kept, and the seconds spent with a walker waiting on the robot.

**5. A ladder of models and two handicaps** (approved 9 November, after the first two runs; set out before any of
its runs). The first runs with walkers that do not yield gave 42 and 51 of 80 at a 1.6-s horizon, against the hand
reference's 7: the kinematic planner knows the map, tracks perfectly and walks at 0.4 m/s, so it often finishes before
it meets a walker. The bound is generous in ways that are not prediction. These runs take the advantages away one at a
time (`planning.sampling.MODELS`; `eval.kinematic_missions --model, --max-speed, --no-cells`).

| Run | The walkers in the planner's model | What the step up to the next run measures |
|---|---|---|
| `frozen_seen` | where the range ring last saw them in its line of sight; unseen ones absent | seeing round corners |
| `frozen` | all of them, where they are now | their velocity |
| `velocity` | carried on at their velocity, stopping at walls | how they react to the robot: what a learned model must supply |
| `fresh` | the simulator's own rules, with new dice each plan | knowing their future draws |
| `true` | the simulator's own, dice included (item 2) | |

- **The ladder:** each model at horizons of 6.4 and 25.6 s with the `walkers` terminal distance, on the three suites
  (walkers that do not yield 80, polite 80, four walkers 40).
- **Slow robot:** the true model with forward commands capped at 0.2 m/s, near the reference's pace, on the first two
  suites at both horizons. It shows how much of a result is finishing early.
- **No cell proposals:** the true model without the walk-to-a-cell tapes, same runs. It shows whether the cost and the
  Gaussian proposals alone find the way out of a stand-off.
- **Slow and ring-only:** `frozen_seen` at 0.2 m/s and 6.4 s on the first two suites: the nearest the kinematic world
  comes to what the hand reference knows, except the map.
- **Read:** round trips and contact stops per run, as a table. No pass mark. The step from `velocity` to `fresh` is the
  figure the world-model work is judged against: what predicting the walkers' reactions is worth to this planner.
- The model steps the walkers at 100 ms where the world steps them at 2 ms, and lags the world by about 4 mm a second.

**6. Results (10 November; STATUS P17).** With walkers that do not yield the upper bound is about 72 of 80, against
the hand reference's 7. A 6.4-s horizon suffices when the terminal distance counts the walkers (69; 48 without), or a
25.6-s horizon without (72). The ladder at 6.4 s: frozen walkers 47-49, velocity 64, the simulator's rules 69, the
truth 69; contact stops 9-13, 7, 0, 0. Capped at 0.2 m/s: 53. Without the cell proposals: 66, so item 2's claim that
plain proposals cannot find the manoeuvre was wrong. Polite 80 of 80, four walkers 38-40 of 40, reactive 80 of 80.

**Dropped from the outline:** the offline score on the corpus's stand-off windows. Those units have no goal, so the
cost's progress term has nothing to measure there; the missions answer the same question in closed loop.

**Compute.** CPU only. A plan takes 0.1-0.5 s with plain walkers; a mission 1-8 minutes; a run of 80 missions under an
hour on 28 processes.

### P18. The decision by an intrinsic cost, in missions (review step 4; approved 9 November; set out 10 November before any mission)

**Why.** The world model's prediction has never chosen an action except through the hand planner's stages. This piece
puts a cost in their place where the model already suffices: still mazes and polite walkers. Branch
`feature/planner-in-missions`, stacked on `feature/planner-true-model` (approved).

**1. What changes: one function** (`go2nav/planning/cost.py`, `--decision cost`). At each plan the controller has the
forecasts of the 25 lattice candidates over 0.8 s, the waypoint from the route, and the range sensor's returns.
`cost.select` scores each candidate in seconds and takes the cheapest:
- **to go:** from the pose the forecast ends at, the distance to the waypoint at 0.3 m/s plus the turn towards it at
  0.45 rad/s; nothing inside the arrival radius. When the route asks for a look around, the turn left to that heading;
- **clearance:** up to 2 s a second as the body outline's clearance to the returns falls from 0.25 m to 0.10 m; under
  0.10 m the candidate is discarded, unless the robot is already nearer and the candidate does not go nearer still;
- **the reflex, looked ahead to:** a candidate the dispatch check would stop is discarded, so the cost does not choose
  what will be vetoed.

Six constants. `Planner.select` and its stages are not called: scoring, the clearance checks, the turn latches, the
terminal rules, the stopping projection, floor coverage, route-turn memory, the deadlock escape, the scripted backup
(`planning/selection.py`, 826 lines, and the stage half of `planning/planner.py`).

**2. What stays.** The forecaster (the working setup's, `go2_v2_walkers`: the reference's own, so the decision is the
only change; the control has no fitted motion decoder), the route and its waypoint (`Planner.route`, `objective`:
frontiers, look-arounds, close-up), the map, visual odometry, the mission, and the dispatch check as a reflex.

**3. Differences from P17's planner,** all forced by what a mission gives:
- the horizon is the forecaster's 0.8 s and the tapes are the lattice's constant commands, since that is what the
  model forecasts today;
- progress is read to the route's waypoint, not through a distance field: the robot does not know the layout;
- clearance is read against the returns at the frame: walkers stand still in the model (P17's `frozen_seen`).

**4. Smoke** (`configs/experiments/cost_decision.yaml`; 6 missions at once on the R9700): mazes 10-12, two episodes
each, in still mazes (`cost_smoke_still_c5`), then with one polite walker (`cost_smoke_obst1_c5`).
- **To go on:** no crash, no contact stop, and at least 4 of the 6 still missions make the round trip.
- Otherwise the piece stops there, and the record says what the failures were.

**5. Suites, only after the smoke** (the script stops itself under the stop rule: a crash or a contact stop in 5 of a
suite's first 20 missions):

| Suite | Cost | Hand reference, same sensor and physics | Bar |
|---|---|---|---|
| Still mazes (40) | `cost_still_c5` | `rsn_still_c5`, run here (P13 ran none) | within 3 of the reference |
| Polite walkers (80) | `cost_obst1_c5`, `cost_obst2_c5` | 65 of 80 | at least 62 |
| Four walkers (40) | `cost_obst4_c5` | 21 of 40 | at least 18 |

No contact stops in any suite. Reported beside round trips: timeouts, pose losses, the time of a round trip, and how
often every candidate was discarded.

**6. The smoke passed, and one defect was fixed before the suites** (10 November).

| | Round trips | Crashes | Contact stops |
|---|---|---|---|
| Still mazes (6) | 5 | 0 | 0 |
| One polite walker (6) | 5 | 0 | 0 |

- Round trips took 94-160 s. The hand reference's four clean round trips on the same six missions with a polite walker
  took 116-149 s; it also took 458 s on one and timed out on one.
- **The still failure (maze 12, episode 1): a reverse pulse.** Seven centimetres behind and beside the beacon, the cost
  chose a 100-ms reverse for 1,043 plans. The forecast credits it with a centimetre; the robot does not move.
  - Fixed at cb447c0, before any suite mission: a reverse pulse is not a candidate, and the turn towards the waypoint
    counts in full where it was weighted down within 0.3 m (five constants where there were six).
  - Counting the turn in full was tried first and is not enough: with a perfect forecast too, a centimetre back changes
    the bearing to a point 7 cm away more than a 100-ms turn does.
- **The polite failure (maze 11, episode 0):** the beacon was reached; on the way home the route was lost and the
  robot turned and backed in arcs round a waypoint 0.3 m beside it until the time ran out. Not changed. The hand
  reference needed 458 s on the same mission.
- The suites started at 08:05 on cb447c0. The two smoke missions that finished after the fix was committed had started
  on the code before it.

**7. The cost after three rounds of fixes** (10-11 November; the results are in STATUS P18). Items 1 and 2 above are
as set out before any mission; what the suites changed:
- **to go** is zero nowhere. At a waypoint that is not the mission's target the distance and the turn count however
  near it is (round 1). At the target the turn is the one that points the robot at the arrival disk, and the mission
  stops the robot inside it (round 3);
- **a look-around** counts the turn left and the distance the candidate ends from where it started (round 2);
- **floor not yet observed stays with the harness** (round 2; item 1 had removed floor coverage with the other
  stages). A candidate that would sweep it is discarded, the cost looks ahead to that as it does to the reflex, and
  the route is asked for a view of it; floor the route cannot show is not waited for (round 3);
- **a reverse pulse is not a candidate** (item 6).

Five constants: the two reference speeds and the three of the clearance term. What the hand harness still decides:
the route and its waypoint, the views (panorama, frontiers, coverage), the map, the pose, the mission, the dispatch
reflex, and that unobserved floor is looked at before it is walked on.

**Compute.** The smoke: 36 minutes. The suites: about 240 missions, 8-10 hours at 6 at once.

### P19. Evaluating a change sooner (approved 10 November)

**Why.** P18's first fix took a 7-hour suite to find and a 3-hour suite to test, and the result could not be read: on
the missions finished in both runs, about a third changed outcome, and the same code had never been run twice. Branch
`feature/faster-evaluation`, stacked on `feature/planner-in-missions`.

**1. Tiers, cheapest first.** A change goes up a tier only when it passes the one below.

| Tier | What | Time | Shows |
|---|---|---|---|
| 1 | Recorded decisions decided again (`go2nav/eval/replay.py`) | seconds | that a choice changes at the states missions passed through; one step, open loop |
| 2 | The mission harness on the kinematic world (not built; see 5) | minutes | the decision with the route and the map; not the forecast or odometry |
| 3 | A development set in Genesis: missions that fail and a sample that pass (item 4) | about 45 minutes | the real mission, where it matters |
| 4 | The full suites, once for a change that survives | hours | the bar |

**2. Built.**
- **Replay.** A mission with `--decision cost` saves `decision_inputs.npz`: everything `cost.select` was given at each
  plan. `python -m go2nav.eval.replay RUN...` decides them again with the code as it is and lists the choices that change.
- **Paired comparison and the bar's state** (`go2nav/eval/compare.py`): two cohorts mission by mission (gains, losses,
  the exact sign test), and whether a bar is secured, out of reach or open while a suite runs.

**3. The scatter: none. A mission repeats exactly.** `cost2r_obst1_c5` repeated `cost2_obst1_c5` on the same code (40
missions, one polite walker, 6 at once): the same 34 round trips and every outbound path the same length to the last
digit. What follows from it:
- every mission whose outcome changes between two versions was changed by the code, so gains and losses are counted,
  not tested;
- **a mission in which the replay changes no choice need not be run again:** it would be the same mission. A change
  is run only on the missions whose recorded decisions it alters, once those were recorded with their inputs;
- a suite's bar still stands for the whole set: 80 missions are a sample of mazes, though not of runs.

**4. The development set** (`dev_obst1_c5`, `dev_obst2_c5`; 24 missions, about an hour): the 18 polite-walker
missions that fail on the fixed code (9 with no route left on the map, 9 out of time), and 6 the fix mended, to see
they stay mended. Its first run is on the code as it is, to record the decisions' inputs.

**5. Not built: tier 2.** The controller's map is built from depth images, so the harness on the kinematic world needs
either depth images cast from the geometry or a map updated from the truth. The pose and map oracles exist
(`controllers/truth_oracles.py`); the size of the rest is not yet known.

**6. Tried and dropped: ending a mission early when the robot stands.** Failures take 57% of a suite's wall time, but
many of them keep moving, and some round trips stand for minutes first. On 241 missions of P18:

| Ended after standing within 0.15 m for | Simulated time saved | Round trips lost |
|---|---|---|
| 60 s | 22% | 10 of 177 |
| 120 s | 16% | 8 |
| 180 s | 12% | 4 |

It would change what a round trip is for little time, so it is not done.

### P20-P23. Back to the world model (approved 11 November)

**The question.** Can a model learned from observation predict what the walkers will do, their reaction to the robot
included, well enough that planning on it beats planning without it? P17 gives what that knowledge is worth to a
planner (walkers that do not yield, 6.4 s, 80 missions: frozen 47-49 round trips, their velocity 64, their reactions
69 and no contact stop). P16 gives what the models hold of it so far: nothing (a reaction slope of 0.03-0.07; no
contact foreseen beyond the present state). The decision in missions is P18's cost, merged on 11 November (still
mazes 40 of 40, polite walkers 64 of 80, four walkers 18 of 40); the planner is not worked on further.

| Piece | What | Passes when |
|---|---|---|
| P20 | A fast ring world: P17's kinematic world with the range ring and no rendering, the planner fed from the ring alone, and a corpus driven by commands that are not scripted from privileged state | set out below |
| P21 | The corrected model in the ring world, one change a run: no command history in the encoder; a token and a loss per sensor; next-scan prediction as an auxiliary with gradient; longer training rollouts | P17's planner on the model's rollouts makes at least 60 of 80 round trips with walkers that do not yield (6.4 s), with no more contact stops than the velocity row's 7; beside it P16's measures (reaction slope's interval above 0.5; contact skill at least half the gap; action share at most 0.25). Set out in full before its first run |
| P22 | (superseded 11 November) A learned end cost (a critic on time to go) in place of the hand distance field with walkers, then data collected by the model's own planner | only after P21 passes; set out then |
| P23 | (superseded 11 November) The winning design in Genesis, camera and ring, on the existing corpus; planned on through P18's cost | against P18's merged figures and, with walkers that do not yield, the hand reference's 7 of 80; set out then |

**Revised 11 November** (docs/REVIEW_2026-11-11.md, approved): P21 stopped after its first run, and the pieces after
it are P22-P25 below. The learned end cost moves to P25; the Genesis piece is P24.

- **Why the ring world first** (approved). A model in Genesis costs 15-25 GPU-hours and a suite 6 hours; P17 ran 49
  suites in under two hours on the CPU. The risk is that what holds for a ring-only model does not hold with the
  camera: P23 tests it.
- **Left out:** further planner work (P18's 27 route-cut failures and the third round's loss with four walkers stay
  undiagnosed); P16's advantage measure (unusable as built; round trips on the ladder take its place);
  `go2_3level_c`, not retrained.
- Each piece is its own branch and is merged before the next. The stop rule holds.

### P20. A fast ring world (approved 11 November; set out before any run)

Branch `feature/ring-world`. CPU only.

**1. The ring in the kinematic world.** `sim.kinematic.World.scan` casts `sim.range_sensor`'s 720 beams from the
mount at the robot's pose against the walls and the walkers, with the sensor's noise (1 cm) and range limits: the scan a
mission in Genesis records, without the body's tilt.

**2. Walkers from the ring** (`perception/ring_walkers.py`; engineered estimation, which the rule line allows). The
layout is known, as it is to P17's planner, so the range each beam would read with no walker is known. Returns
shorter than that by a margin are walkers; neighbouring ones are grouped and a circle of the walkers' radius is
fitted to each group. A tracker joins detections from frame to frame, keeps each track's velocity over its last half
second, and remembers a walker that goes out of sight where it was last seen until that place is seen empty. Nothing
privileged enters: the scan, the pose, the layout.

**3. The planner fed from the ring.** Two models for `planning.sampling` that take the tracker's walkers in place of
the world's: `ring_frozen` (where the tracker has them) and `ring_velocity` (carried on at the tracker's velocity). The
mission loop hands the model each frame's scan and pose (`observe`). This is the interface P21's learned model takes:
its predicted scans go through the same extraction.

**4. The corpus** (`data/ring_corpus.py`; out of tree). Episodes of 120 s in a new set of the validation mazes'
family (`configs/mazes/ring_train_v1.yaml`: 200 layouts, new seeds, the shipped sets excluded), 0 to 4 walkers, each
polite, not yielding or reactive. The robot walks to cells drawn at random under P17's planner at 1.6 s with
`ring_frozen`, and at one plan in four executes a random smooth tape instead (0.4 to 2 s), whatever it leads to: the
interventions. Per frame: the scan, the requested and executed commands, the pose; and, as labels for measures only,
the walkers' positions, velocities and whether each waits on the robot. First build 3,000 episodes (3.6 million
frames, about 5 GB).

**5. Passes when** (walkers that do not yield, 80 missions, 6.4 s, the `walkers` terminal distance, as P17's ladder):

| | Bar | P17's row beside it |
|---|---|---|
| `ring_frozen` | within 5 of `frozen_seen` | 49 round trips (9 contact stops) |
| `ring_velocity` | at least 60 of 80 | velocity, all walkers, privileged: 64 (7) |
| Speed | at least 1,000 missions an hour on 16 workers | P17: about 2,000 |

Reported beside them: the same two models on the polite suite (P17: 73 and 77), the tracker's position and velocity
errors against the truth, and the corpus's contents (frames with a walker in view, frames inside an intervention,
walkers waiting on the robot, contacts).
- If `ring_velocity` fails its bar the tracker is looked at once (its errors say where); if it still fails, the
  piece stops and the record says what the ring does not carry.

**Compute.** About 2 days of building; the gate's suites take minutes each; the corpus under an hour on 16 workers.

### P21. The corrected model in the ring world (approved 11 November; set out before any run)

Branch `feature/ring-model`. Data: P20's corpus (train 3.8 million frames, val 0.42 million).

**1. The model** (`models/ring_jepa.py`): LeWM's recipe on the range ring.
- **Encoder:** one scan a frame and nothing else: no command history, no pose. The 720 beams (log range and a validity
  flag) go through a circular 1-D convolution and a small transformer to 24 sector tokens of 15 degrees each, so a
  walker fills a token of its own rather than a share of one vector.
- **Predictor:** LeWM's action-conditioned causal transformer (AdaLN) over 0.3 s of history (4 frames of 24 tokens),
  conditioned at each step on that step's requested command, rolled out step by step.
- **Losses:** the next-latent error over a K-step rollout, SIGReg on every frame's tokens, and the scan decoded from
  every latent (encoded and predicted) against the true scan, with gradient into the latent (the next-scan auxiliary).

**2. How the planner uses it** (`planning.sampling`, a `ring_model` model). For each tape the model rolls out over the
horizon from the last 0.3 s of scans; the robot's pose along the tape is integrated as for every other model (the
kinematic robot moves as told). Each predicted scan is compared with what the walls alone would give at that pose,
and walkers are taken out by `perception.ring_walkers.detect`, the hand tracker's own code. The cost is unchanged.
No simulator label enters the decision. (Not taken: a readout trained on the walkers' true positions.)

**3. Runs,** one change each, all scored the same way:

| Run | Change |
|---|---|
| R0 | As above, trained on rollouts of K = 16 steps (1.6 s) |
| R1 | Rollouts of 64 steps (6.4 s) |
| R2 | The scan decoder with no gradient into the latent |
| R3 | One latent vector a frame in place of 24 sector tokens |
| R4 (only if R0 and R1 lose the walkers beyond about 2 s) | A predictor step of 0.4 s (the commands of 4 frames as one action), so 6.4 s is 16 steps: the one-level form of a hierarchy |

"A token and a loss per sensor" needs a second sensor; it moves to P23. A two-level H-JEPA is not planned: P17 says
the decision needs walkers predicted over 6.4 s with the walker-aware end cost (69 of 80), and a 25.6-s horizon adds
3; R4 tests the cheaper form first.

**4. Passes when** (walkers that do not yield, 80 missions, 6.4 s, the `walkers` terminal distance):
- at least 60 round trips, and no more than 10 contact stops (the ring tracker's on the same input; was 7, the
  privileged velocity row's, changed on approval 11 November).

Reported beside them, on val windows with a walker within 1.5 m of the robot (counterfactuals are exact in the
kinematic world: the episode is replayed to the window and the walkers are stepped under each tape):
- **the reaction:** the model's predicted difference in a walker's position between holding and backing away,
  regressed on the true difference, at 1.6, 3.2 and 6.4 s; P16's bar, the slope's 95% interval above 0.5;
- **contact foresight:** a contact within 0.8 s that is not one at t, read from the predicted scans' least clearance,
  against the present scan's (P16's rule: half the gap from that null to 1);
- the same suites with polite walkers, and the extraction's errors on predicted scans against the true walkers.

**Compute.** About 2-4 GPU-hours to train a run; a suite of 80 missions 20-30 minutes on the GPU.

**5. Outcome (11 November; STATUS P21).** R0 failed: 30 of 80 round trips with walkers that do not yield (50 contact
stops) and 44 of 80 with polite ones (36), against the ring tracker's 59-62 (7-12) and 78. Its predicted scans hold
34% of the walkers in sight 1.6 s ahead (the true scans 95%) and show about 11 walkers that are not there. The review
of 11 November stopped the ring-scan line; R1 to R4 were not run.

### P22. Object-level dynamics in the ring world (stage 1 of the review of 11 November; set out before any run)

**Why.** Whether a self-supervised predictor over objects learns how walkers move and react to the robot from
observation, and whether planning on it beats carrying them on at their velocity: the core question, with no
perception in the way, exact counterfactuals and a known ladder. Branch `feature/object-dynamics`. CPU, with the
GPU for training if it helps.

**1. Objects:** the ring tracker (`perception.ring_walkers`, as in missions) run over every episode of P20's corpus,
up to 6 tracks a frame. The tracker is engineered estimation from the scan, the pose and the layout; the walkers'
true states are never an input or a target.

**2. Tokens,** at steps of 0.4 s (four frames, the plan's period), in the robot's body frame at the step the
prediction starts from:
- an object token a track: its position, whether it is seen this frame or remembered, and the walls round it (the
  walls' distance on a 5 x 5 grid 0.25 m apart, aligned with the robot);
- a robot token: its displacement and turn over the last step (from the pose: odometry), and the walls round it (the
  walls' distance on a 7 x 7 grid 0.3 m apart, aligned with the robot: a lookup, so a rollout can recompute it at
  every predicted step, where casting the ring costs 1.5 ms a pose);
- a step's action: its four requested commands (12 values), by AdaLN-zero, as `models.lewm.ARPredictor`;
- 3 steps of history (0.8 s).

**3. The predictor** (`models/object_jepa.py`): a transformer over the history's tokens, block-causal over steps
(every token of a step sees every other: interactions), predicting each object's position at the next step. Trained
teacher-forced plus a 2-step rollout (Terver et al.: longer is worse in simulation), with C-JEPA's object masking: in
half the windows, one present object's history after its first step is replaced by a learned mask embedding added to
a projection of its first-step token, so its motion must be inferred from the others and the robot's actions. The
loss counts objects seen at the target step only. The targets are the tracker's, so nothing can collapse and no
anti-collapse term is needed (P23's slots get SIGReg).

**4. In the planner** (`planning.sampling`, an `objects:<path>` model): every tape rolled out 16 steps (6.4 s),
positions interpolated to the frames and put back into the world frame by the pose at the plan; the robot's own path
is the tape's, as for every other model.

**5. Measures, in order, under the stop rule** (labels only to choose strata and to score):
- (a) **Offline, val:** for walkers seen at the target step within 3 m, the median error of the predicted position
  under the recorded commands at 1.6, 3.2 and 6.4 s, against carrying the tracker's walkers on at its velocity.
  **Bar:** lower than that at 1.6 and 3.2 s, over all such walkers and over those waiting on the robot. If (a) fails,
  (b) and (c) are not run.
- (b) **The reaction, exact:** val windows with a walker within 1.5 m; the episode is replayed to the window and
  branched under two tapes (hold for 6.4 s; back away at 0.2 m/s for 2 s, then hold); the true difference in that
  walker's position between them against the model's predicted difference, at 1.6, 3.2 and 6.4 s. **Bar:** the
  slope's 95% interval (bootstrap over episodes) above 0.5 at 1.6 s. Carrying on at a velocity has slope 0.
- (c) **The planner:** walkers that do not yield, 80 missions, 6.4 s, the `walkers` terminal distance, on the four
  planner seeds the ring tracker was scored on (60, 60, 59, 62 round trips; 12, 11, 11, 7 contact stops). **Bar:** a
  mean of at least 60.25 round trips and at most 10 contact stops; the target is the scripts' row (66-69). Polite
  walkers reported beside it.

**6. Runs:** M0 as above; M1 without object masking (what the masking is worth).

**Compute.** Tracking the corpus about 10 minutes on 28 cores; training under an hour; a suite minutes.

**7. Revised 11 November** (docs/REVIEW_2026-11-11_second.md; approved). P22 is ego-conditioned trajectory prediction
on engineered tracks, not a JEPA: it is the ceiling for what object-level dynamics can give the planner.
- **Runs:** M2, the prediction as a correction to the object carried on at its velocity (the tracker's velocity in
  each token; the head starts at zero); M3, M2 with object masking; M4, M2 trained on six-step rollouts. M0 and M1
  predicted the whole displacement and lost to constant velocity at 1.6 s. Then a variant that weights the frames
  inside a random tape (Tang et al. 2022).
- **(a) restated:** no worse than the tracker's constant velocity at 1.6 s and at most half its error at 3.2 and
  6.4 s, over all scored walkers and over those waiting on the robot. The floor, measured: the best deterministic
  predictor errs 0.00, 0.00 and 0.18 m.
- **(b)** as set, now read for every run (ten minutes on the CPU), from a replay of the recorded requests.
- **(c) restated:** the primary suite is four walkers that do not yield (40 missions), on four planner seeds, where
  the room is (the tracker 13 round trips and 16 contact stops on seed 0, the true model 29 and 0). **Bar:** a mean at
  least 6 round trips above the tracker's and at most half its contact stops. The run best by (a) is scored.
- No model is trained on the CPU.

**8. Several futures in one pass** (approved 12 November, after STATUS P22 of that day: one predicted future gave
the planner no margin for what a walker hides, its pause timer and its kind, and a rollout of 16 passes a plan was
too slow for suites). `models/object_modes.py`: from the same history tokens (the walls round an object on a wider
grid) and a robot token for each of the tape's 16 steps, one transformer pass gives each object 6 futures over 6.4 s,
corrections to constant velocity, each with a probability; trained with the nearest-mode loss of trajectory
prediction (MTP, Cui et al. 2019), conditioned on the robot's plan as PiP (Song et al. 2020).
- **In the planner** (`modes:<path>`): clearance against every future of probability 0.1 or more (the 3 likeliest at
  most); the distance left at the end with each walker at its likeliest future. Two constants.
- **Runs:** N0 (6 futures); N1 (one future: what the single pass over the whole horizon is worth by itself).
- **Measures:** (a) and (b) on the likeliest future, the bars unchanged; reported beside them the nearest of the
  futures and the share of walkers some likely future covers (within 0.15 m). (c) as item 7: four walkers that do
  not yield, four seeds (the tracker: 13, 11, 14, 12 round trips; 16, 11, 16, 15 contact stops), a mean of at least
  6 round trips more and at most half the contact stops; the suite with 1-2 walkers and the reactive one beside it.

### P23. Self-supervised slots on the Go2's camera (stage 2; set out before any run)

**Why.** Whether objects can be found without labels from the Go2's moving camera, so that P24 can replace the ring
tracker's objects with learned ones. Branch `feature/camera-slots`. GPU, offline, in parallel with P22.

**1. Data:** corpus v2's primary-camera frames (224 x 168, 10 Hz): 600 `lewm_train` units and 100 `lewm_val` units
with at least one walker (about 600,000 frames), the splits sharing no layout.

**2. Features:** frozen DINOv2 ViT-S/14 (the weights already on this machine), 16 x 12 patch tokens of 384 a frame,
stored as float16 out of tree. Level 1 of a later hierarchy sits above it (the review's section 5).

**3. Slots,** VideoSAUR's recipe as C-JEPA trained its encoder (`models/slots.py`): patch features projected to 128;
Slot Attention with 2 iterations and 6 slots; each frame's slots started from the last frame's through one
transformer block, so a slot keeps its object; an MLP broadcast decoder whose per-slot masks rebuild the patch
features, plus VideoSAUR's temporal-similarity loss (weight 0.25), and SIGReg on the slot latents (for P24 and a later
hierarchy). Adam at 1e-4 with 2,000 steps of warm-up.

**4. A slot's position,** engineered from observations: the image columns its mask covers, their bearings through the
camera's intrinsics (`perception.cameras`), and the ring's nearest return over those bearings (corpus v2's
backfilled scans), to a point in the body frame.

**5. Measures** (labels only for scoring: the walkers' true positions, projected through the camera, and
`mover_probe.in_view`):
- **binding:** of walkers in view, the share for which one slot's mask covers at least half the walker's image
  columns with a column IoU of at least 0.5;
- **position:** that slot's position against the walker's true one;
- both while the robot turns (above 0.3 rad/s) and otherwise.
- **Bar:** on val, at least 90% of the walkers in view bound and at least 90% of those within 0.15 m; while turning,
  no more than 10 points below.

**6. Beside it, not gating:** the baseline the August review called mandatory, a DINO-WM-style predictor over every
patch on the same features (Terver et al.'s settings: depth 6, AdaLN, 3 frames, a 2-step loss, the corpus's
commands), scored on P16's measures with their existing labels.

**Compute.** Features about 1-2 GPU-hours; the slot model measured at its smoke (estimate 6-10 hours); the patch
baseline 4-8 hours.

**7. Revised 11 November** (the second review; approved). The slot model is to be a port of the official VideoSAUR
code (martius-lab/videosaur, MIT), as this repository's LeWM is of its original, in place of the version written from
memory; SlotContrast's loss is the first variant if slots do not keep their walker over time. Training is on the GPU
only: the trainer's illegal memory accesses on this ROCm build are to be solved there (alone on the card first; the
same steps run clean on the CPU, so it is not the code's indexing). The features took 6 minutes, not 1-2 hours.

**10. A memory of each walker** (approved 13 November, after item 9 failed its bar: the agreed next step, a model
that can infer what it cannot see). Measured first, in 927 stand-offs under a hold tape (median metres moved at
1.6 / 3.2 s): a polite walker that has waited 2-5 s truly moves 0.20 / 0.53 m (it gives up after 3 s and turns back),
and every model predicts 0.01-0.05; a walker that does not yield truly stays, and every model has it stay (0.01-0.04).
So the missing memory is how long a walker has been held up; and the contacts with walkers that do not yield come from
the tapes the planner chooses, not from the hold tape.
- **The memory** (`perception.ring_walkers.Memory`, engineered from the tracker and the robot's pose): per slot, how
  long its track has lasted, stood still and been within 1.5 m of the robot, and how far it walked in the last 10 s.
- **Run N3:** N0 with the memory in each object token.
- **Measures:** the stand-off table above (the polite rows are what the memory is for); (a) and (b) as before; and the
  planner (expected cost, item 9) on four walkers that do not yield (seeds 0-3), and on polite, 1-2 not yielding and
  reactive walkers (seed 0). Same bars as item 9.
- **Then, if contacts with walkers that do not yield remain:** a measure of how often, among the planner's tapes, one
  has the model clear a blocked walker that truly stays (the planner selects that error), before any fix is chosen.

**11. Branched windows** (approved 13 November, after item 10 failed its bars; STATUS P22 of that day). The memory
changed nothing, and the reason was found: under the recorded tape the model gives a polite walker held up 2-5 s
nearly the true chance of moving on (0.31 against 0.66 at 1.6 s; 0.73 against 0.88 at 3.2 s), under a hold next to
none (0.02 against 0.63). It learnt that a walker moves when the robot does: three plans in four of the corpus come
from a planner that sees the walkers, so their motions are correlated whichever causes which (Tang et al. 2022).
- **The data** (`data/branches.py`): at each frame of the corpus at which a walker in sight is within 1.5 m (at most
  one a second; 123,000 points in train), the world replayed exactly and the tracker with it, then six random tapes
  of 6.4 s from the same state with the same walkers' dice (one in five a hold), the tracker run on each. About
  740,000 train branches; CPU, about 5 hours on 26 cores; about 10 GB on the GPU when loaded.
- **The measure first** (item 10's last bullet, `eval/tape_optimism.py`): in the suite with four walkers that do not
  yield, at plans where a walker is held up by the robot, each tape's chance of contact as the expected cost reads it,
  against the truth from an exact copy of the world; whether the chosen tape truly comes within the floor while the
  model gave it under 0.1. For N3, the tracker and the true model, then for N4.
- **Run N4:** N3 with half of each batch branched windows, from the first 2,250 train episodes (the build still
  running); with the whole build if it helps.
- **Measures and bars:** as items 9 and 10; and the stand-off tables under the hold and the recorded tapes, where N4
  should give the polite walker held up 2-5 s a chance of moving on near the truth under both.
- On a real robot the counterpart is exploration whose commands do not depend on the walkers; branching from one
  state is what the simulator adds, to tell the two apart sooner.

**12. The decision rule** (approved 13 November, after N4 failed item 11's bars). Whether the planner can use a model
of several futures at all: the true future beside false ones (`planning.mixture`, `mix:<parts>`); then the usual rule
in expectation over the futures, worked out (`Planner.expected_costs`, `GO2NAV_EXACT`; drawn futures beside it,
`GO2NAV_SCENARIOS`), a way out for a tape already under the floor (`GO2NAV_RECOVER`) and a walker contact's own price
(`GO2NAV_WALKER_PRICE`). **Outcome:** with the price at 300 s, chosen on seed 0 with realistic errors (3,000 s: 11
round trips; 1,000 s: 10; 300 s: 26; 100 s: 16), on four walkers that do not yield, seeds 0-3: perfect predictions
29.25 round trips and no contact stops; realistic errors 21.5 and none (26 on seed 0, 19-21 on the others: the price
favoured the seed it was chosen on); N4 6.0 and 8.0.

**13. Contact calibration and N5** (approved 13 November). Models of one future go through the same rule (the ring
tracker: 12.5 to 16.25 round trips, 14.5 to 8.25 contact stops). `eval.contact_calibration`: at the planner's own
plans near walkers, the model's chance of a contact against exact replays of every kept tape, and each wrong choice by
cause and by cost term. Windows branched from the states N4's planner reaches under its own tapes
(`data.planner_branches`) and N5, N4 fine-tuned on them (`configs/object/n5.yaml`). Bars (approved): fewer false alarms
and misses, and above 16.25 round trips with at most 8.25 contact stops. **Outcome:** N5 6.75 round trips and 7.0
contact stops. Misses fell (the chosen tape truly comes within the floor at 23% of probed plans, N4 29%), false alarms
did not (12%, N4 10%). Fails.

**14. Freeze, M5 and a bank of decisions** (approved 14 November; docs/REVIEW_2026-11-14.md). Since 12 November every
model has failed (c) in the same loop: a new probe, a patch to the data or the rule, a retrain. Three steps, then a
learned value as the next piece whatever they show.
- **The several-futures line stops** (N0-N5); N4 stays its reference. **The rule is frozen** as it stands:
  `GO2NAV_EXACT=1`, `GO2NAV_RECOVER=1`, `GO2NAV_WALKER_PRICE=300`, `GO2NAV_W_STILL=0`. No switch is added or tuned.
  Its decision-path constants (`planning.sampling`), counted: the cost 11 (P17's 9, seven named and two written inline,
  the late breach's discount and the cap on an unreachable distance; and the rule's walker price and the way out's
  5-mm margin); the proposals about 28 (22 named, 6 inline), unchanged since P17. Five development switches stay off
  and go at the merge: `CONTACT_CAP`, `FLOOR_EXEMPT`, `SCENARIOS`, `STILL_FRAMES` and the priced rule's `CONTACT_S`.
- **M5 under the frozen rule.** M5 is the one-future correction to constant velocity that passes (a) (0.033, 0.101,
  0.325 m) and has never run in a mission. Four walkers that do not yield, seeds 0-3; and 1-2 walkers not yielding,
  polite and reactive, seed 0, beside the tracker and the true model under the same rule. GPU inference, at most 6
  mission workers. **Bar (c), as item 7:** a mean of at least 22.25 round trips (the tracker's 16.25 plus 6) and at
  most 4.1 contact stops (half its 8.25). Read beside it: the parity line (above 16.25 round trips, at most 8.25 contact
  stops) and, on the other suites, within 3 round trips of the tracker with no more contact stops.
- **The decision bank** (`eval.decision_bank`): planning moments fixed once, the same for every model. From the
  tracker's and the true model's missions under the frozen rule (four walkers that do not yield; 1-2 walkers of each
  kind; seed 0), at plans with a walker within 3 m, up to 4 a mission, evenly spaced; at each, the plan's tapes and
  each tape's cost under the truth (an exact replay with the walkers' dice). A model is scored by replaying the
  mission's recorded requests, so it sees the history it would have seen there, costing the same tapes and taking the
  cheapest: its regret under the truth, its wrong choices by cause (as `eval.contact_calibration`), the share of chosen
  tapes truly within the floor, and its contact chance's AUC and Brier score. Checks: the true model and the tracker
  repeat their own missions' choices, and the true model's regret is near nothing (its walkers step at 100 ms, the
  world's at 2 ms). **Validated before it is used to choose:** on the models with
  missions (perfect predictions, realistic errors, `dice:8`, the tracker, M5, N4, N5), its order by mean regret against
  their round trips on four walkers that do not yield.
- **Next, whatever these show:** a learned value of the state (a critic on the cost to go) in place of the hand terms
  beyond a short horizon; set out after them.
- **Outcome** (STATUS P22 item 14).
  - M5 makes 16.75 round trips and 0.5 contact stops over seeds 0-3, so it fails (c). It is above the parity line,
    and within it on the other suites.
  - The honest oracle makes 16.0 and 0.5, so (c) cannot be reached by prediction under this rule.
  - The bank repeats its sources exactly. It orders the models as their contact stops (Spearman 0.98), not their round
    trips (0.68), so the validation fails as set: it ranks contact risk, not missions.
  - The five switches are gone (a model of several futures is always costed in expectation, worked out). Nothing
    changed under the frozen rule.

### P22b. A learned value of the state (approved 14 November, after P22 item 14; set out before any run)

**Why.**
- Under the frozen rule (P22 item 14), M5 makes 16.75 round trips with four walkers that do not yield. The honest
  oracle, which knows the walkers' rules and hidden state but not their dice, makes 16.0. Better prediction cannot
  raise it.
- Perfect foresight times out in 11 of seed 0's 40 missions, and in each the robot ends boxed in by walkers that never
  turn back (STATUS, P22b's reason). Planned 12.8 or 25.6 s ahead, it avoids 4-5 of those traps and walks into 5-6
  others (28 round trips either way). That floor is not a matter of look-ahead.
- M5 and the honest oracle time out twice as often (22.75 and 23.5 of 40, against 10.75), in the same kind of trap.
  - They give way more (the bank's progress regret), and a walker that never turns back does not reward waiting.
  - That cost builds up over many plans. No 6.4 s plan sees it, and no model predicts walkers 12-25 s ahead.
- What a state is worth over the rest of the mission can instead be learned from the robot's own missions: a value,
  or critic, as TD-MPC2's terminal value and the critic of LeCun's architecture. It is P26's learned end cost brought
  forward, in the ring world.

Branch `feature/learned-value`. The CPU for the data; the GPU for training and for M5's missions.

**1. What it predicts:** a state's cost to go on the current leg of the round trip, in the rule's seconds.
- It is the time until the leg's target is reached.
- If the mission fails first (a contact stop, or the time limit), it is the time until then plus the frozen rule's
  walker price (300 s). A failure is priced as a walker contact already is; nothing new is priced.

**2. Its input** is the state at a plan's cut point:
- the robot where the plan leaves it;
- the walkers where the model predicts them, with their velocities, and each walker's memory from the tracker (P22
  item 10).

It is drawn as a window 8 m square round the robot, aligned with it, at 0.125 m, with these layers:
- the walls;
- the distance to the target through the walls;
- each walker, as a disc carrying its velocity and memory;
- the robot's outline.

It is engineered from the layout, the pose and the tracker, as M5's tokens are; the walkers' true states are never an
input.

**3. The model** (`models/value.py`) is a small convolutional network giving one number.
- That number is a correction to the frozen rule's distance term: the distance left over `V_REF`, and a sealed way's
  `SEALED_S`.
- The head starts at zero, so an untrained value is the frozen rule.
- It is trained on the GPU, with a squared-error loss, so that it learns the expected cost to go, as the planner's
  other terms are expectations. Changed 14 November before any training (approved): the Huber loss first set out
  learns the typical outcome, and would value a state with a 20% chance of ending trapped as if it always succeeded.

**4. In the planner** (`Planner(value=...)`, `--value` in the suites):
- The model prices the first 3.2 s of each plan (time, clearance and a breach, worked out as in the frozen rule).
  That is where M5 errs 0.10 m.
- The value prices the rest from the cut point, in place of the distance term.
- Nothing else in the rule changes.

**5. The data** (`data/value_missions.py`):
- Missions on the ring corpus's training layouts (`lewm_sets_v1` 0-1,199, tree mazes of 20 cells; validation
  1,200-1,299), never the evaluation mazes. Each has 1-4 walkers of one kind.
- The planner is the ring tracker under the frozen rule (0.03 s a plan on one core). At one plan in ten it takes a
  random kept tape instead, so that the data also hold states the planner would not choose. A kept tape is one the
  planner predicts clear of the walls and the walkers.
  - Rebuilt 14 November. The first build kept tapes clear of the walls alone, and its random tapes made its failures:
    85% of its walker contacts came within three plans of one (by chance 27%), and it had 1 timeout in 4,500
    missions, as random tapes turned the traps into contacts.
- At every plan the state is kept, with the cost to go the mission then realised. About 5,000 missions, stored
  compactly; the windows are drawn on the GPU in training.
- Then one round of the value's own: missions with the tracker and V0 at 3.2 s, and V1 trained on both rounds.

**6. Measures, in order, under the stop rule:**
- (a) **Offline, validation layouts:** the mean squared error of the cost to go, against that of the frozen rule's
  distance term, over all moments and over those with a walker within 3 m. **Bar:** at most half its mean squared error
  in both. The medians are reported beside it.
  - Changed 14 November before any training (approved). The bar first set out compared medians. Most moments are on
    clear paths, where the distance term is already within about 3 s, so a median can neither see the rare failures
    the value is for nor tell the expected cost from the typical one.
- (b) **The traps:** the 11 timeouts of perfect foresight above, replayed (`eval.deadlocks`). **Bar:** once the robot
  is boxed in, a cost to go above the failure price (300 s) in at least 9 of 11. Read beside it: the value 5 s before
  each stand-off began.
- (c) **Missions:** M5 with the better value by (a), four walkers that do not yield, seeds 0-3.
  - **Bar, as item 7:** a mean of at least 22.25 round trips and at most 4.1 contact stops.
  - With 1-2 walkers (not yielding, polite and reactive; seed 0): within 3 round trips of M5 under the frozen rule,
    with no more contact stops.
  - **Read beside it,** seed 0: M5 at 3.2 s with the distance term (the shorter horizon alone); the tracker, perfect
    foresight and the honest oracle with the value; perfect foresight planned 25.6 s ahead (the horizon's ceiling).

**7. Runs:**
- V0 (the tracker's missions) and V1 (with its own round). M5 is used only in (c).
- **The risk:** the data come from the tracker's planner, which bumps into walkers more and waits less than M5's. If (c)
  shows the value mis-pricing M5's states, the fallback is one round of M5's own missions on the GPU (about 90 an hour),
  overnight.

**Compute.**
- The data: about 5,000 missions, 1-2 hours on 26 cores; the second round the same.
- Training: under an hour each on the GPU.
- (c): about 3 hours of GPU missions (6 workers).

**8. Revised 14 November (approved), after V0 (STATUS P22b).**
- **What happened:** V0 passed (a) and (b), and in the loop it broke the planner. With V0 at 3.2 s the tracker's
  planner timed out in 62 of 200 missions, against 11 at 3.2 s without it.
  - V0 changed the choice at 95-99% of plans. Its corrections spread 52-59 s across the candidate tapes, against 6-7 s
    for the rest of the cost.
  - With no walker in view it rated holding still about 25 s cheaper than heading for the target.
- **Why:** it was trained to be right on average over the states the planner visited. The planner uses only the
  difference between the states two tapes lead to, and nothing in its data or bars tested that.
- **Branches** (`data/value_branches.py`). Moments are taken from round 0's missions, two a mission: one with a walker
  within 3 m and one at random.
  - At each, the world is copied exactly (the walkers' dice included).
  - 6 of the planner's candidate tapes are run there: the rule's choice, the hold, the plain way to the target, and
    random tapes predicted clear.
  - Each is run for 3.2 s, then the frozen rule's own planner continues, without exploring, until the leg's target is
    reached or the mission fails.
  - Kept per tape: the state at the cut as it truly was (for training) and as the planner predicted it (for the
    measure), the frozen rule's cost of the tape, and the cost to go realised from the cut and from the moment.
  - 2,000 training missions (24,000 branches) and 300 validation missions.
  - The value so learnt is the frozen rule's own cost to go after the cut, so choosing tapes by it is one step of
    improving on that rule.
- **Training:** three terms, weighted equally, in the same units:
  - the branches' realised costs from their cuts;
  - round 0's realised costs (as before);
  - consistency along round 0's missions: a moment's value is the seconds to the next plan plus the next moment's value
    (that value held fixed), and the last moment of a leg takes its realised cost.
- **Measures, in order** (each a bar; (c) runs only if all pass):
  - **(a′) Ranking, the new bar:** at the validation branches' moments, the planner's choice among the 6 tapes, by its
    3.2 s cost plus the value at each tape's predicted cut, scored by the chosen tape's realised cost less the best
    tape's (regret). **Bar:** a mean regret at most half the frozen rule's at the same cut. Read beside it: the rank
    correlation, and how often the value holds where the rule does not.
  - (a) and (b) as before.
  - (c) as before.
- **Runs:** V2. V0's round-1 data are not used: the costs they realised are V0's planner's, not the frozen rule's.
- **Compute:** the branches about 4-5 hours on 26 cores; training and measures about an hour.
- **Outcome** (STATUS P22b item 8, 15 November).
  - V2 fails (a′): its regret is 0.99 of the frozen rule's. It passes (a) and (b), and (c) was not run.
  - The noise floor (`eval.value_noise`, approved 15 November): even a chooser that knows each tape's expected cost,
    from the true state, cuts the rule's regret by only 42%. So no value could have met the bar, and V2 takes none of
    that 42%.
  - **P22b closes as a measured negative** (approved 15 November). A value learnt from the robot's own missions, on
    and off its planner's choices, chooses no better than the frozen rule at a 3.2 s cut. The planner's value hook
    stays for P26's learned end cost.
  - Next: P24.

### P24. M5 in Genesis (proposed 15 November, after P22b; set out before any run)

**Why.** M5 predicts walkers better than constant velocity in the ring world (P22 (a): 0.033, 0.101 and 0.325 m
against 0.054, 0.272 and 0.776). In missions it keeps the tracker's round trips with a sixteenth of its contact stops
(P22 item 14). P24 asks whether that carries into Genesis, the simulator with the Go2's own gait, cameras and built
map, where P18's figures stand (still mazes 40 of 40, polite walkers 64 of 80, four walkers 18 of 40). On this
branch, `feature/learned-value` (the user's decision, 15 November).

**Stage 1, offline: do the dynamics transfer?**
- **Data:** corpus v2's 400 validation units with ring scans (`go2nav_lewm_v2_range`, cast in Genesis by
  `data.range_backfill` from the recorded poses and walkers).
  - They run on the same layouts as the ring corpus (`lewm_sets_v1` 1,200-1,299), at 10 Hz, 90 s each.
  - 347 have walkers (278 polite, 69 that do not yield); 4 kinds of unit (explore, free, mission, transfer).
  - The Genesis robot walks on its own gait under commands from other controllers.
- **An adapter** (`data.genesis_units`) writes each unit in the ring corpus's format:
  - the scans (0 where a beam has no return);
  - the pose as x, y and yaw from the base's quaternion;
  - each frame's request (constant within a frame);
  - the walkers' true positions, whether each is waiting on the robot, and whether it is in the sensor's line of
    sight (from the layout, as the ring corpus does).
  - These labels are only for choosing what is scored and scoring it.
- **The measure:** P22's (a), `eval.object_measures offline` unchanged on the adapted units, run as the planner runs it:
  the ring tracker over the scans with the recorded pose and the layout, M5 under the recorded tape.
- **Bar, as P22's (a) restated:** no worse than the tracker's constant velocity at 1.6 s, and at most half its
  error at 3.2 and 6.4 s, over all scored walkers and over those waiting on the robot. Read beside it, by kind of unit
  and of walker.
- (b), the reaction, needs exact Genesis replays branched under two tapes, and is not run here.
- **Compute:** minutes of CPU.

**Stage 2, missions, only if stage 1 passes; set out in full after it** (its choices depend on what stage 1 shows).
In Genesis today, P18's cost chooses among 25 fixed commands over the forecaster's 0.8 s, with walkers standing
still. Stage 2 puts in P17's planner under the frozen rule, with M5 for the walkers. The choices to settle:
- **the robot's path under a tape:** the kinematic model of the ring world, against the fitted command-history model
  (C1), measured on recorded Genesis poses first;
- **progress:** a distance field over the built map's seen floor to the route's waypoint, since the robot does not
  know the layout;
- **the walkers:** the ring tracker on Genesis's range scans, with the walls' distance from the built map, so that M5
  sees what it was trained on, against the harness's own tracks;
- **M5's wall inputs:** from the built map.

The suites would be P18's (still mazes 40, polite walkers 80, four walkers 40), 6 missions at once, with walkers that do
not yield beside them (the hand reference 7 of 80). Bars to be set with the design.

**Stage 1's outcome (STATUS P24 stage 1).** M5 passes over all walkers. It fails for walkers waiting on the robot at
3.2 and 6.4 s (0.74 and 0.69 of constant velocity's error), though it is better than constant velocity there too.
**Stage 2 is set out anyway, by an explicit override** (approved 15 November): M5 is never worse than constant velocity
in Genesis, and the shortfall is in one stratum. The risk: that stratum is the stand-offs, which decide missions.

**Stage 2, set out in full (15 November).**
- **2a, the robot's path, offline, before any mission.**
  - On corpus v2's validation units: the kinematic model's path (`planning.sampling.integrate`, from the recorded
    pose and executed command) under the recorded requests, against the true path.
  - Measured: the median position error at 1.6, 3.2 and 6.4 s, and the heading's.
  - **Rule, set now:** the kinematic model is used if its median error at 3.2 s is at most M5's walker error there
    (0.074 m), so the robot's own path is no less certain than the walkers'. Otherwise the stage stops to choose a
    robot model (the fitted command-history model, C1's, is the alternative).
- **2b, the integration** (`decision='tapes'` in `controllers.controller`; nothing else in the controller changes):
  - **The map as a layout** (`perception.map_geometry`): walls are the map's occupied cells never seen as floor (a
    walker stands on floor once seen free, as `perception.tracks` already reasons). The adapter gives their distance
    (a distance transform), line of sight, and the map's bounds. There are no maze cells, so no walk-to-a-cell tapes.
  - **The planner:** P17's sampling planner under the frozen rule, 6.4 s, replanning every 0.4 s at each map update
    (the controller's own cadence).
    - Its target is the route's waypoint (`Planner.objective`: frontiers, views and the mission's target, as today),
      through the map's walls.
    - The hand harness's rule stays: a tape must not sweep floor not yet seen (`planning.selection
      .footprint_extension`), as a discard.
  - **The walkers:** the ring tracker (`perception.ring_walkers`) on the frame's range scan, with the adapter's walls,
    and M5 on its tracks (`objects:`, on the GPU), M5's walls likewise.
  - **Dispatch:** the chosen tape's first 0.4 s, each 100-ms request held for its five 50-Hz ticks, through the
    dispatch check (the reflex) unchanged.
  - **What stays:** the route and its views, the map, visual odometry, the mission, the reflex.
- **2c, smoke,** as P18's: mazes 10-12, two episodes each, in still mazes and then with one polite walker.
  - **To go on:** no crash, no contact stop, and at least 4 of the 6 still missions make the round trip.
  - Otherwise the stage stops and the record says what failed.
- **2d, suites** (6 at once on the R9700, under the stop rule). Beside M5, the same planner with constant velocity
  (`ring_velocity`, the same tracker) isolates what M5 adds.

| Suite | M5 | Constant velocity | P18 | Bar (M5) |
|---|---|---|---|---|
| Still mazes (40) | yes | | 40 | at least 37 |
| Polite walkers, 1-2 (80) | yes | | 64 | at least 62 |
| Four polite walkers (40) | yes | yes | 18 | at least 18 |
| Walkers that do not yield (80) | yes | yes | the hand reference 7 | above 7 |

  - No contact stops in still mazes.
  - **M5's own bar,** on the four-walker and not-yielding suites: at most half the contact stops of constant velocity
    in the same planner, with round trips within 3 of its.
  - Reported beside them: timeouts, pose losses, the time of a round trip, and how often every tape was discarded.
- **Compute:** 2a minutes; 2b about a day of building, with unit tests and a replay check; 2c under an hour; 2d about
  360 missions, 12-15 hours at 6 at once.
- **After the smoke (approved 15 November): the end of a route is P18's cost's.**
  - The smoke's failures were at the end of a route: the last 2 cm of an arrival, where the Go2 does not execute
    closing commands under 0.1 m/s or reverse pulses, and a frontier waypoint the robot held beside.
  - A first fix (a 0.10 m/s floor on the approach and 100-ms terminal pulses) made it 4 of 6 (STATUS).
  - P18's cost needed three rounds of fixes for exactly these, so a waypoint within 0.4 m (P17's own approach
    radius), the terminal approach and a look around now go to it (`planning.genesis_tapes.travelling`).
  - The tapes, with M5, travel between waypoints, where walkers are met.
  - Both smokes run again before any suite, with the same rule to go on.
  - **Corrected (approved 15 November).** The harness's waypoint is a look-ahead point: under 0.4 m away at every plan
    of the smoke (median 0.36 m), so that rule handed nearly every plan to P18's cost. It made both smokes 6 of 6 on
    P18's cost, with 0-7 tape plans in about 300 a mission.
  - The tapes now aim at the end of the route (the mission's goal or a frontier, a median 1.23 m away), and the end of
    a route is within 0.4 m of it (13% of the smoke's plans).

**Closed 15 November (approved; docs/REVIEW_2026-11-15.md).** Stage 2 stops after four smoke rounds and before any
suite. Each round fitted P17's planner to the harness, and none measured M5.
- **P24 closes on two results.** Stage 1: M5's dynamics carry into Genesis (its waiting stratum fails its bar).
  Stage 2a: the kinematic model follows the Go2.
- `decision='tapes'` stays in the code, tested and used by no configuration of record.
- Not run: stage 1's (b) and 2d's suites.
- **The harness's contract, for any later planner in Genesis:**
  - the route's waypoint is a look-ahead point under 0.4 m away;
  - the reflex sweeps a 0.45-m disk before each dispatch;
  - the Go2 does not execute closing commands under 0.1 m/s or reverse pulses;
  - an arrival is a 2-cm disk held for 10 quiet intervals;
  - P18's cost meets these through its look-ahead to the reflex and its terminal approach.

### P24-P26 (revised 11 November by the second review; each set out when its turn comes)

- **P24** is set out above, and closed.
- **P25** (the second world) and **P26's first part** (slots in place of the tracker) are set out below, on 15 November
  (docs/REVIEW_2026-11-15.md, steps 2 and 3).
- **P26 after its first part:**
  - whether adapting the encoder improves the dynamics without losing the pretrained geometry;
  - a learned end cost;
  - held-out families;
  - the H-JEPA decision (docs/REVIEW_2026-11-11.md section 5).

### P25. A second world: bouncing balls (set out 15 November, before any run)

**Closed 16 November** (STATUS; docs/HANDOFF_2026-11-16.md): its toy had no interaction and its rebuild check failed. P26's
first part below is deferred. P27 (below, after P26) takes their place.

**Why.** Zhu et al. (arXiv 2609.04264) found that LeWM, trained from scratch with one [CLS] vector, fails in
bouncing-ball worlds:
- It plans 0-3%. Adding supervised targets in training (the balls' boxes, through a Fourier head) gives 13-92%.
- Their probes show what it loses. The ball the agent controls is lost (Pearson r 0.16 with one other ball, 0.42 with
  six). The balls that move on their own are kept with one and three (0.997, 0.914), and everything is lost with six
  (0.23).
- The object recipe (slots, and a predictor over them as in C-JEPA) is meant to keep every object without labels.

That is the JEPA claim on a task with a known answer, away from Genesis and its harness. Their figures are a
reference, not a like-for-like comparison. Branch `feature/second-world`, from main.

**1. The world** (`sim.balls`), rebuilt from the paper. What the paper leaves out is chosen here:
- **Frames:** 64 x 64 RGB on a black ground. A red ball the agent moves, and n = 1, 3 or 6 white balls that move on
  their own. Radius 3 px.
- **Actions:** an action is the red ball's displacement for one step (dx, dy) in pixels, its norm clipped to 3 (the
  paper's clip). The red ball stops at the walls.
- **White balls:** each starts at 1-3 px a step in a random direction and bounces elastically off the walls. They pass
  through each other and through the red ball; the paper describes no contact between balls.
- One step a frame (no frameskip, as the paper).
- **Data, per n:**
  - 1,000 episodes of 100 steps (100,000 frames; the paper's "100k training samples").
  - The red ball takes random actions held 1-5 steps (direction uniform, norm uniform in 0-3).
  - 100 validation episodes.
  - Positions, velocities and boxes are kept, for scoring and for the supervised reference only.
- **Tasks,** as the paper:
  - The start is a validation frame, and the goal is the frame H steps later in the same episode (H = 4, 6, 8).
  - There is no replanning.
  - **Success:** the red ball ends within 1 px of its position in the goal frame.
  - 5 draws of 200 tasks per n and H. Reported beside it: success without a collision (centres within 2r at any step).
- **The planner,** as the paper:
  - CEM: 100 action sequences, 10 elites, 20 iterations, initial deviation 2.0, norms clipped to 3.0.
  - **The cost:** the squared distance between the predicted state at H and the goal frame's.
  - For slots: predicted slots are matched to the goal's by Hungarian matching on latent distance, as C-JEPA does.
  - **The ceiling:** the same CEM on the true simulator.

**2. Models,** one per n, as the paper:
- **L0, LeWM as ported here** (`models.lewm`), at the paper's n-ball sizes.
  - Encoder: patch 8, width 64, 4 blocks of 4 heads, MLP 256, [CLS] to 128.
  - Predictor: over 3 frames, 4 blocks of 4 heads, MLP 256. Its width is 128, since the port has no input
    projection; the paper's is 64.
  - SIGReg weight 0.09. Frames in [-1, 1]. 200 epochs at batch 64.
- **L1, the supervised reference:** L0 with the paper's Fourier head.
  - Each ball's box goes through cos and sin of 9 random frequencies, summed over the balls.
  - A 128-64-18 MLP reads it from the encoded and the predicted states, with weight 0.1.
  - It is used in training only.
- **O1, the object recipe, self-supervised:**
  - **Slots:** Slot Attention on the frames themselves, in SAVi's form, which C-JEPA also used. A small CNN at full
    resolution; slots carried from frame to frame (P23's `models.slots`); a broadcast decoder that rebuilds the frame;
    n + 2 slots.
  - **Why not DINOv2:** on 64 x 64 flat discs, frozen DINOv2's 14-px patches each span a whole ball.
  - **The predictor:** C-JEPA's, written from its paper's appendix. Its repository (`galilai-group/cjepa`) carries no
    licence, so its code is read but not ported. A masked transformer over 3 frames' slots with the action as a
    separate input; 0-2 objects masked through the history; the loss is on the masked and the future slots.
  - The slots are trained first and then frozen, as in C-JEPA.

**3. Measures** (labels for scoring only):
- **(a) Planning success** at H = 4, 6 and 8, for n = 1, 3 and 6.
- **(b) Linear probes** (ridge on training frames, Pearson r on validation, as the paper's Table 10):
  - the red ball's and the white balls' positions from the encoded state (for slots, each ball from its matched slot);
  - the white balls' positions 4 steps ahead, from the predicted state: their futures, our addition.
- **O1's binding,** reported: the share of balls whose best slot mask covers their disc with an IoU of at least 0.5.

**4. Bars** (set before any run):
- **The rebuild,** read before the claim:
  - L0 shows the laziness: under 10% at H = 4 with n = 3, and a red-ball probe under 0.5.
  - L1 reaches at least 50% there.
  - If either fails, this world differs from theirs in what matters. The claim is not read against it until the
    difference is found, and it is reported to you.
- **The claim, O1 at H = 4:**
  - success at least L1's less 10 points at every n, and at least L0's plus 30 points;
  - with n = 3, the red and white balls' probes at least 0.9, and the white balls 4 steps ahead at least 0.8.
- **Seeds:** one training seed per model and n, and two more at n = 3 for the spread. Under the stop rule.

**5. Compute,** on the R9700:
- data: minutes, on the CPU;
- L0 and L1: about 1-3 hours a run (6 runs, and 4 more for seeds);
- slots: 2-4 hours per n; the predictor about an hour per n;
- planning: under an hour in all;
- in all, about 30 GPU-hours.

Before that, a day or two of building: the world, the trainer, the Fourier head, the SAVi slots and the C-JEPA port,
CEM, the probes, and tests.

### P26, first part. Learned objects in place of the ring tracker, in Genesis, offline (set out 15 November, before any run)

**Why.** Stage 1 of P24 showed M5's dynamics carry into Genesis on the ring tracker's objects, which are engineered.
P23's slots, learned from the camera without labels, bind 85% of the walkers in view. Whether learned objects can
feed the learned dynamics in place of the tracker is the open half of the object recipe in Genesis. There is no planner
in this part. Branch `feature/genesis-slots`, after `feature/learned-value` (stage 1's adapter) and
`feature/camera-slots` (P23) are merged.

**1. Data:** corpus v2's 600 `lewm_train` and 100 `lewm_val` units with DINOv2 features (P23). The validation units
are among stage 1's 400.

**2. Objects:**
- **s0 runs over each unit's frames in order.** It is P23's best: 84.9% bound, a median 0.038 m.
- **A slot's position,** as P23's measure gives it: its mask's columns give bearings, and the ring's nearest return
  over them, pushed out by one walker radius, gives the point.
- **A slot is an object at a frame** when it has a position off the layout's walls, as the tracker's objects are.
- **Tracks:** a track breaks when its slot's position jumps more than 0.5 m in 0.1 s.
- The tracks are written in the tracker's object format (`data.object_tracks`).

**3. Predictors:**
- **M5 as trained,** on the slot tracks.
- **S1:** M5's recipe trained on the slot tracks of the 600 training units. Its targets are the slots' later
  positions, so no labels are used.
- **Constant velocity** on the slot tracks.
- **The ceiling:** M5 on the tracker's tracks of the same 100 units (stage 1's pipeline).

**4. Measure:** stage 1's (a), with the labels for scoring only.
- It covers walkers in the primary camera's view at the start, matched as stage 1 matches the tracker's objects.
- **Reported beside it:**
  - the share found by the slots and by the tracker;
  - the share of walkers within 3 m that are in the camera's view, which the ring sees and the camera does not.

**5. Bars** (set before any run):
- **Found:** the slots find at least 90% of what the tracker finds, on the same walker-frames in view.
- **Error,** on walkers both find:
  - the better of M5 and S1 (both reported) at most 1.5 times the ceiling's median error at 3.2 s;
  - below constant velocity on the slot tracks at 3.2 and 6.4 s.

**6. Compute:**
- slot inference: about a GPU-hour;
- tracks: minutes on the CPU;
- S1: 1-2 GPU-hours;
- measures: under an hour.

It shares the card with P25 at no more than 85% of its memory.

### P27. A recipe bench on reactive balls (approved 16 November; set out before any run)

**Why.** docs/HANDOFF_2026-11-16.md: P25's toy had no interaction, so it could not measure the question. P27 is a toy
that can, for fast iteration on a JEPA **recipe** whose predicted latents keep three things:
1. **action sensitivity:** what the agent's own actions do;
2. **action → obstacle:** how the agent's actions change what dynamic obstacles do;
3. **obstacle progression:** how obstacles move on their own.

Branch `feature/recipe-bench`. Bars are here and results go in STATUS; no attestation or ledger machinery. Every run,
measures included, takes 45 minutes or less. At most two GPU processes at once.

**1. The world** (`sim.reactive_balls`, `data.reactive_balls`):
- **Frames:** 64 x 64 RGB on black. The agent is a red disc (radius 3); an action is its displacement (dx, dy), its
  norm clipped to 3 px. It stops at the walls.
- **Obstacles:** 3 discs of radius 3, each its own colour (green, blue, yellow), so each keeps its identity.
- **On their own** they cruise at 0.5-2 px a step and bounce off the walls. They pass through each other.
- **Kinds,** drawn per obstacle per episode (uniform), with R = 12 px:
  - *indifferent:* cruises whatever the agent does;
  - *yielding:* while the agent is within R it moves at its cruise velocity plus 2 px a step straight away from the
    agent, then cruises again;
  - *pausing:* stops while the agent is within R, and resumes its cruise after a hidden delay of 5-15 steps (drawn at
    each pause from a table kept in the state).
- **Contact:** an obstacle the agent touches (centres under 6 px) is pushed along the contact normal until they are
  6 px apart. Its cruise velocity is unchanged.
- **Variants:** T1, kinds visible (a ring round the disc: none, white or magenta); T2, kinds hidden. Both are rendered
  from the same episodes. The pause timer is hidden in both.
- **Data:** 2,000 training and 200 validation episodes of 100 frames, per policy:
  - *interactive:* segments of 5-20 steps; in about half the agent heads for a random obstacle at 1-3 px a step with
    noise, in the rest it takes random held actions. Neither depends on the obstacles' kinds.
  - *confounded:* a scripted avoider that slows and turns away as obstacles come near. For R3's confound test only.
- **Exact branches:** at sampled moments (6 a validation episode, 3 a training one) the full state is copied and 4
  tapes of 16 steps are run: hold (no motion), approach (towards the nearest obstacle at 3 px a step), retreat (away
  from it) and random. True states for all; frames for training (R3).

**2. The head and the measures** (`eval.recipe_bench`; one JSON row a run):
- **The head** reads one frame's latent (gradient stopped, JEPA frozen) into the agent's and each obstacle's position.
  An MLP for a [CLS] latent, attention pooling (one query an object) for tokens. It is trained after the JEPA on
  encoded training frames only, and applied to the encoded current frame, the **encoded true future** (retention)
  and the **predicted future** (forecast). Visibility is not read: every disc is always in the frame.
- **Errors** are mean Euclidean distances in pixels, at k = 1, 4, 8 and 16 steps after the last history frame.

| Measure | What it is |
|---|---|
| E, ego | The agent's forecast error. The *action-shuffle ratio*: the error with tapes shuffled across the batch over the error with the true ones. |
| X, progression | An obstacle's forecast error on windows where the agent stays more than 2R from it throughout, split by whether the obstacle bounces in the window. Against constant velocity (the last displacement, walls unknown) and Oracle-S. |
| A, action → obstacle | On the 6 pairs of a moment's 4 tapes, per obstacle: the true response (its position under tape A less under tape B) against the predicted one, through the head. Response error against zero-response on **responsive** pairs (true response over 1.5 px). The shared slope of predicted on true response vectors, with a 95% bootstrap interval over episodes (`paired_forecast_metrics.LayoutBootstrap`). The **false-response rate:** predicted over 1.5 px where the true response is under 0.5 px. Split by kind, and by contact (the agent touches the obstacle in either tape) against reaction at a distance. |
| R, retention | The head's error on the encoded true frame, per object. |

- **References,** no JEPA: hold and constant velocity on true states; zero-response; and **Oracle-S**, a supervised
  predictor on true positions, velocities and actions over the same history, rolled out the same way (the kinds are
  among its inputs on T1 only). It is M5's analogue and the attainable level.
- A recipe is reported as its share of the gain Oracle-S makes over constant velocity (X) or over zero-response (A).
- **Before any JEPA run:** the measures must separate Oracle-S from constant velocity (X, bounce windows) and from
  zero-response (A). If Oracle-S itself misses a bar below on T2, that is reported before the ladder starts.

**3. The ladder:** one change a rung, one seed, three seeds only where a rung looks like passing; two rounds at most
on a rung. Each on T1 and T2. The base is `training.balls`'s L0 sizes (patch 8, width 64, 4 blocks; latent 128;
3 history frames) with an 8-step rollout loss.

| Rung | Recipe | Capability tested |
|---|---|---|
| R0 | LeWM, one [CLS] latent | the known negative: 1 kept, 3 and 2 dropped |
| R1 | Patch-token JEPA: every 8 x 8 patch token predicted (`LeWMConfig(grid=(8, 8))`) | 3 (and R): can spatial tokens keep small movers? |
| R2 | R1 with each token's error weighted by its target's change | 3: keeping movers that R1 drops |
| R3 | R1 or R2 trained on branches: two tapes a history, a loss on both futures and a paired term ((pred_A - pred_B) against (z_A - z_B)); with and without the confounded data | 2, and false responses |
| R4 | Object-token JEPA: a colour detector places the objects; each token embeds a 16 x 16 crop and its position; the predictor runs over the object tokens and the action; the targets are the crops' future embeddings | 2 and 3, "estimation engineered, dynamics learned" |
| R5 | The best of R1-R4 with 8-16 history frames or a recurrent state token | 2 and 3 under T2's hidden kinds and delays |

Reading a failure: R fails, the encoder drops the object; R passes and X fails, the predictor; A gives false
responses, confounding; A near zero, the action is not reaching the obstacles' tokens.

**4. Bars** (set before any run; T2, 3 seeds, k = 8):
- **E:** agent error at most 1 px; action-shuffle ratio at least 5.
- **X:** obstacle error at most half constant velocity's on bounce windows, and no more than 0.5 px above it on the
  others.
- **A:** response error at most half zero-response's on responsive pairs; false responses on at most 10% of
  non-responsive pairs; the slope's interval above 0.5.
- **R:** retention error at most 1 px for every object.
- A recipe that passes is promoted to the ring world (the handoff's section 7). If none passes after R5, a review of
  what each rung showed is written; no rungs are added.

**5. Compute:** data minutes on the CPU; Oracle-S minutes on the GPU; each rung 20-40 minutes on the R9700, two at
once (T1 and T2), under 85% of its memory.

**6. As run** (16 November; STATUS P27):
- Two GPU processes at once each ran at under a third of the solo speed, so a rung runs T2 and then T1 in one
  service. Every rung is 6,000 steps at batch 64 in bf16; a second round may run longer within the 45 minutes.
- R2's weight is the change of the target patch's pixels (floor 0.1, mean 1), not of its embedding, so that an encoder
  cannot lower a token's weight by making it still.
- R3 ran on T2 only and without the confounded data: no patch-token run had a predictor that carried the obstacles,
  which the confound test needs.
- R5 is R4 with 16 history frames. Its windows start at frame 15, so it is compared with references and R4 rescored
  from that frame (`--first 15`).
- **Reading 3 seeds** (written after R4's seed 0 at 36,000 steps was scored, before seeds 1 and 2): a bar is met when
  the mean of the three seeds meets it (for the slope, the mean of the intervals' lower ends). Each seed is shown.

### P28. The object-token JEPA in the ring world (promotion of P27's R4; approved 16 November, "Do 1"; set out before any run)

**Closed 17 November (approved; docs/REVIEW_2026-11-17.md).** It fails its bars against M5; its best form (with
P27b's Q3) is 0.082 / 0.185 / 0.503 m against 0.033 / 0.097 / 0.338, passing (a) at 6.4 s only. No missions.

**Why.** P27's R4 [object-token JEPA] kept all three capabilities in predicted latents on the toy and met seven of
its eight bars (docs/REVIEW_2026-11-16.md). The user promoted it with the false-response bar waived. P28 asks whether
the same recipe holds on the ring world's walkers, against M5 [the supervised object predictor of P22, on the ring
tracker's objects]. Branch `feature/ring-tokens`, from `feature/recipe-bench`. No planner and no missions here.

**1. Data:** the F004 export (outputs/gated/F004/data; built and checked on 16 November from P20's corpus and its
exact branches): 104,590 training and 10,601 validation scenes over 1,136 and 98 layouts. A scene is a branch point
with a walker in sight within 1.5 m, and holds:
- the ring tracker's 6 slots at 3 history steps of 0.4 s (position, seen, track, velocity), the robot's pose, and
  the requests before it;
- 7 futures of 16 steps (6.4 s): 6 exact branches under random tapes and the recorded one, each with the robot's
  path, the requests, and the matched walkers' **true** positions (valid until a contact);
- labels for scoring only: the walker's kind, whether it waits on the robot, the layout.

**2. The recipe,** R4's, with the ring world's objects in place of the toy's (`models.ring_tokens`):
- **Estimation is the ring tracker's** (engineered, as the toy's colour detector).
- **A token** per slot and step, from M5's inputs for it: the position in the robot's frame at the branch point
  (with Fourier features, as R4), its velocity, seen and present, and the walls' distance on a 5 x 5 grid round it
  (the toy's crop; from the layout's raster, since the export holds no scans). A robot token from its pose and the
  walls round it. Then LeWM's BatchNorm projector to a 128 latent.
- **The predictor** is LeWM's, block-causal over 3 steps of 7 tokens, every token conditioned on the step's 4
  requests by AdaLN-zero.
- **Targets** are the encoded tokens of the next step: for a history step, the tracker's; for a future step, the
  walker's true position and the walls round it, its velocity the change over the step. No position loss.
- **Rollouts are in latent space.** The robot's token at each future step is encoded from the tape's path (as M5 is
  given it); the objects' tokens are the predictor's own. The walls round a predicted object are not looked up again
  (M5 decodes and looks them up; a latent rollout cannot), which is the port's known handicap.
- **Objective:** R4's. Teacher-forced and 8-step rollout MSE on the tokens that have a target, plus 0.09 x SIGReg
  (the robot's tokens per step; the present objects' tokens pooled). 32,000 steps (15 steps a second: 36,000 would
  not leave room for the measures inside 45 minutes), one of a scene's 7 futures drawn
  per sample, so the branches are in training as plain futures; no paired term.
- **The head** (after training, the JEPA frozen): an MLP from one token to the object's position, trained on encoded
  tokens only, applied to the rolled-out ones.

**3. Measures** (`eval.ring_tokens`), on the validation export, against the walkers' true positions, at 1.6, 3.2 and
6.4 s. M5 is run on the same scenes from the same inputs (`outputs/object_dynamics/m5`), with its own decoded
rollout and wall look-ups.
- **(a) progression:** the median error on the recorded future, over matched walkers; beside M5, the tracker's
  constant velocity and holding. Also over walkers waiting on the robot.
- **(b) action → obstacle,** on the 15 pairs of each scene's 6 branches (`eval.paired_forecast_metrics`, layouts
  resampled): the response error against zero-response, on all pairs and on responsive ones (true response over
  5 cm); the false-response rate (predicted over 5 cm where the true one is at most 5 cm); the slope of predicted
  on true response vectors with its 95% interval.
- **Retention:** the head's error on encoded true future tokens.
- P22's own (a) and (b) run through the planner's interface on the corpus; they are not rebuilt here. M5's figures
  on this export are the reference, not its published ones on other populations.

**4. Bars** (the handoff's section 7, on this export; one seed, then three if it looks like passing, read on their
mean as P27's):
- **(a):** the median error at most 1.5 times M5's at each horizon, and below constant velocity's at 3.2 and 6.4 s.
- **(b):** the false-response rate below M5's, and the slope at least M5's, at each horizon.
- Reported, no bar: the response error against zero-response and against M5's; by kind; retention.
- Two rounds at most. If it passes: missions under the frozen rule are set out next (`eval.kinematic_missions`, the
  decision unchanged). If it fails: what failed is recorded and you decide.

**5. Compute:** M5's inference minutes; a run about 30-40 minutes on the R9700, one at a time, under 85% of its
memory; the head and measures a few minutes.

### P27b. Precision on the toy, then back to P28 (approved 17 November, "1 approved"; set out before any run)

**Closed 17 November (approved; docs/REVIEW_2026-11-17.md).** Q0 (the head) and Q3 (a residual predictor) carried;
Q1 changed nothing, Q2 collapsed, Q4 stopped after two rounds.

**Why.** P28 failed against M5 because the head read a walker's position from its token only to 5 cm, 0.4-0.6% of
the range, and the toy's R4 had the same relative precision (0.27 px) under bars that did not ask for more (STATUS
P28, 17 November). Runs take 4-7 minutes on the toy and 40 on the ring world, so precision is worked on here.
Branch `feature/ring-tokens`.

**A diagnostic run before this set-out** (STATUS): on R4's trained model, a per-token MLP head trained for 10,000
steps reads positions to 0.089 px (mean), where the attention-pooling head of P27 read 0.240 px and the colour
detector itself errs 0.078 px. So the first rung is the head.

**Precision bars** (T2, one seed; added to P27's, which stay):
- **R:** retention (mean, against the true positions) at most 1.5 times the detector's own error for every object
  (0.078 px: at most 0.117 px).
- **X at one step:** an obstacle's error on straight windows at k = 1 at most constant velocity's plus 0.10 px (0.14).
- **No loss:** at k = 8, the agent's error, the bounce windows' and the response error over zero-response no more
  than 10% worse than R4's with P27's head, at the same steps.

**The ladder,** each rung R4 [object tokens, 3 history frames] with one change; two rounds at most a rung; stop at
the first rung that meets the bars:

| Rung | Change | Asks |
|---|---|---|
| Q0 | The head only: a per-token MLP (3 layers of 1,024) trained 10,000 steps at batch 512, on R4's three 36,000-step models. No JEPA is retrained. | Was the precision the head's? |
| Q1 | Training in float32 (bf16 carries 8 bits, 0.4% of a value) | Does autocast cap what the latent holds? |
| Q2 | SIGReg weight 0.01 (from 0.09) | Does the regulariser trade position away? |
| Q3 | The predictor's output added to the last frame's token (a residual predictor) | Short-horizon forecast precision |

Q1-Q3 are screened at 6,000 steps (7 minutes with the measures) and the first to meet the bars is confirmed at
36,000.

**Q4, added 17 November (approved, "1 approved", after P28 with Q3 fell short at 1.6 and 3.2 s).** Q3 with a
constant-velocity prior in latent space: an object's predicted token is its last token, plus its last change of
token (z_t - z_(t-1); none where either is an empty slot or at the first history step), plus the predictor's
correction, which starts at zero. It is M5's form (a correction to constant velocity) carried into the latent.
- **On the toy,** screened at 6,000 steps against Q3's screen, and confirmed at 36,000 steps if it is ahead. Bars:
  P27b's precision bars and P27's eight, as for Q3; it goes on to the ring world if it meets the one-step bar and is
  no worse than Q3 by more than 10% on the k = 8 figures.
- **In the ring world,** one run (`p28q4`), read against P28's bars as written. This is the last ring-world run of
  P27b; whatever it shows is reported and you decide.

**Back to P28:** the winning change is applied to the ring-world model, one run (or for Q0, a rescoring of the
trained `p28_s0` with the new head, no retraining), read against P28's bars as written. If Q0-Q3 do not meet the
precision bars, that is recorded and you decide.

### P30. Learned objects on the toy (approved 18 November, option 1 of docs/REVIEW_2026-11-17.md; set out before any run)

**Closed 18 November: passed** (STATUS). Stage 1 in round 2 (the separation faded as the masks narrow); stage 2 on
three seeds, every bar met and every figure within 5% of Q3 on the colour detector.

**Why.** The merged recipe (R4 with P27b's Q3 and Q0) learns the dynamics of objects that hand-written code finds:
the toy's colour detector, the ring world's tracker. P30 asks whether the objects themselves can be learned from
pixels without labels, with the dynamics unchanged. That is the open half of "self-supervised from observation".
Branch `feature/learned-objects`. (P29 was the handoff's name for Genesis, not started; the number is left to it.)

**1. The locator** (`models.keypoints`): learned keypoints after Transporter (Kulkarni et al., NeurIPS 2019).
- A keypoint network maps a frame to K heatmaps at full resolution; a spatial softmax gives K positions.
- A feature network maps a frame to a feature map. To rebuild frame t from frame s, the features of s are kept
  except at s's and t's keypoints, where t's features are pasted (Gaussian masks round each keypoint); a decoder
  rebuilds frame t. The loss is the pixel error. The background comes from frame s, so the loss is about what moved.
- Pairs are 1-8 frames apart, from T2's interactive training split. No labels, no colours.
- K = 4 in round 1.
- Trained first, then frozen. It replaces the colour detector inside `models.object_tokens` (the crop is centred on
  the keypoint and the keypoint is the token's position). Nothing else in R4/Q3 changes.

**2. Measures** (labels for scoring only). Each keypoint is assigned once to an object, by the least mean distance
over training frames (Hungarian):
- **binding:** the share of validation frames in which each object's keypoint is within 1 px of it;
- **precision:** the mean error of each object's keypoint;
- **swaps:** the share of frames in which an assigned keypoint is nearer another object than its own;
- then the full P27 bench (E, X, A, R) on Q3 trained over the learned keypoints, read by Q0's head.

**3. Bars** (T2, set before any run):
- **Stage 1, the locator:** binding at least 95% for every object; precision at most 0.3 px for every object (under
  the slowest obstacle's step of 0.5 px; the detector errs 0.078); swaps at most 1%.
  - Amended before any run (18 November): binding and precision are read after removing each keypoint's constant
    offset from its object, fitted on training frames, since a fixed offset loses nothing a head cannot recover. The
    raw figures are reported beside them. The model is not given the offsets; the assignment only reorders tokens.
- **Stage 2, the dynamics,** only if stage 1 passes: Q3 over the learned keypoints, 36,000 steps, meets P27's eight
  bars on seed 0, with three seeds if it looks like passing (read on their mean, as P27). Reported beside Q3 on the
  detector.
- Two rounds at most a stage. If stage 1 fails twice, that is recorded and you decide.

**4. Compute:** the locator about 20-30 minutes on the R9700; stage 2 about 30 minutes a seed with its measures; one
GPU process at a time.

### P31. Learned objects on the ring world's scan (approved 18 November, option 1 after P30; set out before any run)

**Closed 18 November** (STATUS). Stage 1 failed identity (87.0%) after two rounds; stage 2, run on approval, failed
(a) and false responses at every horizon: the learned keypoints are about 0.1 m noisy, a walker's whole step.

**Why.** P30 found the toy's objects from pixels without labels, at no measurable cost to the dynamics. P31 asks the
same on the robot's own sensor: the ring world's 720-beam scan, where the ring tracker (engineered, using the known
layout) finds the walkers today. Branch `feature/ring-keypoints`, cut from `feature/learned-objects`.

**1. The image.** Each frame's scan is rasterised on the GPU (`data.ring_rasters`): the returns as points, splatted
into a 64 x 64 image at 0.1 m a pixel (±3.2 m, the range the measures score), in one frame for a whole window: the
robot's pose at the window's last history step, heading along the image's x axis. Walls are lines; a walker is the arc of its near side,
about 5 px. In a common frame the walls stay still, so the locator's background is copied as on the toy.

**2. The locator:** P30's (`models.keypoints`; one channel, K = 6, the tracker's slot count; masks narrowed from 8 to
2 px; the separation fading with them), trained on pairs of frames 1-8 apart from the corpus's training episodes.
No labels and no layout.

**3. Identity is engineered.** Walkers look alike in a scan, so a keypoint has no identity across frames by
appearance. Each step's keypoints are joined to the next step's by least total distance (Hungarian), as the tracker
joins its detections.
- **Corrected after round 1 (18 November):** the tracker joins each detection to the nearest track within 0.4 m, not
  by least total distance, and round 1 showed the difference (STATUS P31). Joins are now each keypoint to the nearest
  keypoint of the neighbouring step within 0.4 m; a keypoint with none within the gate has no identity there (not
  seen in the history, no target in the future), as a track without a detection. A keypoint's velocity is its joined displacement over 0.3 s (frame t-3 to t), as the tracker's
window. This is the one engineered part, and it is named in every result.

**4. The dynamics,** two models trained identically, differing only in where the objects come from:
- **tracker tokens:** the ring tracker's slots (position, seen, present, velocity);
- **learned tokens:** the joined keypoints (position, velocity; seen and present always).
- In both, the walls in a token are the distance to the nearest scan return on M5's 5 x 5 grid round the object (7 x 7
  round the robot), not the layout's distance. The robot's future tokens use the last history step's scan.
- The recipe is P28's with Q3 (residual predictor), on the corpus's recorded training episodes: windows of 3
  history steps and 8 future steps of 0.4 s. Targets are each model's own tokens of the future steps; no true
  positions enter training. 32,000 steps.
- Read by Q0's head (an MLP of 3 x 1,024 on encoded tokens).

**5. Measures,** on F004's 10,601 validation scenes, history from the scans at the scene's frames:
- **stage 1, the locator:** of the walkers the tracker matched at the branch point (F004's population), the share
  with a keypoint within 0.3 m (the tracker's tolerance), the median error, and, over the 3 history steps, the share
  whose joined keypoint stays within 0.3 m of the same walker at every step; beside them, the share of all walkers in
  sight within 3 m that each finds;
- **stage 2:** P28's (a) and (b) for both models, on the walkers both find, beside M5 and P28 with Q3.

**6. Bars** (set before any run):
- **Stage 1:** found at least 90% of the tracker's walkers; identity kept over the history for at least 95% of those
  found.
- **Stage 2,** only if stage 1 passes: the learned tokens' (a) at most 1.25 times the tracker tokens' median error at
  each horizon; (b) false responses at most 5 points above the tracker tokens', and the slope at least 0.8 times
  theirs. One seed; three if it looks like passing.
- Two rounds at most a stage. Whatever stage 2 shows is reported, and you decide what follows.
- **Override (approved 18 November, "1 approved"):** stage 1 failed identity after two rounds (87.0% against 95%;
  found 90.1% passed). Stage 2 runs regardless, with round 2's locator (K = 10), since it measures what the misses
  cost against the tracker directly. Its bars stand as written.
- Both models train 20,000 steps, not 32,000: the learned tokens run at 10.7 steps a second and their measures take
  8.5 minutes, and a run must fit 45 minutes. The two are trained identically.

**7. Compute:** the locator about 25 minutes; each dynamics model about 40 minutes with its measures; one GPU process
at a time, under 85% of the R9700's memory.

### P32. A memory for each object on the toy (approved 18 November, step 1 of 4; set out before any run)

**Closed 18 November** (STATUS): both rounds failed the gain bar; the memory did not use what it saw.

**Why.** Action → obstacle is the weakest capability in both worlds, and in both the cause is hidden obstacle state.
On the toy, most of Q3's false responses are indifferent obstacles the agent approaches: from 3 frames they look like
ones that will yield or pause (false 59% on those pairs on T2, 16% with the kinds shown, T1). P22 found the same in
the ring world. A world model that remembers how each object reacted earlier in the episode could infer its kind.
That is the harness's per-walker memory, absorbed into the model. Branch `feature/object-memory`, from
`feature/ring-keypoints`. Steps 2-4 (a harder toy, decision relevance with a fixed planner, joint training) follow,
each set out in turn.

**1. The model:** Q3 [object tokens over the colour detector, residual predictor], T2, with one change: **a memory
token for each object.**
- A GRU (one, shared by the objects) runs over every frame of the episode from its start, its input at each frame the
  object's token, the agent's token and the action; its state after each frame is that object's memory.
- The predictor attends over 8 tokens a frame: the 4 objects and their 4 memories at that frame. In a rollout the
  memories stay at their last history state (an obstacle's kind does not change within 16 steps).
- The loss is Q3's, on the object tokens only. The whole episode is encoded in one call (one set of batch statistics).
- Read by Q0's head; Q3 (seed 0, 36,000 steps) is the reference without memory.

**2. Measures:** P27's, plus action → obstacle split by whether the obstacle's kind was **shown before the history**
(the agent came within the reaction radius of it before the history's first frame: 52% of obstacle-moments on the
validation set).
- The key pairs: quiet pairs (true response under 0.5 px) where the agent comes within the reaction radius in either
  tape without contact. Their false-response rate, shown and not shown.
- Beside them, Oracle-S with kinds hidden (T2) and shown (T1) on the same split: what knowing the kind is worth.

**3. Bars** (T2, k = 8, seed 0; three seeds if it looks like passing, read on the mean):
- **Gain:** on the key quiet pairs whose kind was shown, false responses at most half Q3's on the same pairs.
- **No loss:** P27's eight bars still met; on responsive pairs whose kind was shown, response error over zero-response
  no worse than Q3's.
- Reported, no bar: the same on pairs whose kind was not shown (where memory should not help).
- Two rounds at most.

**4. Compute:** Q3 trained in 25 minutes; encoding whole episodes costs more, and the step count is set from the
measured speed so that a run with its measures fits 45 minutes, with Q3 rescored at the same step count if it differs.
- Measured: 11.3 steps a second with memory, so both models train 24,000 steps (Q3 retrained at that count as the
  reference); seed 0 each.

### P33. A harder toy: identity from motion (approved 18 November, step 2 of 4; set out before any run)

**Stopped 18 November** (STATUS): stage 1 failed in both rounds (found 4.3% and 26.7% of the obstacles within 1 px);
stage 2 not run.

**Why.** P31 failed in the ring world because learned keypoints on the scan were about a walker's step out and lost
identity without memory; each run there takes 40 minutes. P33 brings the toy's difficulties nearer the ring world's,
so such failures can be found and worked on in minutes. Branch `feature/object-memory` (built while P32 ran).

**1. The world** (`sim.reactive_balls`, `hard=True`; the standard variant unchanged, checked byte for byte): one
colour for every obstacle, so identity can come only from motion; 1-3 obstacles an episode; two grey bars over them
(4 x 16-28 px). The agent stays red. 2,000 training and 200 validation episodes with exact branches
(outputs/data/reactive_balls_hard).

**2. Two estimators of the obstacles,** up to 6 a frame, joined frame to frame by the nearest within 5 px
(`data.hard_tracks`):
- **blobs** (engineered, the toy's ring tracker): connected regions of the obstacles' colour, their weighted centres;
- **keypoints** (learned): P30's locator (K = 6, P30 round 2's schedule) trained on pairs of hard frames.
The agent is found by its colour in both.

**3. The dynamics:** Q3 [object tokens, residual predictor] over each estimator, trained identically (36,000 steps or
as the 45 minutes allow, the same for both), a token for the agent and each of the 6 slots, the loss on the slots
still followed (`training.hard_tokens`). If P32's memory passes, it is added to both.

**4. Measures** (`eval.hard_bench`; labels for scoring only):
- **stage 1:** of the obstacles that exist and are at least half visible, the share with a detection within 1 px;
  the found detections' mean error; identity over the 3 history frames. The blob tracker reads 95.6%, 0.14 px and
  97.0%.
- **stage 2:** P27's measures, each obstacle given the slot nearest it at t0 within 1.5 px (left out if none), read by
  a per-token MLP head.

**5. Bars** (set before any run):
- **Stage 1, the learned keypoints:** found at least 95%; mean error at most 0.2 px (a sixth of a typical step, P31's
  lesson); identity at least 95%.
- **Stage 2,** only if stage 1 passes: over the keypoints, X (bounce and straight windows) and A's error over
  zero-response within 1.25 times those over the blobs at k = 8, and false responses at most 3 points above. P27's
  eight bars reported for both.
- Two rounds at most a stage.

### P34. Do the toy's forecasts make better decisions? (approved 18 November, step 3 of 4; set out before any JEPA run)

**Done 18 November** (STATUS): success 53.5% passes (bar 52.8%); contacts 0.064 a task fail (bar 0.034).
Corrected 18 November: the references had run on other tasks (50 a batch against the JEPA's 100); on the JEPA's
tasks the bars read 52.8% and 0.028, and the verdicts stand (STATUS, docs/REVIEW_2026-11-18.md).

**Why.** P27-P33 measure forecasts. The README asks whether a JEPA's representations carry decision-relevant
information. P34 puts each forecaster under one fixed planner on a task that needs the obstacles, and changes nothing
else: the README's method (one harness, only the forecast differs). The planner is not tuned (REVIEW_2026-11-14,
rabbit hole 3).

**1. The task** (`eval.toy_planning`): the standard world, kinds hidden. The agent starts at the left edge and must
reach the goal straight across within 28 steps (19 at full speed); the three obstacles start within 6 px of that line,
between x = 20 and 44 px. The score is success without any contact, over 1,000 tasks drawn once.
- **Calibrated before any JEPA run** (200 tasks; truth = the simulator from a copy of the state, kinds and timers
  included): limit 24: constant velocity 22%, truth 26%; 28: 52.5% and 65%; 32: 74.5% and 76%; 40: 87% and 90.5%.
  28 steps is where perfect foresight is worth most, so it is used. Even there truth fails a third of the tasks: the
  planner and the clock limit most outcomes, as P17 and P22 found in the ring world.

**2. The planner,** fixed: CEM over 12-step tapes (64 a round, 3 rounds, 8 elites, norms clipped to 3 px), replanning
every step; a tape's cost is the predicted distance to the goal at its end plus 10 times the summed shortfall of each
predicted gap under 7.5 px.

**3. Forecasters:** truth (the ceiling); Oracle-S (T2's, true positions); constant velocity (the agent moved by its
actions); the best JEPA from P32 (Q3, or Q3 with memory if it passed), from frames, read by its head.

**4. Bars** (set before the JEPA's run):
- the JEPA's success without contact at least constant velocity's plus half the gap from constant velocity to truth;
- its contacts per task no more than constant velocity's.
- Reported beside it: Oracle-S, and success alone.

### P35. Joint training: the world model's loss reaches the locator (approved 18 November, step 4 of 4; set out before any run)

**Stopped 18 November after round 1** (STATUS): 19.8% found against the start's 26.7%; the prediction loss rewards
predictable tokens, not bound ones, and the start's dead keypoints stayed dead.

**Why.** On the hard toy (P33), keypoints learned by reconstruction alone did not bind identical obstacles (4.3% and
26.7% found within 1 px). P35 asks whether the world model's own loss can teach the locator: a keypoint that jumps
between obstacles makes its token unpredictable, so the prediction loss should favour keypoints that follow one
object. It is the "absorb into the world model" step for estimation, and the user's standing rule for joint training.

**1. The model** (`training.joint_keypoints`): P33 round 2's locator (K = 6, 2-px separation throughout) as the start,
and a new Q3 [object tokens, residual predictor] over its keypoints (the agent by colour). Trained together:
- the locator's reconstruction loss on frame pairs, as before (it keeps keypoints on what moves, so they cannot hide
  on the static bars, where tokens would be trivially predictable);
- Q3's loss on windows of 3 history frames and 4 future frames, the tokens built from the locator's keypoints with
  the gradient passing through the crops and positions into the locator. Chains join keypoints frame to frame by the
  nearest within 5 px (P33), the joins themselves without gradient.
- One change from P33: the prediction loss reaches the locator.

**2. Measures:** P33's stage 1 on the jointly trained locator's keypoints; if it passes, P33's stage 2 with this
model's dynamics against Q3 over the blob tracker.

**3. Bars:** P33's, unchanged (found ≥ 95%, mean error ≤ 0.2 px, identity ≥ 95%; then the dynamics within 1.25 times
the blobs' and false responses at most 3 points above). Two rounds at most.

**4. Compute:** the step count set from the measured speed so a run with its measures fits 45 minutes.

### P34b. Each forecaster's margin from its own errors (approved 18 November; set out before any run)

**Done 18 November, failed** (STATUS): own margins halve every forecaster's success; the JEPA's contacts fall
(0.064 to 0.044) but its success without contact is 25.6% against a bar of 34.2% (33.2% with the simulator on the
same tasks).

**Why.** In P34 the JEPA completed more tasks than constant velocity (53.5% against 48.7% without contact) but touched
obstacles twice as often (0.064 against 0.034 a task): the planner trusted every forecast equally, to the same 7.5 px.
A forecaster that is less sure near the agent should keep further away.

**One change to the planner,** applied identically to every forecaster and not tuned afterwards: the clearance at step
k of a tape is 7.5 px plus that forecaster's own error at k, measured once beforehand.
- **The error** (`eval.toy_planning calibrate`): on the standard toy's validation windows (kinds hidden), for each
  obstacle within 24 px (twice the reaction radius) of the agent at the window's last frame, under the recorded
  actions: the error of the predicted gap between agent and obstacle (both predicted, as the planner uses them),
  its 90th percentile at each k from 1 to 12. Labels serve only this calibration.
- The simulator's error is zero, so its planning is unchanged. Constant velocity, Oracle-S and the JEPA (Q3, as in
  P34) are recalibrated and rerun on P34's 1,000 tasks.

**Bars** (set before any run): the JEPA, with its margin,
- touches obstacles no more often than constant velocity with its margin;
- succeeds without contact at least as often as constant velocity with its margin plus half the gap to the simulator
  (56.9%).
- Reported beside them: every forecaster before and after. One round.

### P36. Temperament from the response itself (approved 18 November, option 1 of docs/REVIEW_2026-11-18.md; set out before any run)

**Stopped 18 November after round 1** (STATUS): the gain bar failed (43.4% against 21.9%; Q3 43.8%), the no-loss bar
failed on straight windows (1.10 px against 0.90), and in planning success passed (55.4%) but contacts failed (0.116
against 0.028). A probe reads the kind from the memory at 49% where shown, against 96% from the true motion.

**Capability tested:** 2, action → obstacle: an obstacle's response to the agent when its kind is not drawn.

**Why.** Q3 gives part of a reaction to every obstacle the agent approaches: right on average, false for the
indifferent third (P27). On P34's tasks its extra contacts come only in tasks with an indifferent obstacle (STATUS, 18
November). P32's memory could have told the kinds apart but was not used, since the prediction loss barely depends on
the kind (the review's point 1). The paired branch term [the error of the predicted difference between two action
tapes' futures from one moment, against the true difference, on the exact branches] makes the response itself the
target. Where the agent leaves an obstacle alone under both tapes the true difference is zero, so a false response is
penalised directly; for a reactive one the target is the reaction. Branch `feature/object-memory`.

**1. The model** (recipe `q3mb`): P32 round 2 (`q3m2`: Q3 with a memory token for each object, the GRU stepping on
through rollouts), with one change: R3's branch terms added to its loss.
- Each step's 64 episodes are encoded whole and their windows drawn exactly as `q3m2` draws them. For 32 of those
  episodes: one of the episode's branch moments and two different tapes of its four. The history is the episode's 3
  frames to the branch point, with their memory; each tape is rolled out 8 steps, the memory stepping on; the targets
  are the tape's own encoded frames.
- Terms: `branch`, the MSE of each tape's rollout against its future (the mean of the two); `paired`, the MSE of
  (rollout A - rollout B) against (future A - future B). Both weighted 1, as in R3. The episodes' and the branches'
  frames are encoded in one call (one set of BatchNorm statistics).
- Read by Q0's head (`eval.recipe_bench score --head mlp`).

**2. Measures:** P32's (P27's eight bars; action → obstacle split by whether the obstacle's kind was shown before the
history), then P34's planning task on the JEPA's 1,000 tasks (100 a batch), the memory running over every frame since
the task's start.

**3. Bars** (T2, k = 8, seed 0), against Q3 at 24,000 steps (P32's reference), whatever P36's step count:
- **Gain:** on the quiet pairs the agent comes near without contact whose kind was shown, false responses at most
  21.9% (half Q3's 43.8%).
- **No loss:** P27's eight bars met; on responsive pairs whose kind was shown, error over zero-response at most 0.424
  (Q3's).
- **Decisions,** run whatever the bench shows (the review's evidence is in the contacts): contacts a task at most
  constant velocity's 0.028, and success without contact at least P34's bar of 52.8%, on the same tasks.
- Reported: the pairs whose kind was not shown, and `q3m2` beside it (the branch terms' effect alone).
- One seed; three if the bench looks like passing. Two rounds at most.

**4. What could defeat it, known beforehand:**
- On P34's tasks the agent crosses once, so an obstacle's kind is seldom shown before the approach and the memory can
  help there little; a fall in contacts would come mostly from the paired term itself.
- Training holds 6,000 branch moments; drawn 32 a step they are seen many times over and may be over-fitted (the
  validation measures would show it).
- R3's branch terms collapsed patch-token encoders (P27). Object tokens differ; the trainer logs both terms.

**5. Compute:** `q3m2` trained at 10.9 steps a second. The branch part's cost is measured first, and the step count
set so that the run with its measures fits 45 minutes; the planning run about 25-35 minutes. One GPU process at a
time, under 85% of the R9700's memory.

### P37. One shared object detector on the hard toy (approved 18 November, option 2 of docs/REVIEW_2026-11-18.md; set out before any run)

**Closed 18 November: passed** (STATUS). Stage 1 in round 2 (the peak threshold from the mask itself): found 98.2%,
0.093 px, identity 98.2%, beating the blob tracker. Stage 2 on three seeds: every bar met against stage 0's mean
(obstacle motion 0.78 and 0.71 times, the agent's effect 1.00 times, false responses 7.7 points lower).

**Why.** Learned estimation failed wherever the objects look alike: walkers in the ring world's scan (P31) and the
hard toy's identical obstacles (P33, P35). Each time a keypoint had its own heatmap and had to pick one object, and
nothing told identical objects apart: the keypoints collapsed, drifted, or died (in P35 four of six sat on nothing
and got no gradient). One map for every object treats identical obstacles alike, so none has to be told apart; and if
that map is itself the rebuilding mask, no part of it can sit dead. Branch `feature/shared-detector`, from
`feature/object-memory`.

**Stages, and the capability each tests:**

| Stage | What | Capability tested |
|---|---|---|
| 0 | Q3 [object tokens, residual predictor] over the blob tracker: the reference P33 never trained | All three, on identical obstacles with engineered objects. No bar of its own: it is stage 2's reference. P27's eight bars reported |
| 1 | The shared detector | None of the three directly: whether identical objects can be found without labels, which 2 and 3 need in such a world (and P31 needed) |
| 2 | Q3 over the shared detector, only if stage 1 passes | All three, against stage 0 |

**1. The detector** (`models.shared_detector`, `training.shared_detector`):
- **One mask:** P30's keypoint network (five 3 x 3 convolutions) with one output channel and a sigmoid: a mask M in
  [0, 1] at full resolution.
- **Trained by P30's frame-pair rebuilding** with the mask in place of the keypoints' Gaussians:
  F <- (1 - M_s)(1 - M_t) F_s + M_t F_t, and a decoder rebuilds frame t. Pairs 1-8 frames apart from the hard toy's
  training split, 10,000 steps, batch 64. The background comes from frame s, so only what moved needs the mask.
- **A cost on the mask's mean,** weight 0.02, so the mask keeps to what moves (a mask of ones would copy frame t
  whole). The weight is set from the pixel errors, not tuned: a disc's edge pixel at a quarter's cover costs about
  0.15 unmasked, so 0.02 keeps it; the background gains nothing from the mask.
- **Detections,** without gradient: the mask smoothed by a Gaussian of 1.5 px; its local maxima over 5 x 5 above 0.5
  are the peaks, at most 6 a frame. Each is refined to the mask's centre of mass within 4 px of it, over the pixels
  nearer it than any other peak (a local soft-argmax, split between neighbours so touching discs do not pull each
  other). A detection within 2 px of the agent (found by its colour, as in P33: the robot knows itself) is dropped.
  These rules are engineered and fixed here.
- No labels and no obstacle colours. The agent's colour is used only to drop its detection.

**2. Identity** is engineered, as P33's: each detection joined to the nearest of the next frame within 5 px
(`data.hard_tracks`), named in every result.

**3. The dynamics** (`training.hard_tokens`), identical over both estimators: 36,000 steps, seed 0 (measured 22 steps
a second, so 27 minutes; scoring takes 1 minute). Read by P33's per-token MLP head (`eval.hard_bench score`).

**4. Measures:** P33's (`eval.hard_bench`; labels for scoring only). Stage 1: of the obstacles that exist and are at
least half visible, the share with a detection within 1 px, the found detections' mean error, and identity over the
3 history frames. Stage 2: P27's measures, each obstacle given the slot nearest it at the history's last frame within
1.5 px.

**5. Bars** (set before any run; P33's, unchanged):
- **Stage 1:** found at least 95%; mean error at most 0.2 px; identity at least 95%. The blob tracker reads 95.6%,
  0.14 px and 97.0%.
- **Stage 2:** over the detector, X (bounce and straight windows) and A's error over zero-response within 1.25 times
  stage 0's at k = 8, and false responses at most 3 points above stage 0's. P27's eight bars reported for both. One
  seed; three if it looks like passing.
- Two rounds at most a stage, one change a round.

**6. What could defeat it, known beforehand:**
- The mask covers whatever moves, the agent included. Where an obstacle touches the agent, their region's peak may sit
  between them, and the blob tracker separates them by colour.
- Touching obstacles make one region, split between their peaks; if the smoothed region has one peak, they merge into
  one detection, as they do for the blob tracker.
- Under a bar, only an obstacle's visible part can be found, so its centre is biased, as the blob tracker's is (the
  measures count obstacles at least half visible).
- The join stays engineered, and the ring world's step-sized noise (P31) is a further problem that a pass here does
  not address.

**Round 2 of stage 1** (set 18 November after round 1, before its run; STATUS): round 1 found no obstacles because
the fixed peak threshold (0.5) sat above the trained mask's smoothed peaks (about 0.35), though the mask marked every
disc. One change: the threshold is set from the mask itself, without labels, at half the median over 20,000 training
frames (drawn once) of each frame's highest smoothed value. Round 1's trained detector is reused; nothing else
changes. The bars stand.

**Seeds for stage 2** (set 18 November after seed 0, before seeds 1-2): seed 0 met every stage-2 bar, so seeds 1 and
2 run over the detector, read on the three seeds' mean. Since the bars are relative to stage 0, stage 0 also runs
seeds 1 and 2, and the bars are read mean against mean. Four runs of about 28 minutes each, one after another (about
2 hours in all; each run is under 45 minutes).

**7. Order and compute:** a smoke run of 1,000 steps first checks the code and the speed. It is not scored, and its
settings are not changed by what it shows unless it shows a fault (recorded if so). Then stage 1, round 1 (the
detector about 15-25 minutes; tracks and measures a few minutes), then stage 0 (about 28 minutes), in one service,
one after the other; stage 2 after both if stage 1 passes. One GPU process at a time, under 85% of the R9700's memory.

### P38. Learned slots carried by the world model, on the hard toy (approved 18 November; set out before any run)

**Closed 18 November: failed after two rounds** (STATUS).
- **Round 1** (decoded masks) was stopped at step 4,000: the slots never left their random starting points.
- **Round 2** (masks from the attention): the slots went to the objects and followed them over the history frames 82%
  of the time. But each held about 7 px of a 38 px disc and sat about 2.3 px off centre, so they found 0.7% and the
  count was never right.
- **The likely cause:** the mask and the rebuilding's feature map trade scale, so the mask cost shrinks the masks.

**Why.** P37 learned where identical obstacles are, but hand rules still turn its mask into objects (a peak
threshold, local maxima, at most 6), follow them over time (the nearest within 5 px), hold a lost one where it was
last seen, and find the agent by its colour. Each rule is the toy's own and would have to be set again in another
world; P31 copied the ring tracker's join to the scan and failed. Your direction (18 November): the next steps go
towards an entirely learned, generic recipe that is not told how many objects there are. P38 replaces those rules
with slots: a set of learned object vectors that compete for the frame, each started from the world model's forecast
of it from the frame before. Finding, following and holding objects are then learned, and the agent is one more slot.
Branch `feature/learned-slots`, from `main` once P30-P37 are merged.

**What earlier slots showed.** P25's slots, rebuilding whole RGB frames, bound 0 of 20,000 balls: the small discs
went to the background. P23's video slots on DINOv2 features bound 84.9% of walkers against a bar of 90%. What worked
in P37 was rebuilding frame t from frame s, so that only what changed needs explaining and the background costs
nothing. P38 keeps that signal and gives it to slots.

**Stages, and the capability each tests:**

| Stage | What | Capability tested |
|---|---|---|
| 1 (P38) | Slots carried through time, trained by rebuilding only | None of the three directly: finding every object (the agent included, without its colour), keeping each through motion and under the bars, and not needing to be told how many there are. All three capabilities need this |
| 2 (P39, set out after P38, bars before its run) | The JEPA's latent loss on the same slots, trained together | All three |

**1. The model** (`models.object_slots`; round 1's settings):
- **Encoder:** P30's five 3 x 3 convolutions at full resolution (width 32) to 64 features a pixel, then a LayerNorm
  (`models.norm`) and an MLP.
- **Slots with a position** (Invariant Slot Attention, Biza et al., ICML 2023, translation only): K = 8 slots, each a
  vector of 64 and a position in pixels.
  - Attention over the 4,096 pixels is a softmax over the 8 slots and one learned "nothing" slot, which is neither
    carried nor counted.
  - A slot's keys are the pixels' features plus an encoding of each pixel's position relative to the slot's own.
  - Its position is the attention-weighted mean of the pixel centres: a centre of mass that the network computes,
    with no threshold. Its vector is updated by a GRU and an MLP.
  - 3 iterations on a window's first frame, 1 on each later frame.
  - **8 is a ceiling, not a count.** The agent and 1-3 obstacles need 2-4 slots; the held-out set (item 5) needs up
    to 6.
- **Carried:** each later frame's slots start from the last frame's through the predictor: a transformer block over
  the slots (the math attention kernel, P23's trap), conditioned on the action by AdaLN-zero. It predicts each slot's
  new vector and its step (the new position is the old plus the step). In P38 it learns only through the frames it
  starts; in P39 it becomes the JEPA's predictor.
- **A window's first slots** are drawn from a learned Gaussian (Slot Attention's), with a fixed seed when scoring.
- **Rebuilding** (P37's, per slot): each slot's mask is decoded from its vector over the pixels' positions relative to
  its own (a broadcast MLP, 2 hidden layers of 64). The masks are a softmax over the slots and a fixed "nothing" logit
  of 0, and M is their sum. Frame t is rebuilt from the window's first frame s: F <- (1 - M_s)(1 - M_t) F_s + M_t F_t,
  then P37's decoder. The loss is the pixel error plus 0.02 x the mean of M (P37's weight). The masks come from the
  slots' vectors alone, so each slot has to hold where its object is and what shape it has. One slot drawing two discs
  that move apart is harder than two slots drawing one each.
- No labels, no colours, no count. Float32 throughout (P23: bf16 autocast in slot attention gave illegal memory
  accesses on this ROCm build). The broadcast decoder runs in blocks of at most 2^26 elements (wrong gradients above
  about 1e8).

**2. Training:** windows of 9 frames from the hard toy's training split. Frames 1-8 are each rebuilt from frame 0, so
the gaps are 1-8 frames, as in P37's pairs. Batch 32; Adam at 4e-4 with 1,000 steps of warm-up, then cosine. The
step count is set from the smoke run's speed to fit about 30 minutes, and written in STATUS before round 1 runs.

**3. Measures** (`eval.slot_bench`; labels for scoring only). They are read on the validation split's windows of 11
frames (2 history frames, the history's last frame t0, and 8 after), the windows P39's JEPA will use. There is one
window at every 4th frame from 2 (P33's moments), with slots started fresh at the window's first frame.
- **In use** (a ruler for scoring, not part of the model): a slot whose mask holds at least half a disc's area
  (14 px). P39's JEPA sees all 8 slots, empty ones included, with no threshold.
- **Found:** of the obstacles at least half visible, the share with a slot in use within 1 px. **Error:** the found
  slots' mean distance.
- **Identity** (P33's): of the obstacles found at t0, the share whose slot is within 1 px of the same obstacle at both
  earlier frames where it is visible.
- **Held 8 steps** (P37's diagnosis): of the obstacles found at t0, the share whose slot is within 1 px of the same
  obstacle at t0 + 8, where it is at least half visible there.
- **The agent:** the share of frames with a slot in use within 1 px of it.
- **Count:** of the frames where every object is at least half visible, the share where the slots in use equal the
  objects, the agent included.
- Reported beside, on the same windows: the blob tracker and P37's detector (their chains, with the agent by its
  colour), and the slots carried through whole episodes (diagnosis only).

**4. Tracks:** `data.hard_tracks slots` writes each slot's position, NaN where not in use. A slot follows itself, so
there is no nearest-neighbour join.

**5. A held-out count set:** 200 validation episodes with 4-5 obstacles, never seen in training, the rules otherwise
unchanged (outputs/data/reactive_balls_hard_many). `sim.reactive_balls` gains a count range; the default is 1-3, and
the existing data must come out unchanged byte for byte (checked).

**6. Bars** (set before any run):
- **Standard validation split (1-3 obstacles):** found at least 95%; mean error at most 0.2 px; identity at least
  95%; held 8 steps at least 95%; the agent found at least 95%; count right at least 95%. P37's detector reads 98.2%,
  0.093 px, 98.2% and 97.3% held.
- **Held-out set (4-5 obstacles):** found at least 90%, identity at least 90%, count right at least 90%. The bars are
  lower because touching discs are commoner there. P37's detector and the blob tracker are reported on it.
- Two rounds at most, one change a round. If P38 passes, P39 is set out with its own bars before any run. If it fails
  twice, that is recorded and you decide.

**7. What could defeat it, known beforehand:**
- One slot takes two touching discs, or two slots split one (the count shows it).
- The "nothing" slot takes the small discs, as P25's background did. Rebuilding from frame s is meant to prevent
  this, since the background costs nothing unowned.
- A slot's position is the centre of mass of soft attention, softer than P37's mask, so the error may exceed 0.2 px.
- Under a bar, only the forecast holds a slot, which may drift or let go.
- A window's first frame is bound from random slots with no history, and a wrong first binding may persist.
- The agent is unlike the obstacles (red), so it may be bound by colour. That is allowed, because the binding is
  learned, but it says nothing yet about telling "me" apart in a world where the agent looks like the rest.

**8. Order and compute:**
1. The sim's count range and the held-out data (minutes, CPU workers).
2. The code, with unit tests: positions are centres of mass, the masks sum to at most 1, gradients reach every slot,
   and scoring repeats exactly with a fixed seed.
3. A smoke run of 1,000 steps for the code and the speed. It is not scored, and its settings are not changed by what
   it shows unless it shows a fault (recorded if so).
4. Round 1: about 30 minutes of training plus the measures, under 45 minutes.

One GPU process, under 85% of the R9700's memory, as a systemd user service.

**Amended before round 1** (18 November, from the smoke's speed; STATUS):
- **The measured speed:** a step at batch 32 takes 0.62 s once the distance profile's gradient is a histogram. That
  change gives the same values and gradients, checked in float64. So 30 minutes would give 2,900 updates, under a
  third of P37's detector's 10,000.
- **Round 1 runs batch 16 for 10,000 steps**, about 52 minutes of training plus a few for the measures. That matches
  P37's updates and rebuilds 1.28 million frames, against P37's 640,000.
- **Why it may run past 45 minutes:** the run matches its reference's step count, as your rule allows.
- Everything else, and the bars, stand.

**Second amendment, before round 1** (18 November, from the second and third smokes; STATUS):
- **A fault on this machine, fixed:** a linear layer with 64 outputs over more than 2^19 rows returns wrong rows on
  this ROCm build. The per-pixel layers now run in blocks of 2^18 rows. The loss and every gradient were checked
  against the CPU, from the same draws.
- **What I had built differed from item 1, now corrected:**
  - **The masks:** I took each slot's mask from its attention, not decoded from its vector. The rebuilding then saw
    only the masks' sum, and in the third smoke all 8 slots fell on one point, each holding an even share of every
    disc. The masks are now decoded as item 1 says.
  - **The position term:** I replaced item 1's relative position encoding in the keys with a learned function of
    the distance to the slot's position (piecewise linear over 0-32 px). It does the same job for K x N values a
    frame, not K x N x 64. It now starts as -d^2 / (2 x 8^2) rather than flat. From a flat start every slot's first
    attention is the same, and nothing parts them. It is still learned from there.
- **Speed and length:** with the decoder, a step at batch 16 takes 0.43 s with TunableOp's matrix kernels during
  training (checked against the CPU; off for scoring). So 10,000 steps take about 72 minutes, plus about 3 for the
  measures. The reason for running past 45 minutes is the one given above: P37's update count.
- A fourth smoke of 1,000 steps checks this code end to end before round 1, on the same terms as before. The bars
  stand.

**Round 2** (set 18 November after round 1, before its run; STATUS):
- **Round 1 failed and was stopped at step 4,000** (stop rule). The decoded masks let the decoder draw each disc at
  an offset from slots that never moved off their random starting points, and the rebuilding went through a faint
  leak of frame t's features.
- **The one change:** each slot's mask is its attention (`masks='attention'`), as in the third smoke, with the
  profile's fall-off start kept.
  - With attention masks, the "nothing" has to take the background for the rebuilding to work, as it did in the
    third smoke (a mask of 0.001 off the discs).
  - With the fall-off start, each slot's attention keeps to the moving pixels nearest its position, so its position
    is their centre.
  - A slot with no moving pixels nearby holds nothing, so a slot is in use without a count being given.
- **What the change gives up:** the decoder's reason for one object a slot. Only the attention's competition, the
  locality and the carry now part the slots.
- **Length:** batch 16, 10,000 steps, about 52 minutes, P37's updates as before. The code is the third smoke's (CPU
  checks after the fix) plus the fourth smoke's profile start, so no further smoke is run.
- The bars stand. This is the last round P38 allows: if it fails, P38 is recorded and closed, and you decide.

### P38b. All-or-nothing masks in the rebuilding (approved 18 November, after P38; set out before any run)

**Closed 18 November: failed after two rounds** (STATUS).
- **Round 1** (all-or-nothing masks) was stopped at step 4,000: the masks marked a quarter to a half of each disc,
  and the 3 x 3 decoder painted the rest.
- **Round 2** (a per-pixel decoder) grew the masses to a disc's size by step 750, then collapsed near step 1,000 into
  a dead state. The masks were 1 everywhere on first frames and 0 on carried ones, with no gradient back.

**Why.**
- **Where P38 ended:** its round-2 slots went to the objects and followed them, but each held about 7 px of a 38 px
  disc and sat 2.3 px off centre.
- **The likely cause:** the rebuilding depended on its masks' learned level (halved, the error was 200 times
  larger). The mask and the feature map traded scale, so the mask cost shrank the masks without limit.
- **Why not normalise the features** (option 1 as first worded): that would move the same trade into the decoder,
  which can learn to amplify a faint mask's shift from the background.
- **The fix:** here the rebuilding takes each pixel from frame t only where the mask is over 0.5, and from frame s
  elsewhere. The gradient reaches the soft mask as if nothing were rounded (straight-through). A disc held at 0.3
  is then not rebuilt at all, so the masks have to cover whole discs. It is a standard trick with no number of the
  toy's own: 0.5 is the midpoint of a mask in [0, 1].

**The one change** against P38 round 2: `hard_masks` in `models.object_slots`.
- Everything else is as round 2: masks from the slot attention, the distance profile starting as a fall-off, batch
  16, 10,000 steps.
- The mask cost stays 0.02 x the soft mask's mean.

**Capability tested:** as P38. None of the three directly: finding every object (the agent included, without its
colour), keeping each through motion and under the bars, and not needing to be told how many there are. All three
capabilities need this.

**Measures and bars:** P38's items 3 and 6, unchanged, on the standard validation split and the held-out set of 4-5
obstacles.

**Before the run:**
- A unit test: the rebuilding's masks are exactly 0 or 1, and gradients reach the attention.
- The GPU against the CPU on one batch of the real shape, from the same draws.
- No separate smoke: the code is round 2's plus one rounding step, and its speed is known.
- Readings every 2,000 steps from checkpoints kept under their own names, as diagnosis only. The bars are read at
  step 10,000.

**Length:** about 46 minutes of training plus about 5 for the measures. That is over 45 minutes for P38's reason
(P37's update count).

**What could defeat it, known beforehand:**
- At the start every pixel's mask is about 0.9 (8 slots against one "nothing"), so rounding gives 1 everywhere and
  frame t is copied whole. The mask cost has to bring the background under 0.5 first. If it brings the discs under
  too, only the straight-through gradient brings them back.
- A disc's anti-aliased edge pixels are rounded one way or the other, so a small rebuilding error stays at the edges.
- The 2.3 px offset may have another cause than thin masks.

Two rounds at most, one change a round. If it fails, that is recorded and you decide.

**Round 2** (approved 18 November after round 1, before its run; STATUS):
- **Round 1 was stopped at step 4,000.** Its masks covered a quarter to a half of each disc. The decoder painted
  the rest: unmarked disc pixels were rebuilt almost as well as marked ones (0.0086 against 0.0060, and 1.90 if
  frame s were copied).
- **The one change:** the rebuilding's decoder sees each pixel alone. Its three convolutions become 1 x 1, keeping
  their widths. A disc pixel that is not marked then has only frame s's features, so it cannot be rebuilt, and every
  pixel that changed has to be marked. The feature map keeps its 3 x 3 convolutions, so a marked pixel still carries
  its own neighbourhood.
- **Kept from round 1:** the all-or-nothing masks, and everything else.
- **Length:** batch 16, 10,000 steps, at most about 46 minutes plus 5 for the measures (1 x 1 convolutions are
  cheaper).
- **Before the run:** the CPU check, and readings every 2,000 steps.
- **The bars stand.** If it fails, P38b closes and you decide.

### P38c. A per-pixel decoder with soft masks (approved 18 November, after P38b; set out before any run)

**Closed 19 November: failed after two rounds** (STATUS).
- **Round 1** ran 10,000 steps: whole-disc masks, found 25.3%, identity 69%, held 67%, count right 21%. Discs were
  shared between slots.
- **Round 2** (a boundary cost) was stopped at step 2,000: the sharing is soft (several slots at every pixel), which
  a boundary cost does not charge.

**Why.**
- **What P38b measured:** the cause of P38's thin masks. Its 3 x 3 decoder paints a disc from a marked part, so the
  mask cost shrinks the masks to markers.
- **What P38b round 2 showed:** with a per-pixel decoder the slots' masses grew to a disc's size (42 px by step 750).
  Then the run collapsed into a dead state: all-or-nothing masks of 1 on first frames and 0 on carried frames, with
  a saturated softmax that passes no gradient.
- **What P38c tests:** the per-pixel decoder alone, on the run that trained stably (P38 round 2, soft masks).

**The one change** against P38 round 2: `decoder_kernel=1` (the rebuilding's decoder sees each pixel alone).
Everything else is as P38 round 2:
- masks from the slot attention, soft;
- the distance profile starting as a fall-off;
- batch 16, 10,000 steps, the mask cost at 0.02.

**Capability tested:** as P38. None of the three directly: finding every object (the agent included, without its
colour), keeping each through motion and under the bars, and not needing to be told how many there are. All three
capabilities need this.

**Measures and bars:** P38's items 3 and 6, unchanged, on the standard validation split and the held-out set of 4-5
obstacles.

**Before and during the run:**
- The GPU against the CPU on one batch of the real shape.
- Checkpoints kept every 500 steps.
- Readings at steps 500, 1,000, 2,000, 4,000, 6,000 and 8,000, as diagnosis only. The bars are read at step 10,000.

**Length:** about 45 minutes of training plus about 5 for the measures (P38's reason for going past 45).

**What could defeat it, known beforehand:**
- With soft masks the mask and the feature map can again trade scale (P38 round 2's reading), though rounding them
  in P38b round 1 changed nothing.
- The collapse at the warm-up's peak may come from the per-pixel decoder rather than the rounding.

Two rounds at most, one change a round. If it fails, that is recorded and you decide.

**Round 2** (approved 19 November after round 1, before its run; STATUS):
- **Round 1** ran its 10,000 steps: found 25.3%, identity 69%, held 67%, count right 21%. The masks covered whole
  discs, but 57% of discs were shared by two or more slots. The largest holder then sat 1.45 px off centre; when one
  slot held a disc whole, 0.15 px.
- **The one change:** a boundary cost on the slots' masks. It is the total change of each slot's mask between
  neighbouring pixels (sideways and up-down), summed over the slots and averaged over pixels and frames, at weight
  0.02 (the mask cost's).
  - Splitting a disc between two slots adds a cut through it, about 2 x 7 px of edge. One slot holding two separate
    discs adds no edge, so the cost does not reward merging objects, as a cost on the number of slots would.
  - Its gradient shortens the cut until it reaches the disc's rim: "neighbouring pixels usually belong to the same
    object", a standard prior in segmentation, with no number of the toy's own.
- **What could defeat it:**
  - It also charges a mask's rim (about 22 px for a disc), so it pushes masks slightly smaller, as the mask cost
    does.
  - A split that is stable under the slot attention's competition may not be moved by a small cost.
- **Length:** as round 1, about 45 minutes plus 5 for the measures. Checkpoints every 500 steps, read at 500, 1,000,
  2,000, 4,000, 6,000 and 8,000. The CPU check before the run.
- **The bars stand.** If it fails, P38c closes and you decide.

### P38d. A cost on each pixel's sharing between slots (approved 19 November, after P38c; set out before any run)

**Stopped 19 November after its step-4,000 reading: failed** (STATUS).
- Soft sharing fell: the largest share of a disc pixel went from 0.42 to 0.80.
- But slots merged separate objects (54% of slots in use held two or more, a median 11 px apart), until 1.2 slots a
  frame held everything.
- The first of three failures in a row.

**Why.**
- **What P38c gave:** with a decoder that sees each pixel alone, the slots covered whole discs, found 25.3%,
  followed 69% over the history and counted right in 21% of frames.
- **What it measured:** what is left is soft sharing. Inside a disc, the largest one-slot share of a pixel had a
  median of 0.42. One slot led over the whole disc for 70% of discs, while others held part of every pixel.
- **Why the boundary cost failed:** it charges a division into parts, not this.
- **What P38d charges:** each pixel's sharing directly, as the entropy of its split among the slots.

**The one change** against P38c round 1: a sharing cost.
- For each pixel, take the slots' shares of its slot mass, p_k = A_k / sum_j A_j over the slots (the "nothing" left
  out), and their entropy H = -sum_k p_k log p_k.
- Weight it by the pixel's slot mass M (so the background, where M is about 0, does not count), and average over
  pixels and frames: mean(M x H).
- Its weight is 0.02, the mask cost's.
- **What it charges and what it does not:**
  - One slot holding a disc whole costs nothing. Two slots at 0.5 over it cost ln 2 a pixel.
  - One slot holding two separate discs costs nothing, so merges are not rewarded over separate slots, and neither
    are empty slots.
  - Its gradient moves each pixel's share towards the slot that already leads it.
- Everything else is as P38c round 1: masks from the slot attention, soft; the profile's fall-off start; the
  per-pixel decoder; batch 16, 10,000 steps.

**Capability tested:** as P38. None of the three directly: finding every object (the agent included, without its
colour), keeping each through motion and under the bars, and not needing to be told how many there are. All three
capabilities need this.

**Measures and bars:** P38's items 3 and 6, unchanged, on the standard validation split and the held-out set. Beside
them, the sharing check (`p38_sharing.py`) and the split check (`p38_split.py`) on the final model.

**Before and during the run:**
- A unit test of the cost's cases above.
- The GPU against the CPU on one batch of the real shape.
- Checkpoints every 500 steps, read at 500, 1,000, 2,000, 4,000, 6,000 and 8,000, as diagnosis only. The sharing
  check also runs at 2,000 and 4,000. The bars are read at step 10,000.

**Length:** about 45 minutes plus 5 for the measures (P38's reason for going past 45).

**What could defeat it, known beforehand:**
- Driving shares to one owner sharpens the competition between slots. That may slow slots that need to move to
  their objects.
- Where two objects touch, one pixel truly lies between owners, and the cost pushes it to one side.
- A division into parts (different owners on different pixels) is not charged. P38c showed it to be rare: one slot
  led the whole disc for 70% of discs.

Two rounds at most, one change a round. If it fails, that is recorded and you decide.

### P38e. Each slot's reach scaled by its own spread (19 November, after P38d; set out before any run; run without waiting, as you asked)

**Stopped 19 November after its step-4,000 reading: failed** (STATUS).
- Positions on the first frame were the best yet (0.36 px from the centre at step 2,000).
- But the first frame's masks almost vanished, and the carried frames' masks took over removing frame s's discs,
  growing with the gap.
- The second failure in a row.

**Why.**
- **What P38c and P38d measured:** half the slots in use held two or more objects, whose centres lay a median 11 px
  apart.
- **Why they could:** the learned distance profile barely moved from its start (-d^2 / 128), so a slot reaches 11
  px away almost unhindered (e^-1).
- **The change:** following Invariant Slot Attention's scale (Biza et al., ICML 2023; the PLAN cited only its
  translation), each slot also has a scale. It is its attention's spread: the square root of half the weighted mean
  squared distance from its position. The distance profile is read on the distance over that scale, not in pixels.
- **What that does:** a slot holding one disc (spread about 1.8 px) cannot reach a second disc 11 px away (6 of its
  own scales). A slot over a larger object widens with it. No pixel size of the toy's is written in.

**The one change** against P38c round 1 (the best run; P38d's sharing cost is not kept):
- **Scale-relative locality:** the profile is over 0-8 scales, starting as -u^2 / 2 (u = distance / scale).
- **The scale:** starts at 8 px on a window's first frame, so the start equals P38c's (-d^2 / 2 x 8^2). It is
  updated with the position each iteration and kept as it is from one frame to the next.
- **Bounds:** 0.5 px (half a pixel, the image's resolution) to 32 px (half the frame).
- Everything else is as P38c round 1.

**Capability tested:** as P38. None of the three directly: finding every object (the agent included, without its
colour), keeping each through motion and under the bars, and not needing to be told how many there are. All three
capabilities need this.

**Measures and bars:** P38's items 3 and 6, unchanged. Beside them, the split, sharing and merge checks
(`p38_split.py`, `p38_sharing.py`, `p38_merges.py`) at steps 2,000 and 4,000 and on the final model.

**Before and during the run:** unit tests, the CPU check, checkpoints every 500 steps, readings at 500, 1,000,
2,000, 4,000, 6,000 and 8,000.

**Length:** about 45 minutes plus 5 for the measures.

**What could defeat it, known beforehand:**
- A slot already holding two objects has a wide spread, which lets it keep both. Merging and holding one object are
  both stable, and the start decides.
- A disc partly under a bar has a narrower visible spread.
- Soft sharing (P38c's other failure) is not touched.

The second failure in a row would be counted if it fails.

### P38f. Rebuilding in both directions (19 November, after P38e; set out before any run; the third fix before the literature)

**Closed 19 November: failed, the third failure in a row** (STATUS).
- Each frame's masks covered its own discs, and merges fell at step 2,000. The best readings of any run came at
  step 4,000 (found 36.8%, held 8 steps 77%).
- By step 10,000 first-frame slots merged and shared again: found 18.5%, count right 34%.
- Iteration stops here for the literature review (docs/REVIEW_2026-11-19.md).

**Why.**
- **What P38e measured:** with scaled reach, the first frame's masks almost vanished (0.07 on its own discs at step
  4,000). Frame t's masks covered where frame s's discs had been as well as their own (0.49 there), since the
  rebuilding of t from s lets either frame's mask remove s's disc. The carried masks grew with the gap (208 to 468
  px a frame against 114 of disc), and the slots lost their objects.
- **What P38c showed:** each frame's masks covered only that frame's own discs (0.92-0.94).
- **The change:** frame s is also rebuilt from frame t, with the same masks. Each frame's masks must then cover
  that frame's own discs to paste them, so neither frame can hand the other its work. The two directions are
  treated alike, as P37's single mask network did by construction.

**The one change** against P38e: the rebuilding loss is the mean of rebuilding t from s (as before) and s from t:
F' <- (1 - M_t)(1 - M_s) F_t + M_s F_s, then the same decoder, against frame s. Everything else is as P38e, scaled
reach included.

**Capability tested, measures and bars:** as P38 (items 3 and 6, unchanged). Beside them, the edge, split, sharing
and merge checks at steps 2,000 and 4,000 and on the final model.

**Before and during the run:** unit tests, the CPU check, checkpoints every 500 steps, readings at 500, 1,000,
2,000, 4,000, 6,000 and 8,000.

**Length:** about 50 minutes plus 5 for the measures (the decoder runs twice; it is per-pixel and cheap).

**What could defeat it, known beforehand:**
- Soft sharing and merges (P38c's failures) are not touched by it.
- The first frame's thin scale may persist for another reason.

**If it fails,** that is the third failure in a row. I then stop iterating and go back to the literature from first
principles before anything else is built (your instruction of 19 November).

### P38g. Exclusive assignment in the slot attention (MESH) (approved 19 November, option A of docs/REVIEW_2026-11-19.md; set out before any run)

**Closed 19 November: failed** (STATUS).
- MESH made the sharing exclusive (a pixel's largest share 0.99) and the count nearly right through steps 2,000-6,000.
  Found reached 60.7% at step 4,000, the best of any P38 run.
- Slots still held parts of two discs, and after step 6,000 they merged whole objects. The final model has 2.0
  slots in use for 3.0 objects, and 48% of them hold two or more. Final: found 48.2%, held 8 steps 25%.
- B (moving layers) follows as P38h.

**Why** (the review, sections 2 and 3.1).
- Every run since P38c showed soft sharing, merging, or spare slots alike. These are the failures that Zhang et al.
  (ICML 2023) trace to slot attention's softmax over slots: alike slots are treated alike, so ties between identical
  objects are never broken.
- Their fix is in the assignment, not the loss. Each frame's attention is an optimal-transport plan with a capacity
  for each slot (Sinkhorn). The costs are then nudged by a few gradient steps on the plan's entropy, from tiny noise,
  so the plan comes out near-exclusive (MESH).
- P38d minimised the entropy as a loss with no capacity, and one slot took everything.

**The one change** against P38f: each frame's attention is MESH's transport plan, not a softmax at each pixel.
- **Rows and columns:** the plan's rows are the 4,096 pixels. Its columns are the "nothing" and the 8 slots. The
  costs are the negatives of P38f's logits: the query against the key, plus the distance profile.
- **Learned marginals, as in MESH's reference code** (github.com/davzha/MESH, `slot_attention.py`):
  - Each pixel's mass comes from an MLP of its features, as a softmax over the pixels.
  - Each slot's capacity comes from an MLP of its vector, as a softmax over the nothing and the slots. The nothing's
    is one learned number.
  - Both sides are scaled to a total of 9, the number of columns, as in MESH's.
  - A slot can learn a near-zero capacity and stay empty, so no count is given.
  - Both start uniform, as in MESH's.
- **Sinkhorn:** 5 iterations in log space.
- **MESH:** 4 steps of descent on the plan's entropy with respect to the costs.
  - Each step is 8, with the gradient normalised over each frame.
  - It starts from the costs plus noise of 0.001, drawn once a frame. Sinkhorn's warm start is reused between steps.
  - The adjusted costs pass the gradient on as if unadjusted (straight-through).
  - These are MESH's settings (`config/model/slot_attention/mesh.yaml`).
- **One departure from MESH's code:** the entropy steps run on a detached copy, so they also run in scoring, where
  there is no gradient. The gradient then passes through the final 5 Sinkhorn iterations only, not through the warm
  start.
- **Everything downstream is unchanged.** Each pixel's shares of the plan (each pixel's row normalised to 1) are the
  attention as before. They give the masks, the positions (centres of mass), the slot updates, the scales and the
  measures. Everything else is as P38f: two-way rebuilding, scaled reach, the per-pixel decoder and soft masks.

**What it should show if it works:**
- A disc pixel's largest one-slot share near 1, against 0.44 in P38f's final model.
- Fewer slots holding two or more objects, against 73% of first-frame slots in use.
- Spare slots empty, so the count is right more often.

**Capability tested, measures and bars:** as P38 (items 3 and 6, unchanged): none of the three directly, but all
three need it.
- The measures are read on fresh windows as before, with the whole-episode readings beside them. The review's
  first-frame question (fresh windows or carried slots) is still yours, and the bars do not change without your word.
- Beside them: the edge, split, sharing and merge checks at steps 2,000 and 4,000 and on the final model.

**Before and during the run:**
- Unit tests: the plan's marginals hold; the entropy falls; a tie between identical slots is broken; every parameter
  learns; scoring repeats.
- The CPU check, run with the noise off on both devices so that the draws match.
- A smoke of 200 steps for speed and memory only.
- Checkpoints every 500 steps, and readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000. The run stops at a reading
  once the answer is clear (the stop rule).

**Length:** P38f's 10,000 steps at batch 16, about 50 minutes plus 5 for the measures, if the smoke shows MESH adds
little. That is past 45 minutes for the reason every P38 rung gave: the same steps as P37 and P38-P38f, so the readings
compare. If the smoke puts the run past 70 minutes, the length is recorded here before the launch.

**Recorded before the launch** (19 November, from the checks and smokes; STATUS):
- **The CPU check passes:** the loss is equal, and every gradient is within 1.6e-4, with the noise off on both
  devices.
- **Length:** a step takes 0.40 s against P38f's 0.30 s, with a 3.4 GB peak. So 10,000 steps take about 67 minutes,
  plus about 5 for the measures: about 72 in all. The reason for running past 45 minutes is the one above.
- **The uniform start recovers:**
  - At first the slots took the whole frame (mask mean 0.9998 at step 250). That is the trivial rebuild, with frame
    t pasted everywhere.
  - On the real schedule the mask cost brought it down to 0.15 by step 800, with the largest slot at 96 px and
    still falling.
  - P38f was at 0.05 by step 250, so P38g starts about 600 steps behind. Nothing is changed for it.
- **A risk measured on a constructed case:**
  - Take two identical slots at one point between two identical discs on a 64 x 64 frame. One call at MESH's
    settings (4 steps of 8) parts their shares by at most 0.02-0.05.
  - 64 steps part them only to 0.56/0.44.
  - The step is normalised over the whole frame, and the discs are about 2% of it, so most of the step goes to the
    background.
  - Whether training uses the small asymmetry, as MESH's paper reports, is what the run shows. The step size is
    MESH's and is not changed here.

**What could defeat it, known beforehand:**
- The grouping signal is unchanged (review, section 2). A slot that holds two discs exclusively still rebuilds them,
  and its capacity is learned, so it can learn to hold two.
- At the uniform start every column must take a ninth of the frame (455 px), so slots start on territories, not
  objects, until the marginals learn.
- The near-hard plan passes a weaker gradient (straight-through).

**If it fails,** B (moving layers, approved with A on 19 November) is set out here before its run. P38g is the first
failure counted since the review.

### P38h. Moving layers: each slot's share of frame s moved by its own displacement (approved 19 November with P38g, option B of docs/REVIEW_2026-11-19.md; set out before any run)

**Closed 19 November: failed, but the best learned slots of any run** (STATUS).
- Found 79.1%, identity 86%, held 8 steps 75%, the agent 66% without its colour, count right 51%, error 0.40 px.
  On the held-out set of 4-5 obstacles: found 80%, held 86%.
- Merges fell to 15% of slots in use, and the largest holder sits 0.46 px from the centre.
- Left: duplicate slots sharing one disc (54% of objects), masks shrinking under the in-use mark, drift past the
  9-frame training window (carried masks grow about 10% a frame from frame 9), and a weak first frame.
- The second failure since the review; back to you before anything else is built.

**Why** (the review, sections 2 and 3.4; P38g's checks).
- **What P38g fixed:** MESH's capacities made the sharing near-exclusive and the count nearly right, with about one
  disc's capacity a slot. Found reached 60.7% at step 4,000, with 3.2 slots in use for 3.0 objects.
- **What it did not fix:** which pixels a slot takes. A slot of one disc's capacity often held parts of two
  neighbouring discs (36% of slots in use at step 4,000). After step 6,000 the slots merged whole
  objects: 48% of the final model's first-frame slots hold two or more, a median 15.3 px apart, each exclusively.
- **The cause, named in the review:** the rebuilding pastes frame t's features inside the masks, so two discs and
  one blob of both rebuild equally well. Nothing says which pixels belong together.
- **The first-principles signal is common fate:** pixels that move together belong together. If each slot's layer
  of frame s must be moved by the slot's own displacement to rebuild frame t, then a slot over two objects moving
  differently cannot rebuild both. A slot's position must also track its object to sub-pixel precision for the
  moved layer to land.

**The one change** against P38g: the rebuilding (`rebuild='move'`).
- Frame t is rebuilt from the window's first frame s by moving each slot's layer: its share of s times s's
  features, moved by p_t - p_s, the slot's own position change (bilinear, zero outside the frame). The slots' layers
  are summed.
- Where no moved layer lands, the background is s's features, and t's where s's objects were (what their moving
  away uncovers): F <- sum_k warp(m_k,s F_s) + (1 - W)((1 - M_s) F_s + M_s F_t), with W the moved masks' sum.
- Both directions as P38f-P38g: s from each t with t's layers moved by p_s - p_t.
- Everything else is as P38g: MESH's assignment, scaled reach, the per-pixel decoder, soft masks and the mask
  cost.
- No labels, colours or counts, and no new loss.

**What it should show if it works:** fewer slots holding two or more objects (against P38g's 36% at step 4,000 and 48% at the end), the
largest holder nearer the centre, and with them found, identity and held 8 steps up.

**Capability tested, measures and bars:** as P38 (items 3 and 6, unchanged): none of the three directly, but all
three need it. The motion each slot must explain is the agent's action effect (capability 1), the obstacles'
response (2) and their own motion (3), but the measures here are the slots', not the forecasts'. The edge, split,
sharing and merge checks at steps 2,000 and 4,000 and on the final model.

**Before and during the run:**
- Unit tests: a translated disc is rebuilt exactly in both directions, and not with no motion; a slot over two discs
  moving apart cannot rebuild them, and two slots can; the gradient reaches the positions; every parameter learns.
- The CPU check (noise off on both devices), and a smoke for speed and memory.
- Checkpoints every 500 steps, readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000; the stop rule.

**Length:** 10,000 steps at batch 16, as every P38 rung, so the readings compare.
- A step takes 0.59 s against P38g's 0.40, since the warp runs in both directions. So 10,000 steps take about 98
  minutes, plus 5 for the measures.
- That is past 45 minutes for the reason every P38 rung gave: the same steps, so the readings compare. The stop
  rule ends it early at a reading once the answer is clear.
- **The CPU check:**
  - The whole loss is equal on both devices (0.0624905). With the warp's displacement detached, every gradient
    agrees within 8.3e-4.
  - With it attached, the carry's step differs by 11%. The bilinear warp's gradient jumps at pixel lines, and a
    slot that hardly moves has its sample points on them, so the two devices take opposite one-sided gradients.
  - `grid_sample` on its own matches float64 on the CPU everywhere except within 1e-4 of a pixel line: 3 to 13 of
    4.2 million points, the same jump. This is not a fault; both sides are valid one-sided gradients, as at a ReLU's
    kink.

**What could defeat it, known beforehand:**
- Rigid translation fits discs; walkers that deform would need affine or per-slot flow (later).
- A split of one rigidly moving object between two slots is not charged: both halves move alike.
- A slot could fling a large layer out of the frame so that the uncovered term pastes frame t: the same economics
  as pasting today, held by the mask cost.
- Objects entering the frame between s and t cannot be rebuilt from s.
- The window's first frame is still bound from random slots.

**If it fails,** that is the second failure since the review (P38g, P38h). I record it and come back to you with the
results before anything else is built, since A and B were what you approved.

### P38i. Slots trained as they are run: carried through whole episodes (approved 19 November, option 1 after P38h; set out before any run)

**Closed 19 November: stopped at step 2,000, failed** (STATUS).
- The drift is gone: the slots' total mask stays flat across the episode.
- But carried spare slots moved onto the objects, so every disc was spread over several slots and none reached the
  in-use mark (0.01 a frame at step 2,000). Found was 0.0% carried and 0.6% on fresh windows, and the rebuilding
  stalled.
- Option 2 follows as P38j.

**The measurement changes, by your decision of 19 November** ("continuously").
- From P38i on, the bars (P38's item 6, values unchanged) are read on slots carried continuously through each
  validation episode. Fresh slots start at the episode's frame 0 only, as a robot would run them.
- The measures are taken at the same moments and frames as before. This is the bench's "whole episodes" row,
  until now a diagnosis.
- Fresh windows (the old reading) are reported beside.
- **On this reading P38h scores found 11.3%,** against 79.1% on fresh windows. Its carried masks grow about 10% a
  frame from frame 9 (STATUS), so its slots lose their objects by frame 16.

**Why** (P38h's drift).
- Training windows were 9 frames, so nothing ever asked the slots to stay right beyond 8 carried steps.
- The measured horizon is now the whole episode (100 frames). Backpropagating through 100-frame windows would cost
  about 11 times a step.

**The one change** against P38h: training carries the slots as they are run (`carried=true`).
- Each sweep draws 16 episodes and walks them from frame 0 in 11 consecutive windows of 9 frames (frames 0-8,
  9-17, up to 90-98).
- Each window's slots continue from the last window's final slots, positions and scales. The carry uses the action
  between them, and the gradient is cut at the boundary (truncated backpropagation through time).
- Fresh slots start only at an episode's frame 0.
- Each window is rebuilt from its own first frame as before, with moving layers, both ways.
- A step costs the same as before. Everything else is as P38h.

**What it should show if it works:**
- The slots' total mask stays flat across the episode, against P38h's 80 px at frames 1-9 and 1,400 px at frames
  50-99.
- Found holds from frame 10 on.
- The carried reading approaches P38h's fresh-window one (found 79%, identity 86%).

**Capability tested, measures and bars:** as P38 (items 3 and 6, values unchanged), now read on continuously carried
slots. None of the three directly, but all three need it: a world model's slots have to stay on their objects for as
long as it runs.
- Beside the bars: fresh windows, found and the slots' total mask by part of the episode, and the edge, split,
  sharing and merge checks at steps 2,000 and 4,000 and on the final model.

**Before and during the run:**
- Unit tests: a sweep walks an episode in whole windows from frame 0; a carried window continues the last slots,
  with no gradient into them.
- The CPU check on a carried window, with the noise off and the warp's displacement detached as in P38h:
  - The loss is equal on both devices, and every gradient agrees within 8.2e-4.
  - Only the fresh-slot draw (`mu`, `log_sigma`) gets no gradient, as expected in a carried window.
- A 50-step smoke across four sweeps.
- A new checker (`outputs/learned_slots/diagnosis/p38i_checks.py`), tried on P38h's step 8,000. It reproduced the
  fresh-window reading (found 81.3%), and carried it read found 13.4%.
- Checkpoints every 500 steps, readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000, and the stop rule.

**Length:** 0.59 s a step as P38h, so about 98 minutes plus 3 for the measures. That is past 45 minutes for the
reason every P38 rung gave: 10,000 steps, so the readings compare.

**What could defeat it, known beforehand:**
- Only 1 window in 11 starts fresh, so the first frame's binding gets an eleventh of the practice it had. P38h's
  weakest frame was the first (found 68%).
- Consecutive steps see the same 16 episodes, so the gradients are correlated within a sweep.
- The boundary pair (the last frame of one window to the first of the next) is never rebuilt.
- P38h's duplicates (two slots on one disc) are not touched: that is option 2, next if this fails.

**If it fails,** option 2 (a MESH step normalised per pixel, approved with this one) is set out here before its run.

### P38j. A cost on the number of slots in use (approved 19 November, in place of option 2; set out before any run)

**Closed 19 November: stopped at step 1,000, failed** (STATUS).
- Every slot was empty by step 500. The weight's slope at an empty slot (5e-4 a pixel) exceeded what the rebuilding
  gains for each pixel of a moving disc a slot takes (4.2e-4), so the empty state trapped every slot.
- The idea is untested.

**Round 2** (approved 19 November, set out before its run; the one retry the rules allow):
- **The one change:** the weight is 1e-4, derived from the marginal rule round 1 broke.
  - The cost's slope at an empty slot (the weight, a pixel) must sit below what the rebuilding gains for each pixel
    of a moving disc a slot takes (4.2e-4, from the same measurement as round 1). 1e-4 is a quarter of it.
  - A slot on a moving disc can then grow, while pixels with no motion to explain still cost a slot more than they
    give back (the mask cost's slope there is 0.02 / 4,096 = 4.9e-6 a pixel; the slot cost's is 1e-4).
- **What it gives up:** the push to fold a duplicate into its partner is a fifth of round 1's. Two duplicates of 19
  px each sit at a balance that only an asymmetry tips.
- **Unchanged:** everything else, the bars and the readings.
- **The CPU check is not repeated:** the code is round 1's, which passed, and only a number changes.
- About 98 minutes plus 3. If it fails, I come back to you with AdaSlot's keep-or-drop decisions, the slot
  curriculum and the frozen-encoder probe.
- **Closed 19 November: round 2 stopped at step 2,000, failed** (STATUS): the same collapse. Carried slots emptied,
  and only a sweep's first window kept any. P38j closes after both rounds.

**Why** (P38h, P38i, and the check of option 2 in STATUS).
- In P38h, 54% of objects were held by two slots at once. Carried training (P38i) made that universal: spare slots
  moved onto the objects, and every disc was spread over several slots under the in-use mark.
- A stronger MESH step (option 2) would only make each split hard. Duplicates' capacities are near-equal, and
  nothing in the objective prefers one slot to two for a disc. So option 2 was not built.
- Splitting one object between two slots needs a cost, as in AdaSlot (Fan et al., CVPR 2024), which penalises the
  number of slots kept.
- Such a cost rewarded merges in P38d, when the rebuilding could not tell two objects from one. The moving layers
  now charge a merge of objects that move differently, so the cost can safely prefer fewer slots.

**The one change** against P38i: the loss gains `slot_cost_weight` x the sum over slots of log(1 + the slot's mass
in px), averaged over frames (`training.object_slots.slot_cost`).
- It is concave, so one slot holding a disc costs less than two holding half each (log 39 against 2 log 20). An
  empty slot costs nothing, and its gradient there is the steepest.
- The unit is the pixel, the image's own, with no object size given.
- **The weight, 5e-4, is set from the toy's own scale before the run.**
  - Explaining no motion at all costs the rebuilding 0.047, or 0.016 for each of the 2.9 moving objects a window
    (the mean over gaps 1-8, measured on 400 training windows).
  - A slot holding one disc (log 39 = 3.7) then costs 0.0018 a frame, about a ninth of what leaving the disc
    unexplained would cost.
  - Merging two discs saves 0.0015 a frame, against a rebuild penalty roughly 20 times larger when they move apart.
    Splitting a disc in two costs 0.0012 a frame more than one slot.
- Everything else is as P38i: carried training, moving layers, MESH, both directions. The bars are read on carried
  slots.

**What it should show if it works:** fewer objects held by two or more slots (P38h 54%, P38i 63%), slots in use
near the objects' count, found and the count up on the carried reading, and the carried masks still flat across the
episode.

**Capability tested, measures and bars:** as P38i (P38's items 3 and 6, values unchanged, read on continuously
carried slots). The edge, split, sharing and merge checks at steps 2,000 and 4,000 and on the final model.

**Before and during the run:**
- Unit tests: the cost charges a split disc and not an empty slot, and is steepest at an empty one. 24 pass.
- The CPU check on a carried window with the cost:
  - The loss is equal on both devices (0.0735377 against 0.0735378).
  - Every gradient agrees within 3.1e-3, on the carry's step. That is higher than P38i's 8.2e-4, but far from the
    machine faults' errors of order 1.
- A 50-step smoke: 0.58 s a step.
- Readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000, and the stop rule.

**Length:** about 98 minutes plus 3 for the measures, past 45 for the reason every P38 rung gave: 10,000 steps, so
the readings compare.

**What could defeat it, known beforehand:**
- Touching discs that move alike can merge, since the moving layers do not charge that.
- An object moving slowly may be left to the nothing: at a gap of 1 frame, an unexplained object costs only about
  0.005, under three times a slot's cost.
- Spare slots carried onto objects must still be pushed off them. The cost favours emptying them, but whether
  training finds that is what the run shows.
- The weight is one number, set from the toy's scale; it is not tuned on the run.

**If it fails,** I record it and come back to you with the slot curriculum (SlotCurri) and the frozen-encoder probe
as the next options.

### P38k. Bind first, then carry: P38i's training started from P38h's model (approved 19 November, option A of docs/REVIEW_2026-11-19_second.md; set out before any run)

**Why** (the second review, section 2, measured):
- **P38i** trained carried slots from scratch. They never learned to bind: right after frame 0 they left the objects
  (3.8 slots near objects, then 1.0), and all 8 shared the discs' pixels evenly. That is SAVi's degenerate regions.
- **P38h**, trained on fresh windows, binds: found 79% on fresh windows, with 6.6-7.2 of its slots on objects. But
  carried past its 9-frame window its masks grow without bound (found 11% carried).
- **SAVi's own recipe:** learn on short clips, run on long ones.

**The one change** against P38i: training starts from P38h's final model (`start_from`, its `slots.pt`), not from
scratch.
- The model settings are the same and checked on loading.
- The optimiser and the schedule start afresh: 1,000 steps of warm-up from zero, then cosine over 10,000 steps.
- Everything else is P38i: carried training through whole episodes, moving layers, MESH, both directions, no slot
  cost.
- Taken with P38h, this is two stages: 10,000 steps on fresh windows, then 10,000 carried.

**What it should show if it works:**
- P38h's binding kept (slots on objects from frame 0) and P38i's flat masks across the episode.
- The carried reading rising towards P38h's fresh-window one (found 79%, identity 86%).
- P38h's duplicates will probably remain (2.3 slots an object). Option B (CMA) is for them.

**Capability tested, measures and bars:** as P38i (P38's items 3 and 6, values unchanged, read on continuously
carried slots). The checks at steps 2,000 and 4,000 and on the final model, plus the drift measure
(`p38i_drift.py`).

**Before and during the run:**
- A unit test: the start loads only a run with the same settings. 25 tests pass.
- **The CPU check is not repeated:** no new computation, only a loaded start; P38i's carried path passed it.
- A 44-step smoke from P38h's start: its logged windows, at the ends of episodes, begin from P38h's drifted masks
  (300-450 px a slot), which is what this training must correct.
- Readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000, and the stop rule.

**Length:** about 98 minutes plus 3, past 45 for the reason every P38 rung gave.

**What could defeat it, known beforehand:**
- The fresh warm-up climbs to the full learning rate (4e-4) by step 1,000, and that may knock P38h's binding loose.
- One window in eleven starts fresh, so the first frame's binding gets less practice than in P38h.
- Duplicates (above).

**If it fails,** B (CMA, approved with A in the review's order) is set out here before its run.

**Round 1 closed 19 November: stopped at step 2,000** (STATUS).
- It worked until the learning rate peaked: carried found 23%, identity 81%, held 66%, with the masks flat across
  the episode, at step 1,000.
- At the full rate (4e-4) P38h's binding broke: fresh windows fell to 25% found by step 2,000.

**Round 2** (set out 19 November before its run; the one retry of a setting the rules allow):
- **The one change:** the learning rate is 4e-5, a tenth of the first stage's, the usual rate for fine-tuning a
  trained model. The schedule's shape is unchanged: 1,000 steps of warm-up, then cosine to step 10,000.
- **Why this and not CMA:** round 1's measured cause is the rate. The binding held at 3e-4 and below and broke as
  the rate reached 4e-4 (6 slots in use at step 750, none at step 1,250). The duplicates CMA targets were there
  before and after.
- Everything else, the bars and the readings are unchanged. If it fails, B (CMA) is set out here before its run.
- **Closed 19 November: round 2 ran to step 10,000, failed** (STATUS).
  - The best carried slots so far: found 29.5%, held 52%. Fresh windows 81%, held-out 84%.
  - Duplicates (2.3 slots an object), and objects lost between frames 20 and 50. B (CMA) follows as P38l.

### P38l. Competition-modulated aggregation against duplicate slots (19 November, option B of docs/REVIEW_2026-11-19_second.md; set out before any run)

Approved with P38k: the choice said "CMA comes next if duplicates remain", and they do.

**Why** (P38k round 2's checks, STATUS):
- Every model since P38h starts with 2.3-2.6 slots on each object. 69% of objects are held by two or more slots, so
  the count reads too many in 73% of frames.
- Each slot's update uses its attention renormalised over the pixels, so a slot holding almost nothing still moves
  all the way onto an object. Dual-State Slot Attention (arXiv 2606.12601) names this: renormalisation "can amplify
  weakly attending slots, allowing them to absorb tokens from other objects".

**The one change** against P38k round 2: competition-modulated aggregation (CMA), Dual-State's equation 5, at its
reference α = 0.5 (`cma_alpha`).
- Each slot's renormalised weights are multiplied by its raw share at each pixel to the power 0.5, and not
  renormalised again.
- They feed its vector's update, and its position moves towards its centre of mass by the same amount:
  p <- (1 - sum w) p + sum w c. A slot holding its pixels whole moves fully, as before; a slot holding a sliver
  barely moves (unit test: under 2% of the way).
- The masses, the scales and everything downstream are unchanged.
- It starts from P38h's model as P38k did (no parameters are added; the loader allows only `cma_alpha` to differ),
  with carried training at 4e-5. Everything else is P38k round 2.

**What it should show if it works:**
- Fewer slots on each object at the start (P38k: 2.3) and fewer objects held by two or more slots (69%).
- The count right more often, carried (18%).
- Found and identity carried at least P38k round 2's (29.5%, 76%).

**Capability tested, measures and bars:** as P38k (P38's items 3 and 6, values unchanged, read on continuously
carried slots). The checks and the drift measure at the end, and at steps 2,000 and 4,000 if the GPU allows.

**Before and during the run:**
- 27 unit tests pass. They check that a whole holder moves to its centre of mass and a sliver barely moves, that
  CMA's attention learns everywhere, and that the loader allows only named settings to differ.
- **The CPU check on a carried window with CMA:** the loss is equal on both devices, and every gradient agrees within
  3.4e-4.
- A 24-step smoke from P38h's start.
- Readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000, and the stop rule.

**Length:** 0.59 s a step, so about 98 minutes plus 2, past 45 for the reason every P38 rung gave.

**What could defeat it, known beforehand:**
- Duplicates at an even split (each holding half) both have a raw share near 0.5, so both still move (0.71 of the
  way). CMA stops slivers being pulled in; it does not part an even tie.
- A slot sharing a disc moves only part of the way to its centre, which may cost precision.
- P38h's weights were trained without CMA, so the start is off by the change, at a low learning rate.
- The loss of objects between frames 20 and 50 is not targeted.

**If it fails,** I record it and come back to you. The next candidate is SAVi's 2 attention iterations a carried frame,
for the late loss.

**Round 1 closed 19 November: stopped at step 2,000** (STATUS).
- CMA parted the duplicates: one slot to each object at frame 0, against 2.3.
- But my extension of it to the position step let carried positions run away out of the frame.
- Separately, P38k's late loss is measured: its scales grow from about 1 to 15 px by frame 59.

**Round 2** (approved 19 November, "keep in frame"; set out before its run; the one retry):
- **The one change** (`cma_in_frame`): CMA's damped position step is kept, since it parted the duplicates. What a
  centre of mass gave for free is restored:
  - each position is clamped inside the image (0-64 px);
  - each slot's scale is its attention's spread about its own centre of mass, not about its lagging position.
  - Without CMA a position is its centre of mass, so neither changes anything there (tested). Round 1's code stays
    reproducible with the setting off.
- **Before the run:** 28 unit tests pass, including one where a slot carried in at (200, -50) comes back inside the
  image with its scale about its centre of mass. The CPU check passes: the loss is equal, and the gradients agree
  within 3.0e-4. A 16-step smoke ran.
- **Not targeted:** P38k's scale growth (1 to 15 px by frame 59), which round 2 may still show.
- Everything else, the bars and the readings are round 1's. About 98 minutes plus 2. If it fails, back to you.
- **Closed 19 November: round 2 stopped at step 4,000, failed** (STATUS).
  - Carried found 28.8%, identity 84%, held 64%, count 45%: level with P38k round 2 on found, and the best on the
    rest.
  - The ceiling in both is the scales' growth (1.5 to 17 px between frames 20 and 50).

### P38m. A fixed reach in pixels: scale-relative locality removed (approved 19 November, after P38l; set out before any run)

**Why** (P38k round 2 and P38l round 2, measured, STATUS):
- In both runs the carried slots' scales grow from about 1.5 px to 17 px between frames 20 and 50, after which the
  slots lose their objects.
- The loop: each slot's scale sets its attention's reach (P38e's scale-relative locality), the attention's spread
  sets the next scale, and once it grows it does not come back.
- P38e added the scale to put slots on centre, before the moving layers existed. The moving layers now tie a slot's
  position to its object's motion (P38h: holders 0.46 px from the centre).
- Removing the scale takes out the loop and one hand-designed part.

**The one change** against P38l round 2: `scale_locality` off.
- Each slot's reach is the learned profile over distance in pixels (0-32 px, starting as -d^2 / (2 x 8^2)), as in
  P38-P38d.
- Nothing is carried but each slot's vector and position.

**Two stages, since P38h's weights were trained with scales and do not fit** (P38h then P38k's recipe, retrained):
1. Stage 1 (`slots_s0_p38m_s1`): 10,000 steps on fresh windows at 4e-4.
2. Stage 2 (`slots_s0_p38m_s2`): 10,000 steps carried through whole episodes, from stage 1's model, at 4e-5.

Everything else is P38l round 2: MESH, moving layers, both directions, and CMA with positions kept in the image.

**Capability tested, measures and bars:** as P38 (items 3 and 6, values unchanged, read on continuously carried
slots, at the end of stage 2). Stage 1 is scored too, fresh and carried, against P38h. The drift and scale checks
(`p38i_drift.py`, `p38l_scales.py`) on each stage's final model.

**What it should show if it works:**
- No growth of the slots' reach across the episode, so carried found stays up past frame 20 (P38k round 2: 70% at
  frames 20-29, 1% at 50-99).
- Carried found above P38k round 2's 29.5%.

**Before and during the run:**
- The CPU check with this configuration on a carried window: the loss is equal on both devices, and the gradients
  agree within 2.3e-4. 0.58 s a step.
- Readings at 500, 1,000, 2,000, 4,000, 6,000 and 8,000 in each stage, and the stop rule: a stage-1 failure to bind
  stops the run before stage 2.

**Length:** about 3 hours 25 minutes: two stages of about 98 minutes, plus 3 for each stage's measures. Each stage is
the 10,000 steps every P38 rung has used, so its readings compare; the two together are P38h's and P38k's recipe.

**What could defeat it, known beforehand:**
- Without the scale, slots may sit less precisely on centre, as before P38e: the error bar is 0.2 px, and P38l
  read 0.58.
- A fixed reach can let one slot hold two neighbouring discs. The moving layers charge that when they move apart.
- CMA's slower first binding (fresh-window identity 47% in P38l) remains.

**If it fails,** I record it and come back to you.

**Gate, added 19 November while stage 1 runs** (your prompt to avoid tweaking heuristics; the ledger in STATUS):
- P38m counts as progress only if stage 2 clearly beats the best carried readings: found above 32%, and held 8
  steps above 79%.
- If not, the attention-mechanism line stops, and the first-principles reassessment (being written meanwhile)
  decides what follows.
- **Closed 19 November: stopped in stage 1 after step 4,000** (STATUS). The root cause of the carried ceiling turned
  out to be an unbounded slot state. With it bounded at inference, P38m's model reads 40.3% carried against P38h's
  86.6%.

### P38n. Re-detection in training: every carried frame gets 3 attention passes (approved 19 November, option A of docs/REVIEW_2026-11-19_third.md; set out before any run)

**Superseded 19 November, not run.**
- You switched the queue to the world model's loss.
- The root cause of the carried ceiling then turned out to be an unbounded slot state, not missing re-detection.
  Bounded, three passes are worse than one (STATUS).

**Why** (the third review):
- Trackers that work detect, associate and persist. Carried slots never re-detected: one attention pass corrected
  each frame, so errors only accumulated, and eight rungs hit the same ceiling.
- Given 3 passes a carried frame at inference, with no retraining, P38k round 2's model read carried found 46.3%,
  flat to frame 99. That is the best of any run (the ledger's best was 32%). But identity fell from 76% to 38%,
  because nothing had trained the slots to keep identities while re-binding.
- SAVi's predictor-corrector re-binds every frame, in training as in use.

**The one change** against P38k round 2: `iterations` = 3, so every carried frame gets the 3 passes a fresh window's
first frame gets.
- Training then asks the carry to hand the re-detection slots it can re-bind to the same objects. That is
  association, learned.
- It starts from P38h's model as P38k round 2 did (the loader allows `iterations` to differ; no parameters change),
  with carried training through whole episodes at 4e-5 for 10,000 steps.
- Everything else is P38k round 2: MESH, moving layers, both directions, scale-relative reach, no CMA.

**The world model's loss** (your approval: "use the world model's loss if advantageous") is the next rung, not this
one. It is added once this one shows how far training with re-detection recovers identity, so its own effect can
be measured.

**The gate** (the ledger): progress only if carried found clearly beats 32% **and** held 8 steps beats 79%. Identity
has to come back for the second.

**Capability tested, measures and bars:** as P38 (items 3 and 6, values unchanged, read on continuously carried
slots). The drift, scale and re-detection checks on the final model.

**Before the run:** a CPU check with 3 passes a carried frame, a smoke for speed, readings at 500, 1,000, 2,000,
4,000, 6,000 and 8,000, and the stop rule.

**Length:** set by the smoke. Each carried frame does three passes of MESH's attention, so a step costs perhaps 1.5
times P38k's (about 2.5 hours). That is past 45 minutes for the reason every P38 rung gave: 10,000 steps, so the
readings compare.

**What could defeat it, known beforehand:**
- Re-binding may keep swapping identities even when trained for it, since the rebuilding still asks nothing about
  identity. That is where the world model's loss comes in.
- Scale-relative reach is still on. With re-detection the late masks stayed flat at inference (120 px over frames
  50-99), but training may differ.
- Duplicates (2.3 slots an object) are not targeted.

**If it fails the gate,** the next rung adds the world model's latent prediction loss (P39's) if association is what
fails. Otherwise I come back to you.

### P39. The world model's loss on bounded slots (approved 19 November: "Approved switch to queue 2", "use the world model's loss if advantageous"; set out before any run)

**Where it starts** (STATUS, "The root cause of the carried ceiling"):
- Carried slot vectors grew about twentyfold every 9 frames, and the predictor's forecasts with them.
- With each vector rescaled to a fixed size, P38h's model reads carried found 86.6%, error 0.39 px, identity 79%,
  held 8 steps 82%, the agent 78% and count right 73%, flat to frame 99. That is the ledger's best, at inference
  only.
- Re-detection (3 passes) is worse once the state is bounded, so P39 uses 1 pass.

**What P39 is:**
- The JEPA's latent prediction loss (`latent_loss`). It compares the predictor's forecast of each frame's slots,
  vectors and positions, with what slot attention then settles on in that frame.
  - The target gets no gradient.
  - Each part is scaled by the target's own spread.
  - Each slot is weighted by the mass it holds, so empty slots do not count.
- It is trained with the rebuilding, which stays as the anchor that keeps slots bound (P35's lesson).
- **Weight:** 0.046, set by the balance rule before the run: the latent term equals the rebuild term at the start
  (0.170 against 0.0079 on 6 batches of P38h's training windows, bounded; `p39_balance.py`).

**Two runs, so that "if advantageous" is measured, not assumed:**
1. **P39** (`slots_s0_p39`): P38h's model with the bounded state (`state_size` 3.59, P38h's own typical size), plus
   the latent loss.
2. **P39a** (`slots_s0_p39a`): the same without the latent loss. It separates what training with the bounded state
   does from what the world model's loss adds.
- Each fine-tunes P38h's model on fresh windows as P38h trained: 10,000 steps at 4e-5, both directions, the start
  checked by the loader with only `state_size` allowed to differ.
- They run one after the other, about 100 minutes each.

**Capability tested, measures and bars:** as P38 (items 3 and 6, values unchanged, read on continuously carried
slots). The latent loss also starts what P39 was always for: a predictor trained to forecast the slots, which the
three capabilities need (action effects, responses, obstacles' own motion).

**The gate** (the ledger): progress only if P39 beats P38h with the bounded state at inference (found 86.6%, held 8
82%). **"Advantageous"** means P39 beats P39a on the bars' reading, chiefly identity and held 8.

**Before the runs:**
- 31 unit tests pass. They cover the bounded state, the forecasts' outputs, and the latent loss: zero for exact
  forecasts, empty slots ignored, the target without gradient.
- The CPU check of this configuration on a carried window: the loss is equal on both devices, and the gradients
  agree within 6.6e-4. 0.59 s a step.

**What could defeat it, known beforehand:**
- The prediction loss may reward predictability over binding, as in P35. The rebuilding's anchor and the balance
  weight are meant to prevent it.
- Fine-tuning at 4e-5 may move little in 10,000 steps.
- Detection quality (duplicates, 0.39 px, the count) is not targeted by either run.

**If P39 is not advantageous,** P39a's training, if it beats the inference-only reading, becomes the slots of record,
and the world model's loss is revisited with your input.

**Closed 19 November: stopped at step 2,000, failed** (STATUS).
- Identity and held 8 steps were the best carried readings at step 1,000 (88%, 85%), but every measure fell below
  the gate by step 2,000.
- P39a was replaced by P40.

### P40. The jointly trained world model: Q3's predictor on the learned slots (approved 19 November in place of P39a; set out before any run)

**Why.**
- The predictor so far is the Carry: 1 block, width 64, no history, 88 thousand parameters. It was built to seed
  each frame's slot attention.
- Q3, the object-token JEPA that met all eight recipe-bench bars on detector tokens, has 4 blocks, width 128, 3
  frames of history and 0.8 million parameters. LeWM's Go2 predictor has 10.8 million.
- The world model's job (forecasting many steps, through responses to the action) needs Q3's size and history.
- Design: docs/PAPER.md's diagram, figure 2 (https://claude.ai/artifact/TPffRykXByKp8ELeKep4Qs).

**What P40 is** (`models.slot_world`, `training.object_slots` with `world_weight`):
- **Perception:** P38h's slot model with the bounded state (`state_size` 3.59), fine-tuned at 4e-5 as in P39. The
  Carry stays as the one-step tracker, without P39's latent loss: P40 does not wait on P39.
- **Tokens:** each slot's vector and position (Q3's Fourier features, plus whether it holds at least one pixel's
  mass) through an MLP and a projector to 128. The projectors use LayerNorm, since empty slots would set
  BatchNorm's statistics (P28's trap).
- **The predictor:** Q3's: 4 blocks, width 128, 4 heads of 16, MLP 256, block-causal over 3 history frames,
  AdaLN-zero on the actions, residual (it starts as a copy of the last frame). Its per-slot-index embedding is
  switched off, since slots are a set.
- **The objective:** Q3's (LeWM's): teacher-forced plus rolled 8 steps out, plus SIGReg at 0.09 with 128
  projections. Each slot's error is weighted by the mass it holds in the target frame. The targets keep their
  gradient, as in LeWM, with SIGReg against collapse.
  - The gradient reaches the projector, the slots and the encoder: perception and world model trained jointly.
  - The rebuilding stays as the anchor that keeps slots bound (P35's lesson).
- **Weight:** 0.011 on the world loss, by the balance rule before the run (`p40_balance.py`). At the start the world
  term is 0.71 (SIGReg 7.3 x 0.09 = 0.66; teacher-forced 0.014; rolled out 0.035) against a rebuild of 0.0077.
- **A position head:** a probe on detached tokens, so forecasts are scored in pixels. It changes nothing upstream.
- **Training:** windows of 11 frames (3 of history and 8 rolled out), fresh as P38h's, 10,000 steps, batch 16,
  both directions. The world model learns at Q3's rate (3e-4) and the slots at 4e-5.

**Measures and bars** (set before the run):
1. **The slots:** P38's bars, read on carried slots (values unchanged). Gate: beat the ledger's best (P38h bounded
   at inference: found 86.6%, held 82%), or P39's if that is higher.
2. **The world model** (`eval.slot_forecasts`; validation episodes, slots carried from frame 0, every 4th frame;
   each object found at t0 followed by its slot, the head reading the rolled-out tokens):
   - **Capability 1, the agent** (its motion is the action's effect): the forecast error at 8 steps below both
     baselines: hold still 9.20 px and constant velocity 11.11 px (median, measured on the smoke).
   - **Capabilities 2 and 3, the obstacles** (their own motion and responses): the error at 8 steps below constant
     velocity's 3.38 px (median), the strong classical prior.
   - **Reported beside:** errors at 1 and 4 steps, means, and the head's own error at t0, so a weak forecast can be
     told from a weak head.
3. **Later, set out when this passes:** P27's capability bars (responses on paired branches, false responses) on
   slot tokens, then the planner (P34's task).

**Before the run:**
- 32 unit tests pass. They cover the tokens, the residual start (a rollout from a fresh model copies the last frame),
  and the world loss reaching the slot encoder. The space embedding gets no gradient.
- **The CPU check of perception plus world model:** the loss and the world term are equal on both devices, and
  every gradient agrees within 7.9e-4. That holds with SIGReg's projections drawn once on the CPU for both, since
  each device's own random stream differs.
- A 20-step trainer smoke and a run of the forecast measure on it.

**Length:** a shared-GPU step took 1.6-1.7 s; alone, about 0.75 s is expected (11-frame windows), so about 2 hours plus
the measures. That is past 45 minutes for the reason every P38 rung gave: 10,000 steps.

**It starts automatically when P39 finishes** (a watcher), with its checker. (In the event P39 was stopped at step
2,000 and P40 launched by hand at 17:23.)

**Amendment before any forecast result** (19 November, at step 2,000; the bars unchanged):
- The position head trained alongside is still 8.7 px RMS from the slots' own positions. That would swamp
  8-step forecasts whose baselines are 3-11 px.
- P27b's lesson was to check the head before blaming the latent (Q0: the precision limit was the head).
- So the forecast bars are read with a probe fitted after training on the frozen tokens (`--fit-head`: an MLP of 3
  hidden layers of 1,024, 10,000 steps, on 200 training episodes' carried slots in use, against the slots' own
  positions).
- The jointly trained head's reading is reported beside it, and both report the head's own error at t0.

**What could defeat it, known beforehand:**
- SIGReg dominates the world term at the start (0.66 of 0.71), so the prediction terms get little weight until the
  tokens spread.
- Batch 16 gives SIGReg's sample sets 16 tokens, against Q3's 64.
- The prediction loss may pull the slots towards predictability over binding (P35). The rebuild anchor is there
  against it.
- Constant velocity is a strong prior for straight-moving obstacles (3.38 px at 8 steps). Beating it needs the
  bounces and responses.

**Closed 19 November: stopped at step 4,000, failed** (STATUS).
- At step 2,000: carried found 87.9%, the agent 83% (the best yet), and the agent's 8-step forecast beating both
  baselines.
- Obstacle forecasts never beat holding still, and after step 2,000 both slots and forecasts slipped while the
  training losses fell.

### P40a. The ablation: P40 without the world loss (approved 19 November, option 1 after P40; set out before any run)

**Why.**
- P39 and P40 both rose, then slipped after about 1,000-2,000 steps while their training losses kept falling.
- What they share is fine-tuning P38h's model with the bounded state (`state_size` 3.59) on fresh windows at 4e-5.
- This run separates the fine-tune from the world model's loss. The paper's ablation table needs it either way.

**The one change** against P40: no world loss (`world_weight` 0). Everything else is P40's: P38h's start, the bounded
state, 11-frame fresh windows, both directions, 4e-5, 10,000 steps, checkpoints every 500.

**Readings and how they are read:**
- The slot bars on carried slots, at 500, 1,000, 2,000, 4,000, 6,000 and 8,000, against P40's at the same steps.
- **If P40a slips as P40 did,** the fine-tune itself is the cause, and the world loss is cleared.
- **If it holds,** the world loss pulls the slots towards predictability (P35's failure arriving slowly), and the
  world model needs its gradient into the slots limited.
- No bar of its own: it is a comparison, read against P40 and the ledger.

**Before the run:** no new code. P40's configuration passed the CPU check, and this only sets one weight to zero.

**Length:** about 1.7 hours (P40's speed less the world model). The reason for more than 45 minutes is the one every
P38 rung gave: 10,000 steps, so the readings compare. The stop rule applies once the comparison is clear.

**Then option 2,** Q4's latent constant-velocity prior in P40's predictor, set out here before its run.

### P40b. A position term in the world model's loss (approved 19 November, in place of Q4's token prior; set out before any run)

**Why** (P40's diagnosis, STATUS):
- P40's predictor learned the agent's motion: a probe on its 8-step forecast reads 4.95 px, against 8.25 for the
  current token alone.
- It added almost nothing for the obstacles (8.19 against 8.41, while constant velocity reaches 4.05). Its gains in
  token space were in parts of the token other than position: the token loss never asks for position.
- Q4's token-space constant-velocity prior was approved, then set aside before building. In P40's token space
  constant velocity is far worse than holding still (7.44 against 3.03 token distance at 8 steps), because tokens
  depend nonlinearly on position.

**The one change** against P40: a position term in the world loss (`position_weight`).
- A decoder trained with the world model (`place`) must read the slots' own positions from the real tokens, and
  their own future positions from the predicted tokens, teacher-forced and rolled 8 steps out. The same decoder
  serves both, so a forecast has to stay readable and say where each slot will be.
- The targets are the slots' own positions, without gradient and weighted by mass: self-supervised, no labels.
- **Weights, by the balance rule before the run** (`p40b_balance.py`, 6 batches at P38h's start):
  - the position term at 0.141, equal to the token prediction terms at the start (0.049 against 0.349);
  - the whole world loss at 0.0102, equal to the rebuilding at the start (0.758 against 0.0077).
- Everything else is P40's: P38h's start, the bounded state, Q3's predictor, SIGReg 0.09, 11-frame windows, 4e-5 for
  the slots and 3e-4 for the world model, 10,000 steps, checkpoints every 500.

**Measures and bars** (P40's, unchanged):
- The slot bars on carried slots.
- The forecasts (`eval.slot_forecasts --fit-head`), read against the run's own baselines: the agent at 8 steps
  under both holding still and constant velocity; the obstacles at 8 steps under constant velocity.
- The forecast probe beside them (`p40_forecast_probe.py`: the rolled-out token against the current token), on the
  best checkpoint.

**Read against P40a** (the ablation, running): if P40a shows that the bounded fine-tune itself slips after about
2,000 steps, the best checkpoint, not the last, is the one compared.

**Before the run:**
- 33 unit tests pass. The new one checks that the term reads real and predicted tokens and trains the predictor.
- The CPU check with the position term: the loss and the world term are equal on both devices, and the gradients
  agree within 1.3e-3.

**Length:** about 2 hours, as P40. It starts automatically when P40a finishes (a watcher).

**Amendment before its run** (19 November, after P40a; your choice, "Detach the slots"):
- P40a showed that the world loss's gradient into the slots caused P40's slip.
- So P40b's world model, with the position term, trains on detached slots (`world_detach`): its loss reaches the
  world model only, and the slots are fine-tuned by the rebuild alone, as in P40a, which held. That is C-JEPA's
  arrangement.
- The weights stand: the forward values, which the balance rule measured, are unchanged.
- No new CPU check: detaching adds no computation. A unit test confirms that the world loss then reaches the world
  model and not the slots. 34 tests pass.
- P40a was stopped at step 4,000 once answered, and P40b launched by hand.

**What could defeat it, known beforehand:**
- The position term's gradient also reaches the slots and could pull them towards predictable positions.
- Constant velocity remains a strong prior for straight-moving obstacles. Beating it needs the bounces and the
  responses to the agent.

### P40c. Slot identity in the predictor: Q3's per-slot embedding restored (approved 19 November, after P40b; set out before any run)

**Why** (P40b at step 2,000, STATUS):
- The world model forecast the agent beyond what its current token holds (4.87 px at 8 steps, against 8.37).
- It added nothing for the obstacles (8.15 against 8.39, with constant velocity at 4.12), with or without the position
  term.
- **The likely cause is built into my design.** With the per-slot-index embedding off (P40-P40b), the predictor treats
  all 24 tokens of the 3 history frames alike. It must pair a slot with itself across frames by content: the red agent
  can be paired, the identical grey discs cannot.
- Within an episode the slot index is an identity, since the tracker carries slot k on the same object. Q3, the design
  that met the bars, kept a learned per-token embedding.

**The one change** against P40b: `slot_identity` restores the learned per-slot-index embedding in the predictor (Q3's).
- Slots are assigned to objects at random each episode, so an index carries no fixed meaning across episodes. It
  serves as an identity tag within one.
- Everything else is P40b's: the position term (0.141), the world loss on detached slots (0.0102), SIGReg 0.09,
  11-frame windows, P38h's start with the bounded state, 4e-5 for the slots and 3e-4 for the world model, 10,000
  steps.
- **The weights stand:** the predictor starts as a copy (its last layer at zero), so the start's values are
  unchanged.

**Measures and bars:** P40's.
- The slot bars on carried slots.
- The forecasts by the fitted probe: the agent at 8 steps under holding still and constant velocity, the obstacles
  under constant velocity.
- The forecast probe (rolled-out token against current token) at steps 2,000 and 4,000 and on the final model.
- **If the cause is right,** the obstacles' forecast probe falls clearly below the current-token probe, and towards
  constant velocity.

**Before the run:** 35 unit tests pass; the new one checks the embedding is learnable and nonzero. No new CPU check: the
embedding's addition ran in every earlier check, then at zero.

**Length:** about 2 hours. P40b was stopped at step 2,000 once its question was answered.

**What could defeat it, known beforehand:**
- Indices on the agent's slot vary across episodes, so the predictor must still find the agent by its look. That
  worked in P40-P40b.
- A wrong pairing in the tracker (an identity switch) now misleads the predictor too.

### P40d. Quick test: the predictor on the raw slot states, SlotFormer's way (approved 19 November after three refuted explanations; set out before the run)

**Capability tested:** 3, how obstacles move on their own (the agent's forecast, capability 1, is reported beside).

**Why.**
- Three explanations for the obstacles' missing motion were refuted: pairing (P40c), binding drift in the training
  history, and the loss's weighting of position (the quick test of `position_by_spread`).
- What the published object-centric predictors have and ours lacks: SlotFormer ([arXiv 2210.05861](https://arxiv.org/abs/2210.05861))
  and OCVP ([arXiv 2302.11850](https://arxiv.org/abs/2302.11850)) predict the slots themselves.
- Ours predicts a projected token shaped by SIGReg, in which position is one small part of a mixed 128-wide vector.
  Constant velocity on the slot positions is 2.4 times better than our predictor for obstacles, so the information
  is there but the token does not expose it.

**The one change.** The predictor reads and predicts the raw slot state, the vector and the position over the frame's
size, through one linear layer in and out. It is residual and starts as a copy.
- The loss: teacher-forced plus 8 steps rolled out, against the slots' own states. The vector and the position are
  each scaled by their own spread (P39's latent loss), and each slot is weighted by its mass.
- There is no projector and no SIGReg, and the slots are frozen (lr 0, detached).
- Everything else is as in the last quick test: Q3's predictor (4 blocks, width 128, 3 history frames, AdaLN on
  actions), the slot identity on, P38h's bounded slots, 2,000 steps.
- The code: `raw_slots` in `models.slot_world`, with `raw_world_losses`. A unit test covers it, and the GPU matches
  the CPU (loss equal, worst gradient difference 4e-7).

**The reading and its prediction** (the forecast-probe test, P40c's, plus the forecast's own position read directly):
- **If the token was the cause,** the obstacles' 8-step forecast, read directly or by the probe, falls clearly below
  the current-state probe (about 8.3 px), towards constant velocity (3.4-4.6 px).
- **If not,** that is a fourth miss: the predictor itself (its size, its 3-frame history, or the toy's dynamics)
  becomes the question, and I stop to reassess with you.
- About 35 minutes in all.

**Closed 19 November: the fourth miss** (STATUS). For obstacles the direct forecast is 8.57 px at 8 steps against
8.33 from the current state, and 1.36 at 1 step against hold still's 1.24. Stopped to reassess.

### P40e. A check: can the predictor pair a slot with itself across frames? (approved 19 November, "Check, then OCVP-style JEPA"; set out before the run)

**Capability tested:** 3, how obstacles move on their own.

**Why.** In four tests the predictor learned only motion that its own frame explains (the action moving the agent),
never motion that needs the same slot's previous frame. This check takes everything else away.

**The check** (`outputs/learned_slots/diagnosis/pairing_check.py`, about 15 minutes):
- **Data.** The inputs are only P38h's bounded slots' own positions, carried through 600 training episodes: no slot
  vectors and no labels. They are scored against the truth on 200 validation episodes, at P33's moments, 8 steps
  rolled out, read directly.
- **Two models on the same data and loss** (8 steps rolled out from 3 frames of history, mass-weighted, 3,000 steps):
  - **A, Q3's predictor:** 4 blocks, width 128, block-causal, the slot identity on, AdaLN on actions, residual.
  - **B, pairing built in:** a per-slot MLP on that slot's own last 3 positions and actions (OCVP's temporal idea in
    its simplest form, with no relations).
- The GPU is checked against the CPU on one batch first.

**What each outcome means** (obstacles at 8 steps; constant velocity is 3.4-4.6 px, the current state about 8.3 px):

| A | B | Meaning |
|---|---|---|
| Fails (about 8 px) | Near constant velocity (5 px or less) | **Pairing confirmed** as the bottleneck: the OCVP-style rung follows (its bars set out first). |
| Fails | Fails | Not pairing: the slots' positions themselves are the problem. Reassess. |
| Succeeds | Succeeds | Position is pairable once the slot vector is gone, so the vector drowns it in the input. Reassess. |

**Closed 19 November** (STATUS). A 8.16 px, B 7.10 px: the "both fail" row. The reassessment found that the squared
loss on the slots' own tracks scores constant velocity 0.185 against hold still's 0.087, because the largest 1% of
residuals give 46% of the error (track jumps).

### P40f. A check: the same two models with an L1 loss (approved 19 November, "L1 check, then JEPA rung"; set out before the run)

**Capability tested:** 3, how obstacles move on their own.

**Why.** P40e found that squared error on the slots' own jumpy tracks makes holding still the better bet: constant
velocity scores 0.185 against hold still's 0.087, because the largest 1% of residuals give 46% of the error. Under an
absolute-error loss the median case wins instead, and the median case here is constant velocity. V-JEPA's predictor
is trained with L1 ([arXiv 2404.08471](https://arxiv.org/abs/2404.08471)).

**The one change.** P40e's check (`pairing_check.py`) with `LOSS=l1`: the absolute error summed over x and y, over the
positions' spread, mass-weighted. Everything else is unchanged. About 15 minutes.

**What each outcome means** (obstacles at 8 steps; constant velocity 3.42 px, P40e's B 7.10 and A 8.16):

| B (pairing built in) | Meaning |
|---|---|
| 5 px or less | **The mechanism is confirmed:** the JEPA rung follows, with OCVP-style per-slot temporal attention, the L1 loss and the JEPA loss into the encoder (its bars set out first). |
| Clearly better than 7.10 but above 5 px | The mechanism is partly confirmed; the tracks' jumps must also come down. |
| About 7 px or worse | Not the loss: reassess. |

A is read beside, to show whether Q3's predictor also gains once the loss stops rewarding damping.

**Closed 19 November** (STATUS): B 6.81 px. The positions-only design could not tell an obstacle slot from the agent
or a spare one. Sorted by kind, L1 makes constant velocity the best target for obstacle slots (0.157 against hold
still's 0.259), and squared error does not (0.064 against half velocity's 0.040).

### P41. The world model with an L1 loss on the full slot states (overnight, 19-20 November, under your instruction to iterate on evidence; set out before the runs)

**Capability tested:** 3, how obstacles move on their own (the agent's forecast reported beside).

**Why** (P40f's reassessment):
- Sorted by what each slot is on, squared error rewards a damped forecast even for obstacle slots, from the track
  jumps' tails. L1 makes constant velocity their best target.
- The slot vector tells an obstacle slot from the agent and from spare slots. P40d had the vector but squared error;
  P40e and P40f had L1 but positions only.

**Two quick tests in parallel** (the world model alone on P38h's frozen bounded slots, 2,000 steps, P40d's settings
otherwise; about 35 minutes each; two GPU processes, at about 3% of memory each):
- **P41a:** P40d with `loss='l1'`. One change: the loss.
- **P41b:** P41a with `own_history=True`, OCVP's split in one attention mask. A slot attends to its own history and
  to every slot in its own frame, never to another slot's past. The slot identity tag is off: pairing is built in.
  One change against P41a: the predictor's mask.
- The code: unit test `test_the_own_history_predictor_never_reads_another_slots_past`; the GPU matches the CPU
  (worst gradient difference 3e-7 and 5e-7).

**Bars** (obstacles, P40d's forecast-probe test, median px):
- **Pass:** the forecast position read directly is 5.0 px or less at 8 steps, at least 2 px below the current-state
  probe, and below hold still at 1 step (1.24).
- **Meaningful progress** (the ledger): at least 1 px better at 8 steps than the best so far on full slot states
  (P40d, 8.10 by the probe, 8.57 read directly).
- **If both miss**, that is the first round of the new path without progress. The next step comes from what the two
  show.

**Amendment, 23:35:** in parallel each run took about 70 minutes (0.56 steps a second each, as they share the GPU),
over the 45-minute limit. P41b was stopped at step 250 and is rerun after P41a, unchanged.

**A check beside P41b (set out at 23:55, after P41a's miss):** P40f's per-slot model B, with pairing built in and
L1, now also reads the slot's last vector and its masses over the history, so it can tell an obstacle slot from the
agent and from spare slots (`pairing_check.py` with `MODELS=B KIND=1 LOSS=l1`). It runs as a second, light GPU process.
- **If B then nears constant velocity** (obstacles at 8 steps, 5 px or less): pairing plus the kind plus L1 suffice,
  and the predictor is what must change.
- **If not:** something upstream (the slot states as inputs, or their history) blocks it, whatever the predictor.

**The check's result (00:10):** with the vector and masses, B's obstacles got worse (8.18 px against 6.81) and its
agent better (3.08). Its inputs drown the position differences.

**A second check (set out at 00:12):** B with its position history relative to its current position, in pixels (the
current position kept, for the walls), and its step out in pixels. The same information, better conditioned
(translation equivariance). Run with `REL=1`, both without and with the kind (`KIND=0`, `KIND=1`), L1.
- **If B then nears constant velocity** (obstacles at 8 steps, 5 px or less), conditioning is the cause. The JEPA
  predictor must then see each slot's history relative to where the slot is now, in pixels.
- **If not,** conditioning is not the cause.

**Closed 00:05, 20 November** (STATUS):
- P41a missed (obstacles 8.97 px).
- P41b was stopped at about step 300, its answer already clear.
- The relative-history check found the cause: conditioning. B reached 3.75 px for obstacles and 1.01 for the agent.

**After a pass:** the JEPA loss back into the encoder (joint training, not detached, the rebuild as the anchor) with
the winning predictor and loss, read on the slot bars, obstacles first, and on the forecasts.

### P42. The JEPA world model with each slot's steps in px, then trained jointly (overnight, 20 November; set out before the runs)

**Capabilities tested:** 3, how obstacles move on their own; 1, the action's effect on the agent, reported beside;
2, obstacles' responses, read in the "agent within reach" rows.

**Why:** the relative-history check (STATUS, 00:00). The predictors could not read position differences at their
inputs' scale. In px, relative to the slot's own position, a simple model learns the obstacles' motion to constant
velocity's level, and the agent's almost exactly.

**P42a, the world model alone** (a quick test):
- **The one change from P41a:** `relative=True`. Each token also reads its slot's last two steps in px, with flags
  where a window's start lacks them, and the position step comes out in px.
- Everything else as P41a: Q3's predictor, the slot identity on, the full slot states, L1, P38h's frozen bounded
  slots, 2,000 steps.
- `frozen_slots` runs the slot model without gradients. It is the same computation for the world model, just faster.
- The code: unit test `test_the_relative_world_model_reads_steps_in_px_and_starts_as_a_copy`; the GPU matches the CPU
  (worst gradient difference 6e-7).
- **The reading:** the forecast-probe test. New in it, a breakdown of the obstacles at 8 steps by what happens in the
  window: straight and alone, bouncing (no agent near), or the agent within reach (12 px).

**P42a's bars** (obstacles, read directly):
- **Pass:** 5.0 px or less at 8 steps, at least 2 px below the current-state probe, and below hold still at 1 step.
- **Beyond constant velocity** (reported now, the aim of later rungs): below it on the bouncing rows and on the
  agent-within-reach rows. Matching constant velocity overall while losing to it there would be the predictor
  learning only constant velocity.

**P42a's round 2 (set out at 00:20 after round 1's miss, STATUS):** `carried=true`. The world model learns on slots
carried through whole episodes (the trainer's sweeps of consecutive 11-frame windows), as they are scored, not on
fresh windows. One change; the same bars.

**P42a round 2 passed** (STATUS, 00:30).

**P42b as run (set out at 00:32):**
- World weight 0.0197 (the measured rule); slots at lr 4e-5 and the world model at 3e-4; carried; the world model
  from P42a round 2's (`world_from`).
- 2,000 steps, not 4,000, so the run with its checks and probe stays within 45 minutes (about 1.2 steps a second
  joint).
- Slot checkpoints every 500 steps, read carried by the checker as a second GPU process. The forecast probe runs on
  the final model.

**P42b stopped at step 1,000** (STATUS): found 73.9%, identity 69%, held 69%, slipping.

**P42b0, the control (set out at 00:39):** P42b with `world_weight=0`. The slots are fine-tuned carried at lr 4e-5
from P38h bounded, with the rebuild alone, for 1,000 steps, read at 500 and 1,000.
- **If it holds the gate** (within 2 points), the JEPA loss caused P42b's damage.
- **If it falls as P42b did,** carried fine-tuning did, and the JEPA loss is not yet shown to harm.

**P42b0 closed** (STATUS): carried fine-tuning recovers by step 1,000 (identity 82.1%, held 81.8%), so the JEPA loss
caused P42b's damage.

**P42c (set out at 01:12):** P42b with `world_through='positions'`. The world loss reaches the slot model only through
the slot positions; the world model still reads the vectors, detached. The weight is the same (0.0197), so the
largest ratio to the rebuild falls from 0.3 to 0.17 (slot attention). 1,000 steps, read at 500 and 1,000, then the
forecast probe.
- **Its bars at step 1,000,** against the control P42b0: found, identity and held within 2 points; the obstacles'
  8-step forecast within 0.5 px of P42a round 2's 4.50.
- **Meaningful progress, the point of the JEPA reaching the encoder:** identity or held at least 3 points above the
  control, or the obstacle count better, or the forecast's damping on straight motion reduced (P42a round 2: 4.11
  against constant velocity's 2.11).

**P42c closed** (STATUS): ahead of the control at step 500, 4-7 points behind at step 1,000; the direct forecast
slipped 1.4 px. Round 2 of the joint path without progress.

**P42d, round 3 (set out at 01:33): the JEPA world model as the tracker's motion prior, at inference.**
- **Capabilities:** 3 and 2 feeding the slots that find the obstacles.
- **Why:**
  - The tracker's Carry forecasts each slot's next position with almost no velocity (correlation 0.2 with the true
    step). It keeps its objects by re-finding them, and loses them where re-finding fails (close passes, bars).
  - P42a round 2's world model forecasts an obstacle one step ahead to 0.55 px (hold still 1.24).
  - A JEPA that improves the objects should do it as their motion model, not by reshaping their vectors.
- **The one change, at inference only:** P38h's bounded slots carried through whole episodes, as the bench reads
  them. From frame 3, each slot's forecast position before slot attention corrects it is the world model's one-step
  forecast in place of the Carry's. The Carry still updates the vector. (`world_prior.py`; about 5 minutes.)
- **Read** beside the unchanged tracker, on the hard toy's validation set.
- **Progress:** identity or held at least 3 points up at no more than 2 points' cost in found.
- **If so,** the next rung trains with the world model as the prior: the JEPA loss then improves tracking through
  its forecasts, without reaching the vectors. **If not,** the joint path has had three rounds without progress: step
  back, reassess from first principles, and go to the literature.

**P42d closed** (STATUS): identity +3.8 and found -2.9 at inference, short of its bar. Three rounds without progress
on the joint path: reassessed in docs/REVIEW_2026-11-20_overnight.md, and the path changed to the review's new path.
P43 (egocentric) leads; the world-model prior returns, trained, once the egocentric slots work.

**P42b, the JEPA loss into the encoder** (after a P42a pass):
- The same world model, with the world loss's gradient reaching the slot model (not detached, not frozen; slots at
  lr 4e-5), from P38h's bounded slots and P42a's world model.
- The world weight is set before the run by measured gradients: the world loss's gradient into each part of the slot
  model at most 0.3 times the rebuild's. In P40, SIGReg at 0.78 times the rebuild's in the Carry came with the damage.
- **The bars,** read at every 500 steps, carried:
  - the slot bars, obstacles first: found, error, identity, held 8 and the obstacle count. None falls more than
    2 points below P38h bounded at inference (86.6%, 0.39 px, 79%, 82%; the obstacle count read at the start).
  - the forecasts hold P42a's level (obstacles at 8 steps within 0.5 px).
- **Meaningful progress:** identity or held 8 up by 3 points or more, or the obstacle forecast's tails down (fewer
  track jumps), with the rest held.
- The run: 45 minutes, about 4,000 steps; the stop rule applies.

### P43. The egocentric toy: the bridge to the Go2 (set out 20 November, 00:30; built on the CPU beside the GPU rungs)

**Why:**
- On the Go2 the camera moves with the robot and the robot is not in view.
- Our slots learn from motion with a rebuild that assumes a still camera: whatever did not move is copied from
  frame s.
- On an egocentric camera every static thing moves with the robot's own motion. The model must then find the
  dynamic obstacles as what moves differently from that.
- Your direction: "the toy is a fast iteration test bed" for the egocentric Go2.

**The world:** P33's hard toy, unchanged: the same physics, policy, kinds, reactions, 1-3 identical obstacles and
2 bars. Only the rendering changes:
- **The view is 64 x 64 centred on the agent,** at sub-pixel precision, and the agent is not drawn.
- **Outside the arena** (beyond its walls) is drawn in its own shade, so the walls are visible as an edge that moves
  with the agent.
- **The floor has static specks:** 40 small dim discs (radius 1, grey 70) at fixed places in the world, drawn per
  episode. Every part of the view therefore shows the ego-motion, as texture does on a real camera.
- The bars stay static in the world; the obstacles keep their colour (grey 200).
- **Labels, for scoring only:**
  - `obstacle` in view coordinates, so the bench and probes run unchanged;
  - `visible`: inside the view and not under a bar;
  - `agent`: the view centre;
  - `agent_world` and `obstacle_world` beside them.
- Its own seeds; `outputs/data/reactive_balls_ego`; train 2,000, val 200.

**Bars for the data, before any model sees it** (unit tests):
- a static speck's view position moves by exactly minus the agent's actual step;
- the agent's disc is not drawn (the view centre holds no red);
- an obstacle's drawn centre of mass matches its view label to within 0.05 px when fully in view and clear of bars
  and specks;
- `visible` is 0 outside the view;
- with the agent still, consecutive frames differ only around the obstacles.

**P43a, a measurement (set out at 00:43):** P38h's bounded slots, unchanged, scored by the bench on the egocentric
toy's validation set (`slot_bench score --data outputs/data/reactive_balls_ego`; inference only, about 5 minutes).
- The obstacle measures and the obstacle count are read; the agent's are meaningless here, since it is not drawn.
- **Expected:** the still-camera rebuild cannot explain a moving background, so slots are drawn to the specks, the
  edge and the bars, and found falls far below the hard toy's 86.6%. If found stays at 70% or more, the moving layers
  already cope with ego-motion.

**P43a's result** (STATUS): carried found 71.7%, identity 60%, held 64%, obstacle count right 74%.

**P43b (set out at 01:15): P38h's slots fine-tuned on the egocentric toy, as they are.**
- **Capabilities:** finding and keeping the dynamic obstacles under ego-motion (the slots that 3 and 2 build on).
- **The one change from the control P42b0:** the data. P38h bounded, carried fine-tuning at lr 4e-5 with the rebuild
  alone, on `reactive_balls_ego`, for 2,000 steps, read carried at 1,000 and 2,000.
- **The reading:** the bench on the egocentric validation set, with the obstacle measures and the obstacle count.
- **Progress:** found, identity or held at least 3 points above P43a's 71.7%, 60% and 64%.
- **Expected:** a limited gain. The still-camera rebuild must still explain a moving background by copying it, so its
  error stays high, and slots may be drawn to the arena's edge or the bars, which move together. That would be the
  measured case for P43c: the rebuild's background gets its own motion.

**P43c (set out at 01:40): the rebuild's background moves too.**
- **The one change from P43b:** `background_motion=True`. In the moving layers, frame s's background is moved by a
  global shift before it fills what no slot covers. The shift is matched between frame s's and frame t's own learned
  features: the best integer shift within 6 px, refined to sub-pixel. Frame t's features fill only the strip
  entering the view and what s's objects uncover. No action and no labels go in.
- With a zero shift it reduces exactly to the still-camera rebuild (unit test).
- Otherwise as P43b: from P38h bounded, carried fine-tuning at lr 4e-5 on the egocentric toy, 2,000 steps, scored by
  the bench at 1,000 and 2,000.
- **Progress:** found, identity or held at least 3 points above the better of P43a and P43b, with no measure more
  than 2 points below it.
- **Also read:** the shift's own error against the agent's true step, labels for scoring only.

**P43c closed** (STATUS): found 23% at step 2,000. The slots keep the obstacles' centres but their masks shrink to
about 7 px.

**P43d (set out at 02:32): P38h's recipe from scratch on the egocentric toy, with the moving background.**
- **The one change from P43c:** trained from scratch with P38h's own schedule (10,000 steps, lr 4e-4, warmup 1,000,
  fresh 9-frame windows, both ways), not fine-tuned from the still-camera model.
- With `background_motion` and the bounded state (3.59), as the egocentric rungs and every rung since P40 trained.
- **Why longer than 45 minutes** (your rule allows it with a stated reason):
  - P38h itself needed 10,000 steps, and its slots were still forming at steps 4,000-8,000 (in use 4.3 down to 2.4
    a frame).
  - Two egocentric fine-tunes of the still-camera model degraded in their second halves (P43b, P43c).
  - The question is whether the recipe learns egocentric objects when trained on them, which a short run cannot
    answer.
  - About 2 to 2.5 hours, overnight, checkpoints every 1,000 steps.
- **The stop rule applies:** the bench's egocentric reading on checkpoints at 2,000, 4,000 and 6,000 steps. Stop if
  found and identity are both below P43a's (71.7%, 60%) at step 4,000 and falling.
- **Progress:** found, identity or held at least 3 points above the best egocentric reading so far (found 71.7%,
  identity 70.2%, held 71.5%), with none more than 2 points below it.

**P43d stopped** (STATUS): the slots bound to the textured floor. The cause: a background shift biased by the
obstacles and out of reach across a window.

**P43e (set out at 03:41): P43c with the background's shift made right** (`background_own`):
- **The change:** the shift is fitted on the background only (weighted by the nothing's share in both frames), chained
  frame to frame, and refined by a direct match about the chained estimate. One change to P43c, the shift's
  estimator. Untrained on real windows it falls from 0.74 to 0.18 px median error, and the rebuild error halves.
- Otherwise P43c's settings: from P38h bounded, carried fine-tuning at lr 4e-5, 2,000 steps, the bench at 1,000 and
  2,000.
- **Why longer than 45 minutes** (about 55): P43c failed only after step 1,000, so the run must pass that point to
  show whether the fix holds.
- **Progress:** found, identity or held at least 3 points above the best egocentric reading (found 71.7%, identity
  70.2%, held 71.5%), with none more than 2 points below it, at step 2,000.
- This is the third round on the egocentric slots since P43b. **If it fails,** the egocentric slot line steps back:
  first principles and the literature on object discovery under camera motion.

**P44 (set out at 02:05): the JEPA world model on egocentric slots.**
- **Capabilities:** 3 and 2, the obstacles' motion and responses as seen from the moving view. And 1 in its Go2 form:
  in view coordinates an obstacle moves by its own step minus the robot's, so the world model must learn from the
  action how the view shifts.
- **The slots:** the best egocentric slot model of P43a-P43c on the bench's carried reading, frozen. P43b at step
  1,000 (identity 70.2%, held 71.5%, found 68.9%), run beside P43d (amendment, 02:47).
- **The world model:** P42a round 2's recipe (Q3's predictor, raw slot states, L1, steps in px, slot identity,
  trained on carried slots, 2,000 steps), on `reactive_balls_ego`.
- **The reading:** P42a's forecast probe on the egocentric validation set (`DATA=outputs/data/reactive_balls_ego`).
  Obstacles in view coordinates against hold still, constant velocity in the view, and the current-state probe;
  split by straight, bouncing and agent within reach. There are no agent rows: it is not drawn.
- **Bars:** the obstacles' 8-step forecast read directly at least 2 px below the current-state probe, below hold still
  at 1 step, and below constant velocity in the view on the agent-within-reach rows (where the action moves the
  view).
- **A check on capability 1:** the same forecasts with every action zeroed should be clearly worse.

**What followed this set-out (written before P43a):** P38h's slots on this toy as they are, to measure how badly a still-camera rebuild
fails under ego-motion. Then the rebuild learns the background's own motion: the "nothing" layer moves too, by a
displacement the model infers (not the action given to it). The JEPA world model's action-conditioning then
predicts how the view shifts: capability 1 in its Go2 form.

### P45. The JEPA world model as the tracker's prior, trained in place (route 2 of docs/REVIEW_2026-11-20_overnight.md; set out 20 November, 03:07)

**Capabilities:** the slots that find and keep the obstacles, shaped by 3 and 2 (the world model's forecasts of the
obstacles' motion and responses).

**Why:**
- P42d put P42a round 2's world model in as the tracker's motion prior at inference only: identity +3.8, found -2.9.
- Slot attention had been trained around the Carry's velocity-free forecasts. Training with the prior in place lets
  it adapt.
- It is the review's route by which a JEPA shapes the objects: through its forecasts, never by gradients into the
  slot vectors (the failed joint path).

**The one change from the control P42b0:** `world_prior`. The world model (P42a round 2's, frozen, reading detached
states) supplies each slot's forecast position from frame 3 on; the Carry still updates the vectors.
- `models.slot_world.WorldPrior` replaces the Carry's forward in place, so the saved slots load unchanged.
- Unit test `test_the_world_prior_replaces_only_the_forecast_position_and_keeps_saved_names`.
- Otherwise P42b0's settings: P38h bounded, carried, lr 4e-5, 1,000 steps, on the hard toy.
- It runs as the second GPU process beside P43d, about 35 minutes with its readings.

**The reading** (`world_prior.py` with `SLOTS`): carried whole episodes, with the prior in place (as trained) and
without, at steps 500 and 1,000.

**Progress:** with the prior, identity or held at least 3 points above the control P42b0 at step 1,000 (82.1%,
81.8%), with found no more than 2 points below its 79.9%. Also beside P42d's untrained reading (83.7%, 82.4%, 82.1%).

### P47. Strengthening the main result: the JEPA world model trained longer, and a second seed (set out 20 November, 04:25)

**Capabilities:** 3 and 2 on the hard toy (obstacles' own motion and responses), and 1 beside them.

**Why:**
- P42a round 2 is tonight's main positive result, the JEPA world model on learned slots: obstacles at 4.50 px over
  8 steps, below constant velocity at bounces and with the agent near.
- It is still damped on straight motion (4.11 px against constant velocity's 2.11). Its schedule ended at 2,000 steps
  with the loss still falling (rolled out 0.28, then 0.18).
- One seed only.

**P47a, longer:** P42a round 2 with `steps=8000`; the one change is the length. Frozen slots, about 20 minutes, then
the forecast probe.
- **Progress:** obstacles at 8 steps read directly 0.5 px better overall or on the straight rows, without losing the
  bounce and agent-near rows' lead over constant velocity.

**P47b, a second seed:** P42a round 2 unchanged, `--seed 1`. The bars as P42a's.
- It reproduces if it passes and its 8-step obstacle forecast is within 0.5 px of seed 0's 4.50.

Both run together, two GPU processes, about 30 minutes.

### P48. The egocentric JEPA world model trained longer (set out 20 November, 05:10)

**Capabilities:** 3 and 2 in the moving view, and 1 in the Go2's form (the view's shift with the action).

**Why:** P47a showed that the 2,000-step schedule cut learning short (obstacles 4.50 to 3.05 px at 8,000 steps). P44,
the egocentric world model, used the same 2,000 steps.

**The one change from P44:** `steps=8000`. P43b's step-1,000 egocentric slots, frozen; then the forecast probe with
the true actions and with them zeroed. About 42 minutes.

**Progress:** the obstacles' 8-step forecast read directly at least 0.5 px better than P44's 5.19, with the gap to
the zeroed-action forecast kept or widened.

### P47c. The main result at 8,000 steps on a second seed (set out 20 November, 05:45)

P47a with `--seed 1`, unchanged otherwise. It reproduces if the obstacles' 8-step forecast read directly is within
0.5 px of P47a's 3.05 and below constant velocity's 3.42. About 35 minutes.

### P49. Where the walls are: Fourier features of each slot's position (set out 20 November, 06:10)

**Capability tested:** 3, obstacles' own motion at the walls (bounces).

**Why:**
- In P47a and P47c the world model's own position output lags at bounces: 6.3 px read directly at 8 steps, against a
  fitted probe's 2.9-3.6, which can learn to reflect a position predicted past a wall.
- The model sees absolute position only as a 0-1 number, so "2 px from the wall" is a 0.03 difference: the same
  conditioning that hid velocity (P42).
- Q3's tokens gave position as Fourier features for this reason.

**The one change from P47a:** `position_fourier=True`. Each token also reads sin and cos of its position at Q3's eight
frequencies. GPU matches CPU (worst gradient difference 5e-7). 8,000 steps, frozen slots; about 35 minutes.

**Progress:** the bounce rows read directly at least 1 px better than P47a's 6.32, with the overall 8-step forecast
no more than 0.2 px worse than 3.05.

**Closed 20 November, 06:30** (STATUS): bounces 3.76 (from 6.32), overall 2.73 (from 3.05). P49b, seed 1, set out
at 06:32: unchanged otherwise. It reproduces if within 0.5 px of 2.73 at 8 steps, and below constant velocity at
bounces and with the agent near.

### P50 (approved 20 November, 16:30): milestone M3, planning with the learned-slot JEPA

**Why now:** the JEPA world model on learned slots keeps all three capabilities on the hard toy on two seeds (P47a,
P47c). C3, forecasts that improve decisions, is the paper's weakest contribution: P34's gains were small and on the
easy toy with a colour detector.

**Proposed:**
- **The task:** P34's task and planner on the hard toy (identical grey discs, bars, 1-3 obstacles). The frames are
  rendered as the data's. The limit, and truth's and constant velocity's success, are recalibrated on 200 tasks before
  any JEPA run, as P34 did.
- **The forecaster:** P38h's bounded slots carried through the task (fresh at its first frame); P47a's world model
  rolls each CEM tape out 12 steps. The obstacles' positions are read directly from the in-use slots other than the
  one on the agent, which the agent knows by its own position, as a robot knows where it is.
- **The comparisons** (P34's): truth, Oracle-S on true positions, constant velocity on the same slots, and constant
  velocity on true positions.
- **Bars** (P34's form): success without contact at least constant velocity's (on the slots) plus half the gap to
  truth, and contacts per task no more than constant velocity's.
- **Compute:** CEM's 64 tapes x 100 tasks x 12 steps through the world model each step. Measured before the run and
  sized to 45 minutes.

**As built** (`eval.slot_planning`, approved 20 November):
- P34's task, CEM planner, cost and episode loop (`eval.toy_planning`), unchanged. The hard toy's rendering: all three
  obstacles in one grey, two bars as P33 draws them. Its own seeds.
- Forecasters:
  - `truth`, the simulator from a copy of the state;
  - `cv`, constant velocity on true positions;
  - `slots_cv`, constant velocity on the learned slots' own positions (the fair baseline);
  - `jepa`: P38h's bounded slots carried through the task, fresh at its first frame, and P49's world model rolled out
    along each tape. The obstacles are the in-use slots more than 3 px from the agent's known position.
- The agent's own path is its actions with the walls applied in every forecaster, as in P34.
- A 20-task smoke run of `jepa` checked the plumbing and the timing (28 s); its numbers are not used.

**Before any JEPA run:**
- `truth` and `cv` on 200 tasks at limits of 24, 28 and 32 steps. The limit is the one where `truth` most exceeds
  `cv`, as in P34. `slots_cv` is then run at that limit.
- **Calibrated** (200 tasks, success without contact): limit 24, truth 21.5% and cv 21.0%; 28, 50.0% and 47.5%; 32,
  72.5% and 66.0%. **The limit is 32**, where truth most exceeds cv (6.5 points). The headroom is modest, as in P34.

**Bars, at the chosen limit on 1,000 tasks:**
- the JEPA's success without contact at least `slots_cv`'s plus half the gap from `slots_cv` to `truth`;
- its contacts a task no more than `slots_cv`'s.
- Reported beside: `cv` on true positions, and success alone.

### P51. The egocentric slots reopened: an ego model explains the view's motion, the slots take what moves independently (approved 20 November; set out before any run)

**Capabilities:** the slots that find and keep the dynamic obstacles as the Go2 sees them. And 1 in the Go2's form:
the view's motion from the robot's own action.

**Why:**
- Five egocentric slot attempts failed (P43b-P43e, `track_ego`). A fully visible obstacle is found about 12 points
  less often than on the top-down toy.
- On the egocentric toy the view's motion is the dominant, action-explained motion, and the obstacles' own motion is
  the small residual.
- The content-geometry paper (STATUS, findings to revisit) finds that predictive objectives give capacity to
  action-explained factors over independently moving ones. That analogy argues for giving the view's motion its own
  model, so the slots are left only what moves independently.
- In the toy the view's motion is exactly minus the robot's executed step. The commanded action equals that step on
  88% of steps; the rest are at walls or contacts.

**Stages, each set out with its bars before it runs:**

**P51a, the cheap bound: the view's motion from the robot's own action.** The ego model is replaced by the action
itself: the commanded step, which the model already has, so no labels. If even this does not let the slots hold the
obstacles, a learned ego latent will not either, and the line moves to a different slot signal (VideoSAUR's motion
target, or depth).
- **The one change from P43e:** `ego_from_action`. In the rebuild, the background moves by minus the window's summed
  actions instead of a matched shift. In the tracker, every slot's forecast moves by minus the action before
  attention corrects it (P46's compensation, from the action, not from matching).
- Otherwise P43e's settings: from P38h bounded, carried fine-tuning at lr 4e-5 on the egocentric toy, 2,000 steps,
  the bench at 1,000 and 2,000. About 55 minutes, as P43e: its failure appeared after step 1,000.
- **Read:** the egocentric bench's carried measures, obstacles first. Found split fully visible / partly visible
  (`ego_edges.py`).
- **Bars:**
  - **Pass** (the design works on the toy): fully visible found at least 81% (the hard toy's 86.6% less 5), and
    identity and held at least 74% and 77% (the hard toy's 79% and 82% less 5).
  - **Progress** (worth stage b even without a pass): found, identity or held at least 3 points above the best
    egocentric reading (71.7%, 70.2%, 71.5%), none more than 2 below.
- An inference reading of the same compensation on P38h, untrained, is reported beside it, as P46's was.

**P51a closed** (STATUS): found 44.5% at step 2,000, worse than untrained. P51b and P51c are not run.

**P52 (set out at 10:00): which difference breaks egocentric training, the speck texture or the moving view?**
- Every egocentric fine-tune made the slots worse than none. Two data variants separate the prime suspects, both
  fine-tuned exactly as P43e (P38h bounded, carried, lr 4e-5, 2,000 steps, the bench at 1,000 and 2,000).
- **A, still camera with specks:** the top-down hard toy with the egocentric toy's 40 static floor specks drawn under
  the obstacles. No moving view; the still-camera rebuild (P38h's own).
- **B, moving camera without specks:** the egocentric toy with a plain floor; the arena's edge and the bars remain.
  P43e's background model (fitted on the background, chained, refined).
- **Reading:** each against P38h untrained on the same variant (inference), by the bench's carried measures.
  - **If A degrades and B does not,** the texture is what pulls the slots. The fix is in what the rebuild rewards
    for static texture, and the Go2's camera will have texture everywhere.
  - **If B degrades and A does not,** the moving view is.
  - **If both,** both.
- Builds on the CPU (about 2 minutes each); two runs of about 35 minutes, one after the other.

**P53 (set out at 10:25; runs if P52b confirms the moving view): the strip frame s cannot supply is dropped from the
loss.**
- **Why:** under a moving view up to a fifth of each rebuilt frame (13% on average, against the still camera's 2%) is
  filled with the target's own features, mostly the strip entering the view (STATUS).
- **The one change from P43e:** `drop_entering`. Pixels outside frame s's moved frame are dropped from the rebuild's
  loss, both ways, instead of filled. The fill where frame s's objects uncover stays, inside s's frame.
- Otherwise P43e's settings, on the egocentric toy, 2,000 steps, the bench at 1,000 and 2,000; about 55 minutes.
- **Bars:** P51a's (pass: fully visible found 81% or more, identity and held at least 74% and 77%; progress: 3 points
  above the best egocentric reading on found, identity or held, none more than 2 below).
- **The key reading:** unlike every egocentric fine-tune so far, the slots should not end worse than untrained (71.7%
  found).

**P51b, the learned ego latent** (set out after P51a, only on its pass or progress):
- A global JEPA latent of each egocentric frame, trained on frames and actions with Slow SVReg's recipe (no
  stop-gradient, a sliced variance floor, a gated residual predictor, slowness on a few channels).
- Its predicted view motion replaces the action in P51a.
- This is the part that carries to the Go2, where the view's motion is not a translation of the action.

**P51c, the JEPA world model on the ego token and the slots** (after b): the ego latent as an extra token beside the
slots, so the world model forecasts the obstacles in the moving view and the robot's own state together.

### P55. Registered egocentric frames: the slot model sees a still camera (new path after the step back, 20 November; set out before any run)

**Your direction:** iterate as overnight, step back from first principles, and aim at an egocentric JEPA that learns
object dynamics.

**First principles** (STATUS, P54):
- The egocentric JEPA world model already works on the slots it is given (P48: 4.41 px at 8 steps, the action worth
  4 px). The slots are the weak part.
- The slot recipe trains well with a still camera (P52a) and badly with a moving one, whatever was compensated:
  the background term (P43c, P43e, P51a), the forecasts (P46), the free fill (P53). Blur is not the cause (P54).
- Every part of the slot model still works in coordinates that shift each frame. **The classical moving-camera route
  is to register each frame to the background first, and then treat the camera as still**
  ([survey, arXiv 2001.05238](https://arxiv.org/abs/2001.05238)). On the Go2 the same step is a homography or a
  learned flow; its known limit is parallax.

**The method** (`models.registration`):
- Each window is registered to its first frame by the view's motion from the robot's own actions (minus the summed
  steps; no labels). In the toy the commanded action equals the executed step on 88% of steps; walls and contacts
  account for the rest.
- The slot model is unchanged. Its positions are converted back to each frame's view for the bench and the world
  model, and a carried state is converted at each window's start.
- In training, the rebuild's loss is taken only where both frames are covered after registration.
- Unit tests: static content lines up after registration and not before; the wrapper converts positions and carries
  state.

**Stages, each with its bars before it runs:**

1. **P55a, at inference** (P38h, untrained on egocentric frames, `slot_bench score --register`; about 5 minutes).
   - **Progress:** found or identity at least 3 points above untrained without registration (71.7%, 60.2%).
   - If registration alone does not help, the frames' coordinates are not what the slots lack, and the path stops
     here.
2. **P55b, fine-tuned on registered frames** (P52a's carried recipe with `register_input`, from P38h, 2,000 steps,
   about 40 minutes).
   - **Pass:** fully visible found at least 81%, identity at least 74%, held at least 77% (P51's bars).
   - **Progress:** at least 3 points above P55a's reading on found, identity or held, none more than 2 below. The
     key reading is that, unlike all seven unregistered fine-tunes, training should improve on untrained.
3. **P55c, the egocentric JEPA on those slots** (P48's world model, 8,000 steps, on P55b's slots behind
   registration).
   - **Progress:** the obstacles' 8-step forecast in the view at least 0.5 px better than P48's 4.41, with the action
     still worth at least as much.

### P56. Learn the slots while standing still, use them while moving (set out 20 November, 12:53)

**Capabilities:** finding and keeping the dynamic obstacles in the egocentric view, which the egocentric JEPA reads.

**Why** (STATUS):
- The slot recipe trains well with a still camera and badly with a moving one: seven unregistered fine-tunes, then
  P55a.
- Slots trained with a still camera on textured frames transfer to the moving view better than any other: identity
  69.3% against 60.2%, held 69.6% against 64.2%, error 0.41 against 0.45 px.
- A robot can make its own still camera by standing still, and it knows when it does from its own actions, with no
  labels. On the Go2 that is pausing to watch the obstacles move, a natural curriculum.

**The change:**
- **Data:** the egocentric toy with a policy that stands still in stretches (`pausing`: every 12-30 steps, standing
  still for the stretch with probability one half, otherwise the interactive policy). Train 2,000 and val 200
  episodes.
- **Training:** P38h bounded, fine-tuned on fresh 11-frame windows in which every action is zero (`still_windows`):
  the egocentric view with a still camera. P38h's own still-camera rebuild, lr 4e-5, 2,000 steps.
- Unit test: the policy stands still about half the time, in stretches of 12 or more steps, and the view does not
  move then.
- **Read:** the egocentric bench on the standard, moving validation set (the interactive policy), carried, and the
  split by time in view. About 40 minutes.

**Bars:**
- **Progress:** found, identity or held at least 3 points above the best egocentric reading (71.7%, 70.2%, 71.5%),
  none more than 2 below.
- **Pass:** P51's (fully visible found at least 81%, identity at least 74%, held at least 77%).
- **Beside it:** P52a's transfer (71.4%, 69.3%, 69.6%). Learning on the egocentric view itself should do at least as
  well as learning on the top-down one.

### P57. A diagnosis: is it the frames' sparseness? (set out 20 November, 13:28)

**Why:** egocentric training degrades the slots even with a still camera (P56). Egocentric frames hold 1.4-1.5
objects against the top-down 2.9, and over half hold one or none (STATUS).

**The one change from P56:** `min_visible=2`. Only still windows in which at least two obstacles are visible (more
than half in view) in every frame are drawn. The labels choose the subset and nothing else; it is a diagnosis, not a
recipe.

**Reading,** on the standard moving egocentric validation set:
- **If density is the cause,** training no longer degrades the slots: found, identity and held at or above untrained
  P38h's (71.7%, 60.2%, 64.2%) at step 2,000, as P52a's training improved them. A label-free fix follows: denser
  worlds, or windows the model selects by its own detections.
- **If it still degrades,** density is not the cause, and the remaining egocentric differences are the suspects (the
  arena's edge and the region beyond it, objects cut by the view's edge, the agent not drawn).
- About 35 minutes.

### P58. The egocentric JEPA on the slots that transfer best (the step back's new path, 20 November)

**Capabilities:** 3 and 2 in the moving view, and 1 in the Go2's form, the goal you set: an egocentric JEPA that
learns object dynamics.

**The one change from P48:** the slots. P52a's step-2,000 slots (trained with a still camera on the top-down toy with
specks; on the moving egocentric view: found 71.4%, identity 69.3%, held 69.6%, error 0.41 px) replace P43b's
step-1,000 slots (68.9%, 70.2%, 71.5%, 0.38 px).
- Frozen. The world model is P48's (raw states, L1, steps in px, carried, 8,000 steps) on `reactive_balls_ego`.
- The forecast probe with the true actions and with them zeroed. About 40 minutes.

**Progress:** the obstacles' 8-step forecast in the view at least 0.5 px better than P48's 4.41, with the action worth
at least as much (P48: 4.0 px).

### P59. The egocentric JEPA reads each slot's steps relative to the ground (20 November, 14:45; round 2 of the step back's path)

**Capability tested:** 3 in the moving view (the obstacles' own motion), and 1 beside it.

**Why:**
- In the moving view the straight-moving obstacles lag most: 3.76 px at 8 steps against 1.92-2.05 top-down, and they
  are 43% of the windows (P58).
- An obstacle's view step is its own step minus the robot's. The model must undo the robot's part from the previous
  frame's action, which is the same readability problem steps in px solved top-down (P42).

**The one change from P58:** `ego_steps`. Each token's last two steps add the robot's own action at each step, giving
the slot's step relative to the ground. It uses only the robot's actions, no labels.
- Unit test: a static object under ego-motion has zero steps.
- On the cached harness: P52a's slots on the egocentric toy; P58's world model, 8,000 steps; P58's own setting
  retrained on the same cache as the like-for-like baseline. About 15 minutes for both.

**Progress:** the obstacles' 8-step forecast at least 0.5 px better than the baseline on the same cache, the straight
windows above all.

### P60. The egocentric JEPA with 6 frames of history (20 November; round 3 of the step back's path)

**Capability tested:** 3 in the moving view.

**Why:** ground-relative constant velocity on the egocentric slots falls from 3.35 to 2.17 px on straight motion when
the velocity is averaged over 4 steps instead of 1 (STATUS). The world model sees 3 frames, so only 2 steps. Each
token carries its own step in px, so averaging across 6 frames' tokens is readable. SlotFormer found about 6 burn-in
frames best.

**The one change from the baseline:** `history=6` (windows of 6 + 8 frames), on the cached harness with P52a's
egocentric slots, 8,000 steps. Both are scored on the same moments (from frame 6, `--first 6`).

**Progress:** the obstacles' 8-step forecast at least 0.5 px better than the baseline on the same moments, the straight
windows above all (the yardstick's 4-step average reads 2.17 there).

### P61. The egocentric JEPA predicts in the ground frame (20 November; the new path after P60's step back)

**Capabilities:** 3 and 2 in the moving view; 1 enters as the robot's own odometry.

**Why** (STATUS, P60's step back):
- In the moving view the world model must apply the robot's known motion to every slot at every rollout step, as
  well as learn the obstacles' dynamics.
- In a ground frame the dynamics are easy (the yardstick: exact on true positions, 2.17 px on the slots).
- The robot's motion is known from its own actions.

**The change** (`robot_relative`; `training.world_cached.ground_frame`, `ground_losses`, `ground_rollout`):
- The slots' positions are moved into each window's ground frame by the robot's summed actions. These are numbers,
  not images, so nothing is cut off.
- The world model predicts there. Each token also reads its slot's position relative to the robot (in 16 px units;
  the reaction radius is 12 px), so reactions stay learnable.
- Forecasts return to the view by the robot's future actions.
- The ground-relative steps follow from `relative` on ground positions.
- Unit test: static things stay still in the ground frame, and the rollout starts as a copy.
- The cached harness with P52a's egocentric slots, 3 frames of history, 8,000 steps; scored against the baseline on
  the same moments.

**Progress:** the obstacles' 8-step forecast in the view at least 0.5 px better than the baseline (4.46), the straight
windows above all (the yardstick reads 2.17 with averaging, 3.35 without).

### P64. Why the JEPA plans no better: four diagnostics before any architectural change (set out 23 November)

**Why:** an outside review of P50 (your message of 20 November). The 43-49% false-response rate shows a modelling
defect; it does not show that the planner exploits it. Four diagnostics, all on P50's tasks and planning budget,
using labels only where marked as privileged.

**D1. Counterfactual action invariance, done properly.**
- The same history; two action tapes (the recorded one, and the recorded one reversed after the history).
- Only obstacles more than 2 x the reaction radius (24 px) from the agent's path under both tapes, throughout the
  8 steps, are counted. Their true future is the same under both, so the true response is zero.
- Top-down, the view is the world frame.
- Reported: the distribution of the forecast's displacement between the two tapes at 1, 4 and 8 steps, with its
  denominator, and the share over 0.5, 1.0 and 1.5 px.

**D2. Does CEM exploit the errors?**
- At every planning step, for the selected tape and for 8 random first-round candidates, the forecaster's predicted
  minimum agent-obstacle gap over the horizon against the gap when the same tape is replayed in the simulator from
  the true state.
- On 200 tasks, for `jepa` and for `slots_cv` (whose obstacles do not depend on the action).
- **Exploitation:** the selected tapes' predicted gap exceeds their replayed gap by more than the random candidates'
  does, and by more under `jepa` than under `slots_cv`.

**D3. A privileged action-invariance intervention** (`jepa`, 1,000 tasks):
- For each candidate tape, the simulator says which true obstacles come within 24 px of the agent's path. Slots
  matched to obstacles that do not take that tape's forecast; they take the model's forecast under a zero-action tape
  instead. Their autonomous motion stays as the model predicts; only the spurious action dependence is removed.
- It uses privileged knowledge, so it is a diagnosis and not a recipe.
- **If success without contact recovers** above `slots_cv`'s 61.0%, or contacts fall below its 0.374, the mechanism
  gains causal support.

**D4. Detection recall at the moment of collision** (`jepa` and `slots_cv`, D2's 200 tasks): for each contact, whether
the contacted obstacle had an in-use slot within 1 px, and within 2 px, at the frame before.

**After these, P63** (coded, not run): the robot's own position flags its slot as "me" in the world model's input. An
explicit ego-state token is the variant that would carry to the egocentric Go2. Run if D2 or D3 point at action
coupling.

### P65. Are the collisions caused by the slots' dropouts? Persistence in the obstacle test (set out 23 November, 16:41)

**Why:** D4 is correlational. The planner avoids what it sees, so its contacts are with what it misses: 28 of the 34
first contacts were missed, 20 of them with a slot still on the obstacle whose mask had fragmented. The causal test,
as D3 is for D1: the planner's obstacle test keeps a slot counting while it was in use at any of the last 6 frames,
and nothing else changes.
- The 6 was read from D4's 200 tasks (17 of the 28 missed had been tracked within 6 frames). So results are also
  reported on the 800 tasks D4 did not use.

**Capability:** perception's continuity in planning (detection), not the forecaster.

**Runs:** `slots_cv` and `jepa` with `--persist 6`, P50's 1,000 tasks, limit 32, against P50's runs, paired.

**Bars, set before:**
- **The dropouts cause collisions:** `slots_cv` with persistence against without has contacts a task down by at least
  a third (0.374 to 0.249 or fewer), with the paired 95% interval excluding 0, and success without contact up with its
  interval excluding 0.
- **The forecaster helps once perception keeps its objects:** `jepa` minus `slots_cv`, both with persistence, success
  without contact above 0 with the paired interval excluding 0.
- **The ceiling for the forecaster on this task** (P50's calibration): truth minus `cv` on true positions is 4.0
  points [-7.2, -0.6]. A forecaster cannot gain much more than that here. P50's bar (68.0%) asked for 7 points over
  `slots_cv`, most of it perception, which a forecaster cannot recover.

**About 25 minutes:** two runs of about 12 minutes.

### Step back on M3, 23 November 17:21: P34's task cannot show a forecaster's worth; P66 tests where reactions matter

**Rungs on M3 without progress:** P50 (JEPA 58.2% against `slots_cv` 61.0%) and P65 (with persistence, 58.9%
against 62.4%, -3.5 [-7.0, 0.0]). P64's diagnostics in between. By the two-rung rule, a reassessment and a new path.

**First principles, from the measurements:**
1. **The task's outcome is mostly the time limit and perception.**
   - The simulator itself times out on 25% of tasks.
   - Slot-based forecasters' contacts come from obstacles the slots had lost (D4).
   - A perfect forecaster on true positions beats constant velocity by only 4.0 points.
2. **The reactions in this world are benign.** Yielding obstacles step away, pausing ones stop, and the agent outruns
   every obstacle. Constant velocity on true positions makes almost no contact (0.032 a task).
3. **Interaction-aware prediction pays where the robot can exploit how others react.** This is the "freezing robot"
   result: Trautman and Krause, IROS 2010. Forecasts blind to interaction make the robot detour round people who would
   have stepped aside.
   - In P50's own runs, the tasks with all three obstacles yielding show truth 85.7% against cv 62.9% (23 points),
     but only 35 tasks.
4. **Spurious action responses are real** (D1), but the cost only sees obstacles within 7.5 px, inside the reaction
   radius, so on this cost they barely matter (D2, D3).

**The new path, P66: M3 on tasks where the reactions matter.** P50's tasks and seeds, with all three obstacles yielding
(`--kinds yielding`), drawn the same, kinds still hidden from every forecaster.
- **Step 1, calibration on true positions** (truth and cv, 1,000 tasks, limit 32, minutes, no learned parts). It goes
  on only if **truth - cv is at least 10 points with the paired interval excluding 0**. Otherwise the task has no
  headroom and M3 closes on the top-down toy as perception-limited.
- **Step 2:** `slots_cv` and `jepa`, both with P65's persistence (6), which cut contacts for both. Bar: **`jepa` -
  `slots_cv` above 0, paired interval excluding 0.** Also reported: the share of truth - cv the JEPA recovers.
- **The caveat, stated:** the kind was chosen after seeing P50's breakdown (35 tasks). The 1,000-task calibration is
  the check. P50's mixed task stays in the record as it is.
- P49's world model was trained on the uniform mix of kinds (a third yielding), so these dynamics are in its training
  distribution.

### P62b. The egocentric world model at 100,000 steps (justified over 45 minutes, set out 23 November 17:21)

**Why longer than 45 minutes:**
- You approved a 100k-step egocentric run in the background (20 November).
- 8,000 to 30,000 steps improved every kind of window, by 0.37 px overall (P62).
- The top-down lesson (P47) was that short schedules cut learning short.
- About 54 minutes alone at 31 steps a second. It checkpoints every 5,000 steps and resumes on restart.

Otherwise P62's setting, unchanged. Bar: at least 0.3 px better than P62's 4.09 at 8 steps (to 3.79 or less). It
runs on the GPU beside P66's calibration, which uses the CPU.

### P68. Learn the response: a counterfactual loss on paired branches (approved and launched 23 November 18:00; proposed 17:51)

**Why:** P67. The planner needs the forecast's change across tapes, and the learned-slot JEPA explains less than none
of it. The response is about 1 px over 4 steps, buried in 3-7 px of forecasting error, so a loss on outcomes alone
ignores it. Paired same-context branches isolate it: the same history and slots, two tapes, and the difference
between their outcomes is caused by the action alone.

**What changes (one thing):** the world model's loss gains a term on branch differences.
- Data: the hard toy's existing training branches (2,000 x 3 moments x 4 tapes x 16 steps), frames drawn from the
  labels with the episode's own bars. The frozen P38h slots are carried from the episode up to the moment and then
  through each branch, and cached as the main episodes are.
- Loss: the slot states predicted under tapes a and b, from the same history, matched to their slots. The term is
  | (predicted_a - predicted_b) - (observed_a - observed_b) | (L1, by spread, as now), weighted equal to the outcome
  loss.
- The robot could not replay a real moment under two tapes. In simulation it can: the Go2 work trains in Genesis, so
  this is data from the simulator, not labels.

**Bars, set before:**
- **P67's response explained above +0.3 at 4 steps** (from -0.15), on the same 200 tasks.
- Open-loop forecasting no worse than P49 by more than 0.2 px at 8 steps (2.73).
- **Then P66 again** (all-yielding, 1,000 tasks): `jepa` - `slots_cv` above 0, with the paired interval excluding 0.

**Cost:** drawing and caching the branches about 10 minutes; training 8,000 steps about 5 minutes; P67 2 minutes;
P66 15 minutes.

**As launched:**
- The R9700 is shared with another job (`qwen-h3-video`, 22.8 GB, since 15:24), so each of these runs is capped at 8%
  of VRAM and uses small batches. Branch caching about 12 minutes; training about 13 minutes.
- **Checked before the run:** on the validation branches, slots stay within 0.33 px of their obstacles through 16 steps
  (median). Their approach-minus-retreat difference matches the true one (slope 0.95; error 0.84 px where the true
  difference is over 1 px), so the targets carry the response.

### P68b. The counterfactual term on the obstacles only (set out 23 November 18:24)

**Why:** P68 failed because the agent's own slot carried 68% of the term. One change: that slot (within 3 px of the
robot's known position at the branch moment) is left out of the term, so its spread is the obstacles' own
(`--set branch_self=false`). The bars are P68's: P67's response explained above +0.3 at 4 steps; open loop 2.93 px or
less at 8 steps; then P66.

### P68c. The robot's own slot flagged in the world model's input (set out 23 November 18:43)

**Why:** P68b. The response is geometry relative to the robot, and nothing tells the model which slot the robot is.
This is the outside review's robot-identity flag (P63, coded on 20 November), now for this reason rather than
P50's.
- One change on P68b: `self_flag` in the world model's input, as the slot on the robot's known position with the
  largest mask (proprioception).
- On the Go2 the robot is not in view. The egocentric analogue is an explicit ego token, or positions relative to
  the view's centre, which the egocentric toy already has.

**Bars:** P68's, unchanged. P67 explained above +0.3 at 4 steps; open loop 2.93 px or less; then P66.
- **The third attempt on this path.** If it fails, a literature review before anything else.

### Step back after P68-P68c, and P69 (set out 23 November 18:58)

**Three failures on the counterfactual path** (P68, P68b, P68c). Each fixed something: the false responses are gone,
and forecasting is the best yet at 2.50 px. But the response to the planner's tapes stays near 0 (P67 +0.03,
bar +0.3).

**Literature** (searched 18:58; seen as abstracts or snippets):
- Action-insensitivity is the default failure of action-conditioned latent world models. Standard recipes,
  inverse dynamics included, fail to make predictions depend on the action; the fix reported is a contrastive action
  loss (LIBERO-JEPA).
- Separating the world's own change from the action's: DWM (arXiv 2607.18715), a world-contrastive term and an
  action residual.
- SACSoN (arXiv 2306.01874): the reaction measured against the forecast with the robot standing still. Our "hold"
  branch is that reference.
- Likelihood-trained forecasters miss rare responses and leave planners over-conservative (Kedia et al., arXiv
  2602.23109).
- Per-plan reaction estimates are reliable only over short horizons (Amann et al., arXiv 2504.15098).

**First principles, on our own loss:** the counterfactual term is L1, which learns the *median*. The flee response
happens in about a third of tapes (32% react in P67), and whether it happens turns on how close the robot passes. If
the model cannot place that threshold exactly, the median response is zero and it predicts none. A squared loss
learns the *mean*, the expected response, which is what a planner weighing tapes needs. P67's measure (variance
explained) is a squared-error measure too.

**P69:** P68c with the counterfactual term squared (`branch_loss='squared'`, each half by its own variance). One change.
**P69b, beside it on the free GPU:** P68c's setting at 30,000 steps, because P62b showed this recipe undertrained at
8,000 (30k to 100k: 4.09 to 3.43 px).
- Bars, as P68's: P67 above +0.3 at 4 steps; open loop 2.93 px or less.
- **If neither moves the response, the new path is the decomposition:** the hold branch's forecast plus a separately
  learned response head, trained on (tape - hold).

### P70. Perception or learning? P68c's world model on true states (diagnosis only; set out 23 November 19:28)

**Why:** the learned-slot JEPA explains 3-9% of the response to the planner's tapes, against an achievable 50%
(P67's kind-blind ceiling). Either the slots' noise blocks it, or the world model does not learn it.
- **The test:** the same world model and training (P68c: the robot's flag, the counterfactual term without the
  robot's slot, L1, 8,000 steps) on true states from the labels (`true_cache.py`). Slot 0 is the agent and slots 1-3
  the obstacles; masses 28 px times visibility; vectors a fixed random code per slot.
- It is scored by P67 on the same 1,230 moments with true-state inputs (`counterfactual_ceiling.py`, `TRUE_WORLD`).
- Labels are inputs here, so this is a diagnosis and never a recipe.

**Reading, set before:**
- at least +0.3 at 4 steps: perception limits the response, and the slots need work;
- under +0.15: the world model's learning limits it (architecture, objective, length);
- in between: both.

It runs after P69b, alone on the GPU (two at once ran each at about a third of solo speed).

### P71. An interaction head: the response made structural (approved 23 November; set out 20:17)

**Why:** six runs (P68 to P70) never gave the planner's response. On true states the model ignored actions entirely
(P70): the action reaches every slot alike through AdaLN, starting from zero, so the loss can be met while
ignoring it. Following DWM (arXiv 2607.18715) and SACSoN (arXiv 2306.01874), the response gets its own path.

**The change** (`interaction`, `models.slot_world.interaction_response`): each non-robot slot's position step gains
`h(geometry, action) - h(geometry, 0)`.
- `h` is a 2-layer MLP (128 wide). Its features:
  - the slot's position relative to the robot's slot (found by `self_flag`) over the 12 px reach, and its distance;
  - its last step relative to the robot's;
  - the robot's action;
  - its own last two steps, where a kind shows.
- At rest, the response is zero by construction: the "hold" reference.
- The robot's own slot gets none. The last layer starts at zero, so the model starts as P68c.
- Everything else as P68c: the robot's flag, the counterfactual term without the robot's slot, L1, 8,000 steps.

**Stage 1, P71a (true states, diagnosis):** can the structure learn the response at all, with perception perfect?
- Bar: P67 explained at least +0.3 at 4 steps with the true-state forecaster (ceiling +0.50).
- Also checked: the robot's own forecast follows the tape (P70's did not).

**Stage 2, P71b (learned slots):** bars as P68's. P67 at least +0.3 at 4 steps; open loop 2.93 px or less; then P66.
- At 8,000 steps, to compare with P68c. 30,000 steps (as P69b) if it moves the response but falls short.

The stages run one after the other, alone on the GPU, about 25 minutes in all.

### P71c. The head trained by squared error alone, the rest by L1 (set out 23 November 20:34)

**Why:** P71a. The head's output stayed at zero because L1 learns the median response, which hidden kinds make zero.

**The one change** (`head_squared`): two passes a step.
- **The base pass:** the world model's L1 losses (outcome and counterfactual), with the head's output held fixed.
  It trains everything but the head, so the obstacles' own motion stays robust to jumpy tracks.
- **The head pass:** the same losses squared, with the base's output held fixed. It trains the head alone: the mean
  response given the geometry and the action.
- The gradients were checked to separate exactly.

**Stages and bars as P71:**
- P71c-a, true states: P67 at least +0.3 at 4 steps.
- P71c-b, learned slots: P67 at least +0.3; open loop 2.93 px or less; then P66.

Run alone after P71b, about 30 minutes for both (two passes a step).

### P72. Position errors at the scale of the motion (set out 23 November 21:17)

**Why:** P71c's failure showed the loss scales position errors by the spread of absolute positions (17.6 px), so a
1 px error costs 0.057 while steps (1.2 px) and responses (about 1 px) live at that scale.

**The one change** (`step_scale`): in the outcome loss, the position part is scaled by the spread of one step's motion
(mass-weighted, per batch) instead. Everything else is P71b's: the interaction head, the robot's flag, the
counterfactual term without the robot's slot (already scaled by its own differences), L1, 8,000 steps.

**Stages and bars (P71's):**
- P72a, true states: P67 at least +0.3 at 4 steps; the main model must learn the motion (open loop under P70's 1.42 px).
- P72b, learned slots: P67 at least +0.3 at 4 steps (P71b +0.21); open loop 2.93 px or less; then P66.

Alone on the GPU, one after the other, about 30 minutes.

### P73. A memory of each obstacle's kind (approved 23 November, overnight; set out 22:01)

**Why:** P71b and P72b predict about 40% of the response for obstacles not yet met (+0.23 to +0.27) but nothing for
those met before (+0.01, against a ceiling of +0.58). The head reads only the last two steps, so a kind once seen is
forgotten. Prior evidence to respect: P27 R5, a 16-frame history alone, did not help action to obstacle.

**The rungs,** each on P72b's setting (the head, the robot's flag, the counterfactual term without the robot's slot,
L1, step-scaled position errors):
- **P73a, the control:** `history` 12 (from 3), so the predictor sees each slot's last 12 frames.
- **P73b, the idea:** P73a plus `interaction_memory`. The head also reads each slot's latent from the predictor, its
  learned summary of those 12 frames. Learned, no hand-made kind features.
- **P73c:** the better of P73a and P73b by P67 at 4 steps, trained 30,000 steps.
  - **Why longer than 45 minutes** (about 85 minutes): training length has paid on every rung where it was tried.
    P47 (2k to 8k), P62b (30k to 100k: 4.09 to 3.43 px) and P69b (8k to 30k: 2.50 to 1.99 px).
- **Then, if any reaches P67's bar:** P66 (all-yielding tasks, 1,000) with it.

**Data:** the training branches re-cached with 12 history frames (frame 0 repeated before an episode's start, and zero
actions there). The planner's forecaster pads the same way at a task's start.

**Bars:**
- P67 at least +0.3 at 4 steps (P72b +0.18; ceiling +0.50).
- Open loop at 8 steps no worse than P72b's on the same moments. With 12 frames, the moments from frame 11 are
  scored, and P72b is rescored there (`--first 11`).
- The memory works if "met before" rises from +0.01 toward its +0.58 ceiling.
- P66: `jepa` - `slots_cv` above 0, paired interval excluding 0.

**Running unattended:** one service, one stage after another, alone on the GPU, each run capped at 30% of VRAM (the
card is otherwise free). Each stage logs the GPU's processes first. If the studio restarts another job, the runs carry
on more slowly. The three-round rule holds: if P73a-c all fail, stop and step back, not a fourth variant.

### P74. The data, not the model: an exploratory policy (prepared overnight, 23:03; runs after P73)

**Why, from first principles, after P68 to P73** (twelve runs on the response; the best +0.21 against a +0.50 ceiling):
1. **The data's policy holds each action for 5-20 steps when chasing, 1-5 otherwise.** History alone predicts the
   robot's next step ("same as last" is wrong by only 1.06 px), so a model need not use the action. On true states,
   none did (P70, P71a, P72a: actions zeroed changed nothing, even for the robot).
2. **Responses are rare** (29% of branch pairs differ by over 1.5 px), and L1 treats them as outliers.
3. **The planner asks about tapes whose steps vary by 2 px**, which the data never shows.

**The literature's remedy is exploratory, interventional data:** random-action episodes for PlaNet- and Dreamer-style
models and for SOLD's slot world model; interventions in Do-JEPA. Actions that cannot be predicted from history must
be used, and their effects are then causal, not correlational.

**The one change:** the data's policy. `Explore` keeps Interactive's segments, a random obstacle chased in about
half, so interactions stay as common (the agent within reach 52.8% of steps, against 52.4%). But it draws a fresh
action every step: chasing with 1.5 px of noise a step (Interactive 0.7), otherwise a new random action every step
(Interactive every 1-5).
- "Same as last" is now wrong by 2.26 px a step.
- The data: `outputs/data/reactive_balls_hard_explore` (2,000 training and 200 validation episodes, the same 4-tape
  branches, the hard variant's own seeds for the new policy).

**Rungs, both on P72b's setting** (the head, the robot's flag, the counterfactual term without the robot's slot, L1,
step-scaled errors, 3 frames, 8,000 steps):
- **P74a, true states (diagnosis):** does the action pathway open? Bars: the robot's own forecast follows the tape
  (actions zeroed clearly worse); P67 with true-state inputs at least +0.3.
- **P74b, learned slots** (P38h's slots cached on the new data, branches likewise). Bars: P67 at least +0.3 at 4 steps
  (P72b +0.18); open loop on the usual validation (interactive policy) 2.93 px or less. Then P66 if it passes.

### P75 and P76 (approved 24 November 01:04, overnight)

**P75, planning with P73c:** M3 on P66's all-yielding tasks.
- **Why now, though P67 is short of +0.3:** P73c explains half the kind-blind ceiling (+0.25), and the paper needs the
  best model's planning number.
- **The run:** 1,000 tasks, limit 32, persistence 6, kinds hidden, against P66's `slots_cv` (76.5%).
- **Bar, set before:** `jepa` - `slots_cv` in success without contact above 0, with the paired 95% interval
  excluding 0.
- **Also reported:** the share of truth - cv (+10.7) recovered, and the timeouts.

**P75 runs over 45 minutes (noted 02:40, while running):** I estimated about 40 minutes from P50's JEPA run (12
minutes at 3 frames), but with 12 frames the predictor attends over 96 tokens instead of 24, up to 16 times the
attention a forecast. At 02:35 it had run 87 minutes. It is left to finish (about 03:30-04:00) rather than discard
the work, since its planning number is the night's deliverable. P76 then runs to about 09:30. A shorter variant for
next time: 300 tasks (P50's calibration showed that resolves differences of about 6 points).

**P76, P73c's setting at 100,000 steps** (a fresh run; resumable from checkpoints every 5,000 steps).
- **Why longer than 45 minutes** (about 5.5 hours): training length has paid every time. On this measure, P73a to
  P73c (8k to 30k) took the response from +0.11 to +0.25 and the forecast from 1.76 to 1.03 px. P62b (30k to 100k) cut
  the egocentric error by 0.66 px.
- **Bars:** P67 at least +0.3 at 4 steps; open loop at 8 steps no worse than P73c's 1.03 px on the same moments. If it
  passes, P75's planning test is repeated with it.

**Meanwhile, coded but not run:** the mixture response head. One response per hypothesised kind, with learned
probabilities, so the loss cannot settle on the median "no response". For the morning.

### P77. A mixture response head (coded 01:06 on 24 November; not run, for your approval)

**Why:** with hidden kinds the response is multi-modal: flee, stop, or carry on. L1 learns the median, which is
"no response" (P71a). The kind-blind ceiling (+0.50) is the probability-weighted mean.

**The change** (`interaction_modes`, `mixture_world_losses`):
- The head gives M = 3 responses per slot, each `h_m(geometry, action) - h_m(geometry, 0)`, and M probabilities from
  the slot's geometry and own steps.
- **Training, winner-takes-all** (multiple hypotheses, Rupprecht et al. 2017): each mode is rolled out with every
  slot holding it through the window, as a kind holds. Each slot counts its best mode's error (L1, step-scaled), and
  the probabilities learn which mode won (cross-entropy at the history's frames, weight 0.1, off the robot's slot).
- **Forecasts and planning** use the probability-weighted response.
- Unit tests: the expected response is the weighted mean; the modes and the probabilities both get gradients; never
  on the robot's slot.

**Proposed run:** on P73c's setting (12 frames), 8,000 steps first, then 30,000 if it moves. Bars as P73's (P67 at
least +0.3; open loop no worse on the same moments). It costs about 3 times the compute a step (3 rollouts).

### P79. The action reaches the world only through the head (set out 24 November 08:00, after P76 and P78; run at once under the iterate rule)

**Capability tested:** obstacles' responses to the planner's tapes that hold over the planner's 12-step horizon.

**Why (P78, STATUS):**
- The JEPA's response explained peaks at 2-4 steps and falls with the horizon, to -0.35 at 12 steps for P76. The
  kind-blind references rise instead (median +0.60, mean +0.55 at 12).
- With the head zeroed, the predictor alone still responds to the tape, through its AdaLN action conditioning on every
  slot: right at 1-2 steps, wrong beyond, and worse the longer it trains.
- Cutting that path at inference, on the trained P76 with no retraining, takes 12 steps from -0.35 to +0.12 and 8
  steps from -0.04 to +0.21.
- Like the interaction networks' factorisation (Battaglia et al. 2016) and DWM's, the robot's influence then goes
  through one function of where each obstacle is relative to the robot.

**The change, one** (`action_blind`):
- The predictor's AdaLN conditioning gets a zero action at every frame. It still sees the robot's slot: where the
  robot is and has been, and so whether an obstacle reacted before.
- The interaction head acts on the robot's own slot too. The robot's step from its action is learned, not given.
- Everything else is P73's setting: 12 frames, the head, the robot's flag, the counterfactual term, L1, step-scaled
  errors.
- Unit tests: without the head the predictor ignores the action (a check that fails without P79); the head moves the
  robot and obstacles, and nothing at no action.
- GPU against CPU on a real batch: loss equal to 1e-6, gradients to 2e-6.

**Run:** 8,000 steps (about 25 minutes), against P73a (P73's setting at 8,000 steps). If P67 at 8 steps reaches
+0.15 or more (P73a +0.02), it repeats at 30,000 steps against P73c, about 1.5 hours. That is over the 45-minute
default, on the same grounds as P73c: training length has paid on this measure (P73a to P73c, +0.11 to +0.25).

**Bars, set before:**
- P67 at 8 steps at least +0.3. The kind-blind median reference is +0.54 there.
- P67 at 12 steps above 0 (P76 -0.35, P73c -0.03).
- P67 at 4 steps no worse than the same-length run: P73a's +0.11 at 8k, P73c's +0.25 at 30k. The 4-step median
  reference is +0.27, so the old +0.3 bar there is above what L1 is expected to reach; P77 targets that part.
- Open loop at 8 steps no worse than the same-length run on the same moments: 1.76 px (P73a) or 1.03 (P73c). The
  robot's own slot is reported beside (P73a 0.65 px at 8 steps, P73c 0.51).

**P79b, approved 24 November 08:40 (your choice):** P79a missed the +0.15 gate at 8 steps (+0.08), but beat P73a at the
same length on every measure, and away from contact its response held to 12 steps (STATUS). P79 is repeated at
30,000 steps against P73c, overriding the gate. About 1.5 hours. Bars as above, against P73c: +0.3 at 8 steps, above
0 at 12, no worse than +0.25 at 4, open loop at most 1.03 px. The contact split is reported beside.

**Not changed:** P77 (the mixture head) stays coded and not run. It targets the other part of the gap: the response
size at short horizons, where the JEPA sits at the L1 median.

### P80 and P81 (approved 24 November 10:55, your choice after P79b)

**P80, planning with P79b:** P75's test repeated, with M3 on P66's all-yielding tasks (1,000 tasks, limit 32,
persistence 6, kinds hidden).
- **Capability tested:** whether the better response to the planner's tapes becomes better planning past yielding
  obstacles.
- **Why, though P79b fails its 8-step bar** (+0.22 against +0.3): it is the best response yet at every horizon, and
  the first positive over the planner's whole 12 steps. On the tapes without contact it is +0.29 at 8 steps (STATUS).
  Your choice overrides the response gate.
- **Bar, set before, as P75's:** `jepa` - `slots_cv` in success without contact above 0, with the paired 95% interval
  excluding 0. Also reported, paired on the same tasks: against P75's P73c run, and the contacts.
- **Length:** P75 took 1 hour 40 minutes. That is over the 45-minute default, on P75's grounds: the planning number
  is the deliverable, and 1,000 tasks resolve about 3.5 points.

**P81, P77's mixture head on P79's setting:** `interaction_modes = 3` with `action_blind`, 8,000 steps, against
P79a (P79's setting at 8,000).
- **Capability tested:** the response's size. P79b's slope on the tapes without contact is 0.33 at 8 steps, against
  the kind-blind mean's 0.48.
- **The change, one:** P77's head (PLAN, above) on P79a's setting.
- **With `action_blind` the head also moves the robot's slot.** The robot's own step is not split into kinds: every
  mode gives the robot's slot mode 0's response. So the probability-weighted mean is that response, and the
  winner-takes-all rollouts all move the robot alike. Unit test, plus a GPU against CPU check on a real batch before
  the run.
- **Bars, set before, against P79a at the same length:**
  - P67 at 4 steps above +0.17, and at 8 above +0.08;
  - the slope at 8 steps above 0.17;
  - open loop at 8 steps no worse than 1.39 px.
  If it passes, a 30,000-step repeat (about 4.5 hours at 3 rollouts a step) comes to you before it runs.
- **Length:** about 75 minutes. P79a's 8,000 steps took 25, and the head rolls out 3 modes a step. Equal steps are
  needed for the comparison with P79a.
- Runs after P80, alone on the GPU.
- **Checks done (11:30):** unit test (the robot's slot alike in every mode; fails without the change); GPU against
  CPU on a real training batch (losses equal to 1e-6, gradients to 9.4e-7); a 250-step smoke run beside P80. The smoke
  ran at 1.4 s a step on a shared GPU. Alone, expect about half, so the run may take up to 1.5 hours. That is still
  over the 45-minute default on the grounds above.

### P82. P79 at 100,000 steps (set out 24 November 13:43, after P81, under the iterate rule)

**Capability tested:** the response's size and its hold over the planner's horizon, from training length alone.

**Why:**
- P81 failed and the mixture is closed (STATUS).
- Training length has been the most reliable lever under P79. Going from 8,000 to 30,000 steps took P67 at 8 steps
  from +0.08 to +0.22 and its slope from 0.17 to 0.28.
- P76 (100,000 steps) hurt the response only through the predictor's own action path (P78), which P79 removes. So
  this run also tests that diagnosis: under P79, longer training should stop hurting the response.

**The change, one:** 100,000 steps instead of 30,000; P79b's setting otherwise. Resumable from checkpoints every
5,000 steps.
- No code change on its path since P79b. GPU against CPU on a real batch for P79's loss, 13:42: losses equal to 1e-6,
  gradients to 1.5e-6.

**Length:** about 5 hours (P79b's 30,000 steps took 1.5). That is over the 45-minute default, on P76's grounds.

**Bars, set before:**
- P67 at 8 steps at least +0.3, and at 12 steps above 0;
- at 4 steps no worse than P79b's +0.31;
- open loop at 8 steps no worse than P79b's 0.94 px.
The untouched-tape and contact splits are reported beside. If it passes the 8-step bar, P80's planning test repeats
with it (about 1 hour 40 minutes), as P76's plan set.

### P83. P79 with the counterfactual term working (set out 24 November 19:00, after the reassessment; approved 19:14, your choice: P83a, then P83b)

**Capability tested:** the response's direction, from the counterfactual term with the robot found at the moment.

**Why:**
- P82 failed and is the second rung without progress since P79b, so the ledger rule stops the iteration.
- The reassessment (STATUS) found the limit is the response's direction, not its size.
- It also found that the counterfactual term, which trains exactly that, has given no gradient in 79% of samples
  under `action_blind` since P73. The trainer found the robot at history frame 2, 9 frames before the moment.

**The change, one:** `world_cached.branch_robot` reads the history's last frame. P79's setting otherwise.
- The unit test and the GPU-against-CPU check on the branch term were done at 18:45 (STATUS).

**Rungs, as P79a and P79b:**
- **P83a: 8,000 steps (about 41 minutes), against P79a.** Bars: P67 at 8 steps above P79a's +0.08, with the direction
  above P79a's 0.33; open loop at 8 steps no worse than P79a's 1.39 px. The branch term should now fall in training.
- **P83b: 30,000 steps (about 1.5 hours), only if P83a passes, against P79b.** P82's bars: P67 at 8 steps at least
  +0.3, at 12 steps above 0, at 4 steps no worse than +0.31; open loop at 8 steps no worse than 0.94 px.
- If P83b reaches +0.3 at 8 steps, P80's planning test repeats with it (about 1 hour 40 minutes).
- Reported beside each: direction and size at 2 / 4 / 8 / 12 steps, the per-step direction, and the contact splits.

### P84 and P85 (set out 24 November 21:20, after P83b, under the iterate rule)

**P84: planning with P83b.**
- **Capability tested:** whether the better response shows in planning (milestone M3).
- **Why, outside P83's gate:** P83b misses the 8-step bar narrowly (+0.26), but it is the best response at 8 and 12
  steps. On the untouched tapes (the ones a planner chooses among) it reaches +0.35 at 8 steps. P80 ran with P79b
  (+0.22) on your choice, so this is a like-for-like test of the response's gain.
- **What runs:** P80's test exactly (1,000 all-yielding tasks, limit 32, persistence 6, kinds hidden), about 1 hour 40
  minutes, paired against `slots_cv` and P79b.
- **Bar, M3's:** the JEPA above `slots_cv` with the paired 95% interval excluding 0. Contacts reported beside.

**P85: the counterfactual term at three times the weight.**
- **Capability tested:** the response's direction along the rollout.
- **Why:**
  - The direction still limits P83b (0.52 at 8 steps; +0.3 needs 0.55 at the best size).
  - The term at weight 1 improved the first few steps but not the decay along the rollout (each step's aim, 0.55 at
    step 1 to 0.14 at 12, as in every model).
  - The term is the only part of the loss that sees the difference two tapes make. In training it was still falling
    at 30,000 steps (0.46 at 15,000, 0.40 at 30,000).
  - If three times the weight does not move the later steps' aim, the decay is not a matter of how much the loss asks
    for it. That would point at the head's inputs or at the rollout itself.
- **The change, one:** `branch_weight` 3 instead of 1; P83's setting otherwise. No code change since the GPU-against-
  CPU check at 18:45.
- **P85a: 8,000 steps (about 25 minutes), against P83a.** Bars: P67 at 8 steps above P83a's +0.18, with the direction
  at 8 above its 0.43; open loop at 8 steps no worse than 1.39 px (P79a's; a heavier counterfactual term may cost the
  forecast a little).
- **P85b: 30,000 steps (about 1.5 hours), only if P85a passes, against P83b.** P82's bars: P67 at 8 steps at least
  +0.3, at 12 above 0, at 4 no worse than +0.31; open loop at 8 steps no worse than 0.94 px.
- If P85b reaches +0.3 at 8 steps, P80's planning test repeats with it.
- **Order:** P84, then P85a, then P85b, one GPU process at a time; all done by about 01:30, or 03:10 with planning.

### P86. The planning test re-baselined at 48 steps (approved 24 November 23:30, your choice: review and re-baseline)

**Why:** at 32 steps even the truth forecaster times out on 14% of tasks, and the planner's own settings move it by 6
points, more than the forecasters' differences. At 48 steps truth completes 98.5% cleanly (STATUS, the planning
test's ceiling).

**The change, one:** the limit, 48 steps instead of 32. Everything else is P66's test: the same 1,000 all-yielding
tasks and seeds, kinds hidden, the planner and its cost unchanged, persistence 6 for the slot forecasters.

**What runs:**
- On CPU, beside the GPU runs: truth; `marginal`, new: the simulator with each obstacle's kind set to each of the
  three, averaged, the fair ceiling for a model that cannot know the kinds (unit tests); `cv` on true positions.
- On the GPU, one at a time: `slots_cv`, then the JEPA with P83b (the best response). About 3 hours in all; done
  about 02:45.

**What it reports:**
- the headroom (truth - `slots_cv`) and the fair headroom (`marginal` - `slots_cv`), against 32 steps' 9.5 points;
- P83b - `slots_cv`, paired, with M3's bar (above, the 95% interval excluding 0), and the share of the fair
  headroom it recovers; contacts beside.

**Not changed:** a time term in the planner's cost. That is a second change, for later if 48 steps is not enough.

**Meanwhile (no runs):** the step-back review of the late steps' response, from first principles and the
literature, written for you before anything more is built.

**The planning measure from now on (M3b; approved 25 November 01:10, set before P83b's result came in):**
- **The test:** P86's, at 48 steps: the same 1,000 all-yielding tasks, kinds hidden, the planner unchanged.
- **The main reading:** steps to the goal, paired task by task, on the tasks both runs complete without contact
  (`diagnosis/paired_steps.py`: the mean difference and its paired bootstrap 95% interval).
- **The guard:** clean success at 48 steps, paired (`diagnosis/paired.py`).
- **The bar, for a learned forecaster against `slots_cv` (constant velocity on the same slots):**
  - faster: the steps' 95% interval wholly below 0; and
  - no less successful: the clean-success difference's 95% interval reaches 0 or above.
- **Reported beside:** the share of the fair headroom recovered. The fair headroom is `marginal` against `slots_cv`,
  1.43 steps [1.88, 0.99] on 931 tasks.
- **The other references, against `slots_cv`:**
  - truth: −2.32 steps [−2.78, −1.86] on 933 tasks;
  - `cv` on true positions: −0.45 [−0.90, −0.01] on 914, so the slots' own noise costs about half a step.

### P87. The interaction head on the robot's next position (approved 25 November 01:10; docs/REVIEW_2026-11-24.md)

**Why:** REVIEW_2026-11-24.md, section 3.
- The toy's obstacles react to where the robot is, not to what it did.
- P79's head gives only the action's marginal effect, h(a) − h(0). The presence part (fleeing from a robot already
  near) is left to the predictor, which does not read the robot (`held_robot`: no change).
- So each later step's response is aimed worse, in every model.

**The change, one:** `presence` on P83's recipe (`--set world` adds `"presence": true`).
- **The obstacles:** each one's response is φ(its position relative to the robot's predicted next position over the
  reach, that distance, its own last two steps), with no minus φ at rest.
- **The robot:** its own slot keeps P79's head.
- **The robot's next position:** the predictor's step plus that head's, detached. It is an input to the obstacles'
  reaction, as the ego's state is in interventional prediction (Tang et al. 2022); the obstacles' errors don't move
  the robot's forecast.
- **Code:** `models/slot_world.py` (`presence_response`).
- **Unit tests:** seven, in `tests/unit/test_slot_world_presence.py`:
  - φ starts at no response;
  - the obstacles follow the robot's next position, not how it got there;
  - standing beside an obstacle moves it;
  - no response without the robot found;
  - the obstacles' errors train φ and not the robot's head;
  - predict and rollout use it;
  - the setting is checked.
- **GPU against CPU (`diagnosis/presence_device_check.py`):**
  - the branch term is equal (0.711740);
  - φ's gradients agree to 0.1–0.5%;
  - the worst tensor is 4.8%, on gradients of about 1e-8. The CPU against itself, changing only the thread count,
    differs by 0.8% median and 2.0% at worst on the same tensors: rounding, not a fault.

**The rungs (bars from the review, section 6):**

| Rung | Run | Against | Bars |
|---|---|---|---|
| P87a | 8,000 steps, about 25 minutes | P83a | P67 explained at 8 steps above +0.18; each step's aim (direction) at 8 above 0.17; forecast at 8 steps no worse than 1.39 px; false responses (below) |
| P87b | 30,000 steps, only if P87a passes | P83b | P67 explained at 8 at least +0.3, at 12 above 0, at 4 at least +0.31; forecast no worse than 0.94 px; false responses (below) |

- **False responses** (`diagnosis/false_response.py`, P78's reading): on the moments where no tape moves the obstacle
  (9%), the predicted response energy at 8 steps is at most 0.01 of the true total, the level P78 called gone.
  P83b's is 0.000; its RMS there is 0.19 px at 8 steps (P79b 0.36), reported beside. The review left this bar
  unnumbered; this is its number, set before the run.
- **P87b's length:** 30,000 steps take about 92 minutes, over the 45-minute default. The justification is P83b's: the
  comparison is with P83b at the same length, and P79b and P83b showed 8,000 steps under-train the response.
- **If P87b reaches +0.3:** M3b with P87b (about 2.5 hours on the GPU).
- **What a failure would mean:**
  - the later steps' aim unchanged: the review's reading is wrong, a fourth failure in a row; step back again;
  - the aim better but false responses over the bar: φ must learn to be silent out of reach, the next rung.

### P88. P87's head made local: within 24 px of the robot's next position, and zero at that edge (approved 25 November 05:45, your choice after the reassessment)

**Why:** P87a's φ learned no response (STATUS, P87a).
- Its output was 0.83 px RMS that is the same on every tape, against 0.007 px that depends on the robot.
- Without a subtraction, the world loss trained it on all the predictor's own-motion errors, everywhere, and those
  swamp the small, rare response.
- The causal form (the obstacle reacting to where the robot will be) was never tested.

**The change, one:** `presence_radius` 24 on P87's recipe. Within 24 px of the robot's next position the response is
φ(rel) − φ(rel scaled to the edge, the same own steps); beyond, zero.
- **An offset that ignores the robot cancels exactly.** The last bias gets no gradient, so φ cannot be an own-motion
  corrector.
- **The response is continuous,** zero at the edge.
- **No response beyond the radius by construction,** P71's guarantee, back for distant obstacles.
- **Standing beside an obstacle still moves it:** φ(near) − φ(edge) ≠ 0. That is the presence effect P79's head left
  out.
- **Literature:** graph network simulators' connectivity radius (Sanchez-Gonzalez et al. 2020); molecular dynamics'
  shifted-force cutoff.
- **The radius is a hand-set scale,** as REACH_PX is already. 24 px is twice the toy's reach, leaving room for the
  robot's and the obstacle's steps and the slots' position noise.
- **Code:** `models/slot_world.py`. Three new unit tests: none beyond the radius and continuous at its edge; an offset
  that ignores the robot cancels (and P87's form could learn one); the setting is checked.
- **GPU against CPU (`diagnosis/local_device_check.py`):** the branch term is equal (0.711738); φ's gradients agree
  to 0.1–0.2%; the last bias's gradient is 0.

**The rungs:** as P87's, the same bars.
- **P88a:** 8,000 steps against P83a, about 25 minutes.
- **P88b:** 30,000 steps against P83b, about 92 minutes, only if P88a passes. The same justification as P87b's.
- **M3b with P88b** if it reaches +0.3 at 8 steps.
- **Read beside:** `presence_probe.py`, the tape-dependent against the tape-mean part of φ at step 1.

### P89. After the step back: where P83b's gain comes from, and the training-to-test gap (approved 25 November 09:15, your choice: measure the gap + the ablation)

**P89a, the attribution ablation (GPU):** M3b with P83b, the obstacles' response switched off (`slot_planning
--no-obstacle-response`: the head moves the robot's slot only, so no action reaches the obstacles; unit test).
- **Read:** paired steps to the goal and clean success against P83b and against `slots_cv`.
- **What it decides:**
  - if P83b is clearly faster than its ablation (the paired interval wholly below 0), the planning gain is the
    response;
  - if not, it is the better own-motion forecast.
- **Length:** about 2.5 hours, over the 45-minute default. It is the same 1,000-task, 48-step run as P86's JEPA and
  M3b need; it can't be shortened without changing the measure.
- **As launched (25 November, about 11:55, after you gave the GPU back):**
  - The R9700 is shared with `qwen-h3-video` (23.0 GB). So the run is capped at 0.15 of VRAM (5.1 GB; 82% in all)
    with 2,048 rollouts per pass instead of 4,096 (`--memory-fraction`, `--chunk`; the defaults are unchanged).
    Each rollout is computed on its own, so the chunk size doesn't change the result.
  - It may take up to about 3 hours if the video service is busy at the same time. That is still the one run M3b
    needs.
  - **Checked before the run** (`ablation_device_check.py`, 256 training-cache moments x 4 tapes, 16 steps, chunks
    of 1,024):
    - GPU against CPU: at most 0.001 px apart with the response on or off. Peak 1.24 GiB.
    - At step 1 the robot's slot is the same with the response on or off (0.000 px). The robot diverges only later,
      through the obstacles it reacts to.
  - **What zeroing removes** (obstacles within 16 px of the robot, the 4 cache tapes):

    | Step | Common to all tapes | Dependent on the tape | Observed move |
    |---|---|---|---|
    | 1 | 0.16 px | 0.35 px | 1.52 px |
    | 4 | 0.39 px | 0.65 px | 1.51 px |
    | 8 | 0.46 px | 0.73 px | 1.75 px |

    Only the tape-dependent part separates one plan from another. So if the ablation loses P83b's gain, part of the
    loss may be a worse forecast common to every plan. A follow-up would replace the response with its mean over
    the candidates, not zero it. That is not set out yet.

**P89b, the gap (CPU and small GPU diagnostics, no training):** why each later step's aim falls to 0.22 by step 8 on
P67 while P83b's own rollout keeps it on the training branches.
- Candidates: the tapes, the kinds, the truth, the selection, the history, and the tapes' speed.
- Each is measured by changing P67's protocol one at a time (`counterfactual_ceiling.py`: KINDS, TAPES, SLOTS) or by
  scoring the training branches differently (`gap_truth.py`).
- A fix is proposed only with the cause measured.

### P90. The counterfactual term on the planner's kind of tape (set out 25 November 12:40; approved 12:44, your choice: approve P90)

**Why (STATUS P89b, parts 4 and 5):**
- On P67's own moments, P83b's response to the training branches' 4 gross tapes is well aimed at every step (+0.68 at
  step 8). On those tapes it beats the kind-blind simulator.
- On the planner's candidates the aim falls to 0.23 by step 8. Those candidates share a heading and differ by 2 px of
  jitter at each step.
- That gross skill comes from the main loss: with the term off, P79a and P79b score almost the same.
- The counterfactual term is the one place the model sees two plans from the same moment. It has only seen gross
  contrasts (hold, approach, retreat, random).
- **The literature:**
  - Ross and Bagnell (2012), agnostic system identification for model-based RL: fit the model on the state-action
    distribution the planner itself queries (DAgger-style), not only on the exploration data's.
  - Lambert et al. (2020), objective mismatch: a model accurate on its data can be poor on the comparisons the
    planner makes.

**The one change:**
- Each training moment of the branch cache gets 4 more tapes, drawn as the CEM's first round draws them: a common
  heading at 3 px a step, plus 2 px of independent noise at each step, clipped to 3 px.
- The heading points at a spot beside the nearest obstacle, offset sideways uniformly within 12 px (the reaction
  radius). So the candidates pass at distances either side of the threshold.
  - The existing approach and retreat tapes use the nearest obstacle the same way. This is data collection, not a
    recipe input.
- The term draws its pair from all 8 tapes, as it already draws from all 4 (`randperm`).
- **The episodes are unchanged:**
  - The 4 old tapes are drawn exactly as before, on the same stream.
  - The new tapes come from a stream of their own.
  - A check confirms the regenerated episodes equal the stored labels.
- Everything else is P83a's recipe (`WORLD` as P83, 8,000 steps).

**Steps and cost:**

| Step | Device | Time |
|---|---|---|
| Redraw the branches with 8 tapes (2,000 training and 200 validation episodes); check the episodes match; unit test | CPU | about 15 min |
| Cache the slots of the branch frames (history 12) | GPU, after P89a | about 15 min |
| GPU against CPU for the term on the new tapes | GPU | 2 min |
| P90a: 8,000 steps | GPU | about 25-40 min |
| P67 on its own tapes and on the branch tapes | CPU | about 15 min |

**Bars for P90a, against P83a (set before; P83a's P67 run on the GPU, 24 November):**
- **P67 on its own tapes:**
  - explained at 8 steps above P83a's +0.18;
  - each step's aim at step 8 above P83a's 0.17 (CPU, P89b part 6: 0.15).
- **The gross skill kept:** P67 on the branch tapes at 8 steps no worse than P83a's by more than 0.05. P83a is rerun
  on the GPU beside it (CPU: +0.71 explained, aim 0.66).
- **Open loop:** obstacles at 8 steps no worse than P83a's 1.31 px.
- **If P90a passes: P90b,** 30,000 steps against P83b (about 1.5 hours, justified as P83b was). Its bars:
  - P67 explained at 8 steps above P83b's +0.26, and each step's aim at 8 above its 0.22;
  - the branch tapes no worse than P83b's by more than 0.05;
  - open loop at 8 steps no worse than P83b's 0.93 px by more than 0.05.
- **If P90b passes:** M3b, about 2.5 hours (the one run the measure needs, as P86), paired against P83b and against
  `slots_cv`.

**Done before the GPU stage (12:55):**
- **The redraw:** 2,200 episodes in one minute. The episodes and the 4 old tapes match the stored data exactly.
- **Unit tests** (`tests/unit/test_cem_branches.py`): 5 pass; the whole suite 428 passed, 5 skipped.
- **The new tapes' contrasts, against the old ones'** (training split):

  | Tapes | Obstacles that react under some tape | ... under some, not all | Spread across tapes at step 8 |
  |---|---|---|---|
  | The 4 old | 50% | 37% | 2.30 px |
  | The 4 planner tapes | 41% | 9% | 0.95 px |

  So the planner tapes mostly differ in when and where an obstacle reacts, not whether. That is P67's regime: its true
  response has a median of 1.0-1.3 px.

### P89c. The ablation that splits P89a's reading: each obstacle's response replaced by its mean over the candidates (set out 25 November 14:40)

**Why:** P89a (STATUS) shows that P83b's planning gain needs the response head. Without it, P83b is 1.17 steps slower
[+0.70, +1.62] and worse than `slots_cv`. But zeroing removes two parts:
- the part that differs between plans;
- the part common to every plan (a better average forecast of obstacles near a moving robot).

Only the first is the paper's claim: predicting how obstacles respond to *this* plan rather than another. P67 found
that part poorly aimed at the planner's fine contrasts (aim 0.22 at step 8), so the common part may be doing the work.

**The one change from P89a:** `slot_planning --mean-obstacle-response` in place of `--no-obstacle-response`.
- At each rollout step, each obstacle's response is replaced by its mean over the task's 64 candidates in that CEM
  round.
- The robot's own step is kept per candidate.
- Everything else is P86's M3b run: 1,000 all-yielding tasks, 48 steps, kinds hidden, P83b, the planner unchanged.

**Read:** paired steps to the goal (tasks both clean) and clean success, against P83b (P86), against P89a (zeroed) and
against `slots_cv`.

**What it decides (set before the run):**
- **P83b clearly faster than P89c** (the paired interval wholly below 0): the plan-dependent part buys speed. The gain
  is the response to the plan.
- **P89c level with P83b** (the interval includes 0) **and clearly faster than P89a**: the gain is the common part, not
  the contrast between plans. That would agree with P67, and P90 would then be the step that has to make the contrast
  count.
- **Anything else** (for example both intervals include 0): reported as not separable at this size, with no rerun.

**Length:** about 2.5 hours on the GPU, over the 45-minute default. It is the same 1,000-task, 48-step run as P86 and
P89a; the measure can't be had from fewer tasks (P84's 32-step run couldn't tell).

**Order:** after P90's GPU stage, which is running and decides the next model. Then the GPU stays one job at a time.
Cap 0.3 and chunks of 4,096 (the defaults; 4,096 is 64 whole tasks), with the R9700 otherwise free.

**Checked before the run:**
- **Unit test** (`test_slot_world_interaction.py`): the robot's step is kept, each task's obstacles get the group
  mean, and identical candidates give the full response.
- **GPU against CPU** (`diagnosis/p89c_device_check.py`; P83b, 256 training-cache moments x 4 tapes, 16 steps, chunks
  of 1,024): at most 0.0011 px apart in every mode; peak 1.24 GiB. The robot's slot is the same at step 1 in every
  mode.
- **The obstacles' spread across the 4 tapes** (mean distance from the tapes' mean):

  | Step | Full response | Zeroed | Mean over the tapes |
  |---|---|---|---|
  | 1 | 0.26 px | 0.00 px | 0.00 px |
  | 4 | 1.32 px | 0.14 px | 0.14 px |
  | 8 | 2.62 px | 0.33 px | 0.36 px |
  | 16 | 4.60 px | 0.87 px | 1.00 px |

  So the mean setting removes the head's part of the spread, as zeroing does. What is left reaches the obstacles
  through the core seeing the robot's slot.

### P91. After P90a: is it the targets' noise or the inputs'? The term's targets from the simulator, for diagnosis (set out 25 November 15:30)

**Why:** P90a failed its guard, and gained almost nothing on the planner's tapes (STATUS P90a).
- On the planner tapes the term's targets, the slots' tracked outcomes, are as noisy as the fine contrast is large.
  They also carry it at about three quarters of its size.
- Two causes fit, and they need different fixes:
  - **the targets' noise:** more tapes a moment, or more moments, would average it out, with no labels;
  - **the inputs' noise:** the slots may not place an obstacle precisely enough relative to the robot for any model to
    resolve when the 12 px threshold is crossed. That fix is in the slots: their precision near the robot, where
    training them with the world model's loss would come in.
- This is P90a's first failure since the step back (P89), so by the iterate rule the next rung runs without waiting.
  It is a diagnosis, because the right fix depends on its answer.

**The one change from P90a:** in the branch cache, each obstacle slot matched to a simulator obstacle at the moment
(within 2 px, not the robot's) takes that obstacle's simulated positions on every branch as its target, in place of
the slot's tracked positions.
- The inputs (the histories), the vectors, the masses, unmatched slots and the main loss are all unchanged.
- **Labels for diagnosis only:** this model is never used in a recipe or for planning.

**Read:** P90a's readings, plus `p90_contrast_truth.py` on the held-out branches (the planner group against the
simulator). The validation cache keeps the slots' targets, so the held-out readings are the same measure as P90a's.

**What it decides (set before the run):**
- **The targets' noise is the limit** if the planner tapes' aim against the simulator rises clearly above P90a's:
  at least +0.05 at steps 2, 4 and 8 (P90a: +0.36, +0.26, +0.21 on the held-out branches). Then the fix without labels
  is more tapes a moment: P92, set out then.
- **The inputs are the limit** if it does not, and above all if the gain shows on the training branches but not the
  held-out ones. Then the fix is in the slots: a reassessment with you, with the joint-training question you raised
  (25 November, about 15:15).

**Length:** about 25 minutes on the GPU (P90a's run), after P89c, so the GPU stays one job at a time. A cache
transform on the CPU first, about 2 minutes, with the GPU-against-CPU check on the new cache.

### P93. After P91: the slots' positions or the world model? P90a with the slots' positions exact (set out 25 November 18:15; your choice at the reassessment)

**Why:** P91 (STATUS) rules out the targets' noise. Given the simulator's outcomes as targets, the model predicts the
planner's fine contrasts no better, even on the moments it was trained on. Two causes are left, and they need
different fixes:
- **the slots' positions:** too imprecise near the robot to tell whether a plan crosses the 12 px reaction radius.
  The fix is in the slots (their precision; joint training with the world model's loss).
- **the world model itself:** the L1 loss, which shrinks a rare response towards 0, or the term's small share of the
  loss. The fix is in the world model; joint training would not help here.

(P92, more tapes a moment, was set out conditionally under P91 and is not run, so this is P93.)

**The one change from P90a:** every position the world model sees or is trained towards is taken from the truth
(`diagnosis/p93_sim_positions.py`).
- **The main cache** (inputs and targets): in each frame, each slot within 4 px of a simulator object (an obstacle or
  the robot) takes that object's true position. 98.7% of slot-frames are snapped, by a mean 1.35 px.
- **The branch caches** (training and held out): each slot within 4 px of an object at the moment takes that object's
  true positions through the whole history and on every branch and step. That is P91's targets plus exact inputs.
  98.9% of slots are matched.
- The vectors, the masses, the slots' detection, the recipe and the length are unchanged.
- **Labels for diagnosis only:** this model is never used in a recipe or for planning.

**Revised before the run (18:22):** the first design snapped the branch caches frame by frame too. It failed the check
below: the planner tapes' targets read only +0.40 → +0.14 against the simulator. Near the robot, a slot often slips
onto another disc, so a per-frame snap copies the wrong object exactly. On the held-out planner tapes at step 8, a
slot is within 4 px of its own obstacle 83% of the time, on the robot 13% and on another obstacle 4%. The median
error is 1.25 px, but the 95th centile is 13.9 px. Taken by identity at the moment, the targets read +1.00 at every
step.

**Measured before the run:** P90a (trained on the slots) on the exact held-out inputs reads +0.37 / +0.23 / +0.18 at
steps 2 / 4 / 8, against +0.36 / +0.22 / +0.16 on the slots' own. Exact inputs alone, for a model trained on the
slots, give at most +0.02.

**Read:** `p90_contrast_truth.py` on the held-out branches, as a 2 x 2: P90a and P93a, each on the slots' positions and
on the exact ones. The planner tapes' aim against the simulator at steps 2, 4 and 8. Also P93a on its own training
branches, to see whether it fits them. The snapped cache's targets against the simulator must read about +1.0, as a
check that the snap worked.

**What it decides (set before the run):**
- **The slots' positions are the limit** if P93a, on the exact positions, rises at least +0.05 above P90a on the
  slots' positions (+0.36, +0.22, +0.16 at steps 2, 4 and 8 on the held-out planner tapes) at all three steps. Then
  the next rung is in the slots: joint training or their precision near the robot, set out with you.
- **The world model is the limit** if it does not. Then the next rung is in the world model (how its loss treats a
  rare response, and the term's share), set out with the result and brought to you.
- **Partial** (a rise at some steps only): reported as it stands, and brought to you.

**Length:** about 25 minutes on the GPU (P90a's run) and a few minutes of CPU for the caches and the 2 x 2. The GPU is
otherwise free. The GPU-against-CPU check runs on the new branch cache first.

### P93b. The L1 hypothesis: P93 with the counterfactual term squared (set out 25 November 18:50; your choice after P93)

**Why:** P93 (STATUS) found that the decay of the fine response over the rollout is the world model's. With exact
inputs and targets, even on its own training moments, the aim falls from +0.50 at step 1 to +0.18 by step 8. Its
response at step 1 is 0.05 px against 0.40 in truth.
- **The hypothesis:** an L1 term learns the median outcome. For a case where the obstacle reacts with probability
  below one half, the median of the observed difference is 0, so the model predicts no reaction. The model's
  uncertainty about the 12 px threshold grows with each rollout step, so more cases fall below even odds, and the
  aim decays.
- **A squared term** learns the mean (the probability times the reaction), so it should keep a graded response where
  L1 gives none.
- **P69's squared term** (23 November, on the slots) responded everywhere, which fits the slots' slips (STATUS P93).
  On exact data there are none, so this tests the loss's form alone.

**The one change from P93a:** `branch_loss=squared` (the term's error squared, scaled by the observed difference's
variance). Everything else is P93a's: the exact-position caches, the recipe and the length. Labels for diagnosis only.

**Read:** `p90_contrast_truth.py` on the exact held-out branches (P93a and P93b), on P93b's own training branches, and
on the slots' held-out branches. The planner tapes' aim against the simulator at steps 4 and 8, and the response's
size against the truth's.

**What it decides (set before the run):**
- **The L1 hypothesis holds** if P93b's aim on the exact held-out planner tapes rises at least +0.05 above P93a's at
  both steps 4 and 8 (P93a +0.19 and +0.18, so at least +0.24 and +0.23). Then the path is a mean-seeking term with
  targets that don't slip. Set out with you.
  - **Added at 19:05, before the result** (your question about LeCun's argument): if it holds, the mean is evidence that
    the outcome has a spread, not a recipe to adopt as it stands.
  - A mean of "flees" and "stays" is a state that never occurs. The collision cost is not linear in that state, so the
    planner needs the spread, not one point. That is LeCun's case for a latent variable in the JEPA's predictor.
  - So the candidate next rung represents the spread: a latent variable, or a mixture. P81's mixture (24 November) ran
    while the counterfactual term was mostly off (the bug found after P82). Its blend of modes was trained only by
    that term, so its failure is confounded.
- **The rollout's form is the limit** if not. Then a first-principles and literature step on how object world models
  learn a threshold-like interaction over several steps, written up with a proposed rung for your approval.
- **Either way the size is reported.** A size at step 8 more than twice the truth's is read as responding everywhere,
  as P69 did.

**Length:** about 25 minutes on the GPU and a few minutes of CPU, with the GPU otherwise free. The GPU-against-CPU check
of the squared term runs on the exact branch cache first (`KIND=squared p90_device_check.py`).

### P94. The response to the robot predicted at each horizon from the whole plan, not stepped forward (approved 25 November, about 20:00)

**Capability tested:** obstacles' responses to the planner's nearby candidates that hold over the planner's horizon
(the fine contrasts at step 8).

**Why** (docs/REVIEW_2026-11-25.md; STATUS, "The fine contrasts' decay taken apart"):
- Teacher forced, the world model's fine-contrast aim holds to step 8 (P93b +0.51, P90a +0.44).
- Rolled out, it falls to +0.19, through the obstacles' rolled-out positions.
- The rollout feeds back a blend of an obstacle's possible outcomes, so later reactions are decided on positions that
  never occur. With exact physics, that alone takes the kind-blind aim at step 8 from +0.67 to +0.41.
- The expected outcome at each horizon, given the plan, is the end-averaged forecast. That is the kind-blind ceiling,
  and the planning test's fair ceiling. A point loss on a response predicted directly at each horizon learns exactly
  that, with no blend fed back.

**The one change from P90a** (`horizon_response`, with `interaction`, `action_blind` and `relative`):
- **The rollout:** the robot's slot keeps P79's head, and the obstacles roll out under the action-blind predictor
  alone, with no response fed back.
- **The response at horizon k:** each obstacle's displacement D_k, added to its rolled-out position and not fed back.
  - D_k = sum over j ≤ k of y_j(plan) − y_j(no robot). y is a small gated recurrence over the horizon's steps, so D_k
    reads only plan steps 1..k.
  - Each step j's input is the obstacle's position before step j relative to the robot's after it (the toy's order:
    the robot moves, then the obstacles react), its distance, the robot's action and the obstacle's own rolled-out
    step.
  - Steps beyond 24 px read as "no robot" (zero relative position, distance 24, no action). So a plan that never
    comes within 24 px gives exactly 0, P71's guarantee against false responses, and any correction that does not
    depend on the robot cancels.
  - The last layer starts at zero, so the model starts as P90a's without the obstacles' response.
- **One-step predictions** (the `pred` term) carry no obstacle response. The response is trained by the rollout term
  and the counterfactual term on paired tapes, which both run through the rollout.
- Everything else is P90a's: the slots, the 8-tape branches, `branch_self=false`, the L1 term and 8,000 steps. No
  labels.

**Before the run:**
- **Unit tests:** D is exactly 0 for a plan beyond 24 px and at the start; D_k does not change when plan steps after k
  do; the robot's slot is untouched; no flagged robot gives no response; the one-step prediction carries no obstacle
  response; gradients reach the recurrence; the planner's ablations (`--no-obstacle-response`, the mean) apply to D.
- **GPU against CPU** on the branch term (`p90_device_check.py`) and on a planner-sized rollout.

**P94a bars** (8,000 steps, against P90a, on the slots):
- **The capability:** each step's aim on the fine contrasts at step 8, on the slots' held-out planner tapes against
  the simulator (`p90_contrast_truth.py`), at least +0.26. P90a and P83b both read +0.16.
- **The guards:**
  - P67 at 8 steps explained at least +0.18 (P83a);
  - the branch tapes explained at 8 steps at least +0.64 (P90a's guard);
  - the obstacles' open loop at 8 steps no worse than 1.31 px (median);
  - false responses at 8 steps no more than P83b's 0.19 px RMS (`false_response.py`).
- **Diagnosis only:** the same aim on exact positions (P93's cache), against P90a's +0.18.
- **If it passes:** P94b at 30,000 steps against P83b, then M3b's planning test paired against P83b. The bar there:
  faster, with the interval below 0.
- **If it fails:** by the iterate rule the recommended fix runs next. Three failures in a row bring a step back.

**Length:** about 25 minutes on the GPU (one rollout a step, as P90a), the R9700 otherwise free, then about
10 minutes of scoring.

**As built (20:05):**
- **The robot-dependent inputs fade** linearly from full weight at 16 px to none at 24 px, rather than switching off at
  24, so D is continuous and still exactly 0 beyond 24 px.
- **The recurrence** is written out in Linear layers (no fused RNN kernel), with a hidden width of 96.
- **Unit tests:** `tests/unit/test_slot_world_horizon.py`, 8 tests. The full suite passes: 437 passed, 5 skipped.
- **GPU against CPU** (`diagnosis/p94_device_check.py`): with the response outside the fed-back rollout, the
  predictor's gradient from the branch term is a difference of two nearly equal rollouts. P90's relative check then
  reads about 0.5 on every device, from float32 cancellation.
  - So each device's float32 gradient was compared with a float64 CPU reference.
  - The GPU is closer to it than the CPU's float32 is (worst 0.43 against 0.96), and no tensor fails the rule (within
    10 times the CPU's error, plus 1e-3 of the norm).
  - The new head's gradients match to 2e-5.
  - A planner-sized rollout (4,096 rows, 12 steps) matches to 1.5e-5 px, peak 4.5 GiB.

### P94c. After P94a: the one-step term trains the response's first step (25 November, 20:37; the iterate rule)

**Why** (STATUS, P94a): P94a failed its bar (+0.19 at step 8 against +0.26) and three guards.
- Its aim no longer decays over the rollout, as intended, but it starts much lower: +0.19 at step 1 against P90a's
  +0.30.
- In P94a the one-step predictions carry no obstacle response. So the one-step term, which in P90a trained the head at
  all 12 frames of every window, no longer trains the response at all. Only the rollout and the counterfactual terms
  do.
- This is the first failure on this path, so by the iterate rule the recommended fix runs without waiting.

**The one change from P94a:** in the one-step term only, each obstacle's prediction also gets the recurrence's first
step (`horizon_first`).
- Its inputs are exactly the rollout's first step at that frame: the obstacle against the robot's predicted next
  position, the action, and the obstacle's own predicted step.
- So the one-step term trains the first step at every frame. Nothing is fed back into any rollout.
- **Unit test:** the one-step prediction with `horizon_first` equals the one-step rollout exactly. The robot's slot is
  unchanged. Without the switch there is no obstacle response.
- **GPU against CPU** (`p94_device_check.py`, now with the main world losses): the main losses' gradients match the
  float64 reference to 3.4e-6 on the GPU (2.9e-6 for the CPU's float32). The branch-term readings are as P94a's.

**Bars:** P94a's, unchanged.
- The capability: the fine aim at step 8 on the slots' held-out planner tapes, at least +0.26.
- The guards: P67 at 8 steps at least +0.18; the branch tapes at least +0.64; the open loop no worse than 1.31 px;
  false responses no more than 0.19 px RMS at 8 steps.
- Also read: the aim at step 1, which should return to P90a's (+0.28 on the slots' held-out tapes).

**Length:** about 25 minutes on the GPU, then about 5 minutes of scoring.

### P94d. After P94c: the per-horizon head reads the obstacle's recent history (25 November, launched 21:14; your choice at the reassessment)

**Why** (STATUS, P94c): P94a and P94c removed the decay, with the aim flat from step 2 to step 8. But it sits at about
+0.2, below P90a's step-1 +0.28.
- The one-step term's signal was ruled out by P94c.
- **What P90a's head read and P94's does not:** the obstacle's last two observed steps, and its step relative to the
  robot's. They carry what it did recently near the robot: fled, stopped or carried on, a clue to its hidden kind. The
  per-horizon head reads only the predictor's forecast of the next step.

**The one change from P94c** (`horizon_history`): at every horizon step the recurrence also reads two things.
- **The obstacle's last two observed steps at the moment** (4 values, the same at every horizon). Robot-independent,
  so they are the same in the no-robot copy and cancel there.
- **Its last observed step relative to the robot's** (2 values). Robot-dependent, so it fades with the same 16-to-24 px
  weight and is 0 in the no-robot copy. A plan beyond 24 px still gives exactly 0.
- In the one-step term the same features come from each frame's own last two steps, so the one-step prediction still
  equals the rollout's first step.

**Before the run:**
- **Unit tests:** a far plan gives exactly 0; the one-step prediction equals the rollout's first step, with the new
  inputs; the history changes the response.
- **GPU against the float64 reference** (`p94_device_check.py` with the new setting).

**Bars:** P94a's, unchanged. The capability: the fine aim at step 8 at least +0.26. The guards: P67 at 8 steps at
least +0.18; the branch tapes at least +0.64; the open loop no worse than 1.31 px; false responses no more than
0.19 px. Also read: the aim at step 1 against P90a's +0.28.

**If it fails:** it is the third failure on this path, so a step back, by the rule. The candidates then are route
(B), held modes, or parking the fine contrasts.

**Length:** about 25 minutes on the GPU, then about 5 minutes of scoring.

### P95. P83b's response head trained alone at ten times the counterfactual term's budget (25 November, about 22:40; your choice after the step back)

**Capability tested:** obstacles' responses to the planner's nearby candidates, through the response head alone.

**Why** (STATUS, "The step back after P94d"): fitted directly, the heads reach +0.44 to +0.58 step-1 aim on the fine
contrasts, against P83b's +0.36 inside the world model.
- At the counterfactual term's own budget (16 moments and one pair of tapes a step), P79's form gives +0.37, which is
  P83b's level.
- More moments a step add the most; all 8 tapes a little more.
- So P83b's response head is data-starved. P83b is the best model, so the test starts from it and changes only the
  head and its training budget.

**The change:** P83b's weights, with only the response head (`response.*`) training, for 3,500 steps.
- **The counterfactual term over all 8 tapes of each moment** (`branch_tapes=all`): each tape's rollout minus the
  tapes' mean, against the observed outcome minus its mean, as the offline fits were trained.
- **64 moments a step** (`branch_batch=64`), against 16. With 8 tapes in place of 2, that is about 16 times the
  counterfactual samples a step, and about 7 times over the run.
- **The main losses stay on**, so the head keeps the absolute response the data show (a contrast alone cannot see a
  response common to every tape).
- **Learning rate:** 1e-3 with 200 steps of warm-up, as the offline fits (P83b's own was 3e-4).
- **The data:** P90's 8-tape branches (the old tapes and the planner's), so the term sees the fine contrasts. No
  labels.
- **Run labels:** P95a is this run. If it passes, P95b is the planning test.

**Before the run:**
- Unit tests for `branch_losses_all` (`tests/unit/test_branch_losses_all.py`: identical tapes give no loss; the tapes'
  order does not matter; the head gets gradients).
- **GPU against CPU** (`diagnosis/p95_device_check.py`): the head's gradients match the float64 reference to 6e-6 on
  the GPU (the CPU's float32 to 7e-5).
- One step of the term at 64 moments x 8 tapes takes 0.59 s and peaks at 12.6 GiB, so the cap is 0.5.

**P95a bars** (against P83b, its starting point):
- **The capability:** the fine aim at step 8 on the slots' held-out planner tapes (`p90_contrast_truth.py`), at least
  +0.26. P83b reads +0.16.
- **The guards:**
  - P67 explained at 8 steps at least +0.24 (P83b +0.26);
  - the branch tapes explained at 8 steps no more than 0.05 below P83b's (measured at the start of the run, since P83b's
    was not saved);
  - the obstacles' open loop at 8 steps no worse than 0.98 px (P83b 0.93);
  - false responses at 8 steps no more than P83b's 0.19 px RMS.
- **Also read:** the step-1 aim scored on all moments (`head_form_check.py` REFS; P83b +0.36, the offline fits +0.54),
  and the same aims on exact positions.
- **If it passes:** P95b, the M3b planning test paired against P83b (P86's run, about 2.5 hours, justified as before).
  The bar there: faster than P83b, with the interval below 0.

**Length:** about 40 minutes on the GPU (0.7 s a step), then about 10 minutes of scoring.
- **Over the default, noted at 22:58 after launch:** the run's own rate is 0.84 s a step, so 3,500 steps take about
  49 minutes, 4 over the 45-minute default. Left to run: restarting at 3,000 steps would cost more than it saves. The
  next run's length will be sized from this rate.
- P83b's branch tapes, measured at the start: +0.73 explained at 8 steps, so that guard is at least +0.68.
- In the event the run took 38 minutes (22:54–23:32): the rate improved after the first steps.

### P95b. The planning test with P95a (25 November, launched 23:43; your decision after P95a)

**Why:** P95a failed P95's own bar, the fine aim at step 8 (+0.18 against +0.26), so by the plan this test would not
have run. You chose to run it on P67's reading:
- P95a explains +0.33 of the response on P67's tapes at 8 steps, against P83b's +0.26. It is the first model above
  P67's 8-step bar of +0.3.
- P67's tapes are the planner's own candidates on the planning tasks.
- Every guard passed: the forecast, the gross contrasts and the false responses are at P83b's level.
- The deviation from the plan is recorded here.

**The run:** M3b exactly as P86, P89a and P89c. 1,000 all-yielding tasks, 48 steps, kinds hidden, persistence 6,
P49's slots, the planner unchanged. Only the world model changes, P83b to P95a.

**Read:** paired steps to the goal (on the tasks both complete cleanly), clean success and contacts.
- Against P83b (P86's run): **the bar, set before the run, is faster than P83b, with the interval wholly below 0.**
- Against `slots_cv`: for the record against P86's +0.57.

**What it decides:**
- **Faster than P83b:** the larger counterfactual budget improves planning. That is the best planning result, and a
  recipe change (train the head at the larger budget) for the paper and the Go2 line.
- **Level with P83b:** the better P67 response does not show in planning at this size, as P84 found for P83b over
  P79b.
- **Slower:** reported as it stands.

**Length:** about 2.5 hours on the GPU (P86's run), over the 45-minute default. It is the same 1,000-task test as
before, and fewer tasks can't resolve the differences (P84). Unattended; the R9700 otherwise free; cap 0.3 and chunks
of 4,096, as before.

**In the event** (STATUS P95b): −0.31 steps [−0.73, +0.12] against P83b. Level, so the bar is not met.

### P96. P83b with P94's per-horizon head trained alone at P95's budget (26 November, about 02:30; the iterate rule)

**Capability tested:** the obstacles' responses to the planner's nearby candidates at step 8 of the rollout (the fine
contrasts' decay).

**Why** (STATUS P94a–P94d, the step back, P95a and P95b):
- **P94's per-horizon head ended the decay on the fine contrasts.** Its aim there was flat from step 2 to step 8, as the
  mechanism predicted (STATUS, "taken apart"), but it sat at about +0.2 throughout. On P67's tapes its aim still fell
  (P94d 0.35 at step 1 to 0.14 at step 8, against P95a's 0.56 to 0.27).
- **That level is not the head's form.** Fitted directly, P94's form reaches +0.51 at step 1 (one gated layer), and at
  the counterfactual term's budget +0.47, against +0.18 inside the world model. The rest was "something inside the
  world model's training, not measured": the P94 runs trained the head from scratch beside a predictor that was itself
  learning, at 16 moments and one pair of tapes a step.
- **P95's budget lifts the response at every step,** but P83b's stepped head still decays through the blend fed back
  (+0.42 at step 1, +0.18 at step 8), and that did not carry into planning (P95b).
- So the test: P95a's run with the stepped head swapped for the per-horizon one. If the form keeps its aim flat and the
  budget lifts its level, the fine aim at step 8 rises.

**The change, against P95a:** the obstacles' response comes from a new per-horizon head (`horizon_response`, P94c's
form: one gated layer of 96, the one-step term training its first step, no history) instead of P83b's stepped head.
- The rest is P83b's weights, frozen. Its stepped head still gives the robot's own response.
- The new head starts from zero, so the model starts with no response from the obstacles.
- `init_from` (new) loads P83b into the model with the new head. It refuses any other difference in configuration.
  `train_only` now takes a list of modules.
- **As P95a:** only the head trains; the counterfactual term over all 8 tapes of 64 moments a step; the main losses on;
  lr 1e-3, 200 steps of warm-up; P90's 8-tape branches; no labels.
- **Steps: 5,000,** against P95a's 3,500, because this head starts from zero where P95a's started from P83b's trained
  head. It is sizing, not a second change: one step costs half of P95a's (below).
- **Run labels:** P96a is this run; P96b the planning test, if it passes.

**Before the run:**
- Unit tests (`tests/unit/test_world_init_from.py`, 5): the same configuration loads everything; a new horizon head keeps
  its zero start and the rest loads; any other difference is refused; `train_only` with a list; the head alone gets
  gradients from the term. The full suite: 449 passed, 5 skipped.
- **GPU against CPU** (`diagnosis/p96_device_check.py`, the head moved off its zero start so every path is live): the
  head's gradients match the float64 reference to 3e-6 on the GPU, the CPU's float32 alike, for the term and the main
  losses. A planner-sized rollout agrees to 1.2e-3 px.
  - The run's own check, at 02:28, drew another random start for the head (its first layers are not seeded). On the
    term the errors were then up to 7e-4 on the GPU against 3e-4 for the CPU's float32: cancellation in the contrast,
    on both devices, and within the pass rule (10 times the CPU's). The main losses again agreed to 3e-6.
- One step of the term at 64 moments x 8 tapes takes 0.31 s and peaks at 0.68 GiB: the rollout is no longer
  differentiated, only the head. The cap is 0.3.

**P96a bars** (against P83b, the starting point, as P95a; P95a beside):
- **The capability:** the fine aim at step 8 on the slots' held-out planner tapes (`p90_contrast_truth.py`), at least
  +0.26. P83b reads +0.16, P95a +0.18, the P94 runs +0.18 to +0.19.
- **The guards, as P95a's:**
  - P67 explained at 8 steps at least +0.24 (P83b +0.26; P95a +0.33);
  - the branch tapes explained at 8 steps at least +0.68 (P83b +0.73);
  - the obstacles' open loop at 8 steps no worse than 0.98 px (P83b 0.93);
  - false responses at 8 steps no more than 0.19 px RMS.
- **Also read:** each step's fine aim from 1 to 8; the step-1 aim on all held-out moments (P95a +0.44; P94's form
  fitted directly +0.51); the same aims on exact positions.

**What it decides:**
- **Passes:** the per-horizon form holds its response through the rollout once it has the data. Then P96b, M3b's
  planning test paired against P83b and P95a (about 2.5 hours, justified as before). The bar there: faster than P83b,
  with the interval below 0.
- **Fails with the step-1 aim near +0.2,** as the P94 runs: the in-model deficit is not the joint training. It is
  something the per-horizon head meets inside the rollout (its inputs are the predicted states, not the observed).
- **Fails with a high step-1 aim but a low step 8:** the per-horizon form decays once it has the data, and P94's
  flatness came from its low level.
- **Either failure is the third in a row** (P95a, P95b, P96a). By the iterate rule that is a step back from first
  principles and the literature, brought to you.

**Length:** about 30 minutes on the GPU (5,000 steps at about 0.35 s, the main losses included), then about 10 minutes
of scoring. Within the 45-minute default.

**In the event** (STATUS P96a): 02:29–03:00, 0.41 s a step. The fine aim at step 8 was +0.16 and the step-1 aim +0.20,
which is the first failure case above. Three guards failed too. This is the third failure in a row, so it goes to the
step back (STATUS, "The step back after P96a"), for your decision.

### Your decision at the step back after P96a (26 November, about 03:10): park the fine contrasts, go egocentric

- **The top-down toy's recipe is frozen at P83b** (the P83 recipe, 30,000 steps, the response head P79's form).
  - P95a's training of the head alone at the larger budget is recorded as the better response (P67 +0.33 at 8 steps),
    unresolved in planning.
  - P96's `init_from` and `train_only` stay in the trainer for later use.
- **The fine contrasts' limit is a measured result for the paper** (PAPER C3): the rollout steps a blend forward.
  Route (B), self-consistent modes, is the fix not yet tried. It is noted for the Go2 line, where pedestrians' intents
  are the modes.
- **Next: the first-person toy, set out below for your approval.**

### P97. The first-person toy (set out 26 November, about 03:20; for your approval, not built)

**Why:** you asked on 23 November whether the egocentric toy is really egocentric. It is not:
- P43's view is top-down, centred on the robot, and moves only by translation, with no heading, perspective or field
  of view.
- On the Go2 the camera looks forward from the body. Obstacles are seen in perspective, grow as they approach, leave
  the view at its edges, and the whole image turns with the robot.
- The capability the paper needs (objects found from motion, forecast, and responding to the robot) has to survive
  that view.

**The world: P33's hard toy, unchanged in its dynamics.**
- 1–3 identical obstacles (4–5 held out), kinds hidden, the same reactions to the robot's position (REACT 12 px).
- 2 bars, the arena's walls, and labels kept for scoring only.
- Exact counterfactual branches still come from copying the state.

**The robot:**
- It gets a heading.
- An action is a body-frame command, (forward, sideways, turn), as the Go2 takes (vx, vy, yaw rate): speed clipped to
  3 px a step as now, turn to 0.35 rad (20°) a step.
- The policies (interactive, pausing, explore) are adapted. The interactive one turns towards an obstacle and walks
  at it.

**The camera:**
- It sits on the robot, which is never drawn. It is horizontal, at half an obstacle's height, tilted so the horizon is
  near the top third.
- The field of view is 78°, the Go2's front camera as the platform records it (`sim/scene.py`).
- Frames are 64 x 64 RGB, so the slot encoder's input is unchanged.

**What is drawn, by ray casting each column (supersampled for sub-pixel motion):**
- the obstacles as identical upright cylinders (P33's colour);
- the bars as low walls that occlude;
- the arena's walls;
- a speck-textured floor, which carries the ego-motion, as P43's specks did;
- mild shading with distance.

An obstacle's distance is then visible two ways, by its size and by where its base meets the floor, as on a real
camera.

**Labels, for scoring only:**
- each obstacle's place in the image (its centre column, its base row, its width);
- its share visible (in the view and not occluded);
- its bearing and distance from the robot;
- the robot's pose.

**Corpus:** P43's sizes (2,000 training and 200 validation episodes of 100 frames), plus a held-out 4–5-obstacle set
and P90's 8-tape branches. Rendered in batches with torch on the GPU, about minutes.

**Rungs:**
- **P97a, the build (CPU, tests first).**
  - Unit tests:
    - an obstacle at a known bearing and distance lands at the right column, base row and width;
    - nearer objects occlude farther ones;
    - the view's edges clip correctly;
    - the robot is never drawn;
    - a turn in place moves every static thing sideways by the same angle;
    - a branch from a copied state is exact.
  - A short video of a few episodes, sent to you before anything trains.
- **P97b, the measurement:** P38h's still-camera slots and P43e's on the new frames, untrained, on P38's bench in
  image coordinates (found, identity, held 8, the count), as P43a measured the egocentric toy. It sizes the gap.
- **P97c, the open question from P43e's step back:** what makes a slot hold a whole obstacle when the view moves. It
  is set out after P97b reads. The candidates:
  - the background's motion predicted from the robot's own command. The Go2 knows its command, so this is
    proprioception, not a label. It generalises P43e's fitted shift to turns and perspective.
  - VideoSAUR's motion-similarity target;
  - depth from where things meet the floor (SAVi++ found depth the strongest cue under camera motion).
  - Joint training with stop-gradient targets is to be revisited here (your question on 25 November).
- **Then:** P44's world model on first-person slots (the obstacles forecast in the view, and the view's change
  predicted from the command), the response, and planning.

**Bars:** P97a's are its tests and your look at the video. P97b is a measurement, with no bar. P97c's bars are set out
with it, on P38's bench.

**Length:** P97a about two hours of building and testing, rendering in minutes; P97b about 10 minutes.

**Approved 26 November** (your choice: as set out, twice). **As built (P97a)** (`go2nav/sim/first_person.py`,
`go2nav/data/first_person.py`, `tests/unit/test_first_person.py`, 15 tests):
- **The policy.** At first the robot turned towards each of P33's world-frame steps, which kept the world trajectories
  identical to `reactive_balls_hard`. But that policy redraws its direction every 1–5 steps, so the camera swung by
  15.7° a step on average (two thirds of steps at the 20° limit), about 11 px of image motion. Smoothing the heading
  still left 9°.
  - So the interactive policy is written in the body frame, as the plan allowed ("adapted"):
    - **chase:** turn by half the target's bearing and walk at it;
    - **wander:** forward, sideways and turn held for 1–5 steps.
  - The episodes are therefore not the top-down corpus's twins.
- **Walls.** While wandering, the robot turns towards the arena's middle when a wall is within 12 px straight ahead,
  and stops 6 px short. Without this, 16% of frames faced a wall within 6 px, and 23% had the robot pinned at the
  arena's limit.
- **The motion,** on the first validation chunk:
  - the turn a step: mean 7.5°, median 5.5° (about 3.8 px of image shift at the centre); 16% at the limit, mostly
    turning towards a new target;
  - the step: median 1.5 px, 77% of it forward;
  - 58% of frames show an obstacle more than half visible.
- **Rendering:** 0.44 ms a frame on the R9700. The GPU matches the CPU to one grey level (a unit test).
- **Branches:** P33's 4 world-frame tapes from each moment, with the commands and headings of a robot turning towards
  each step. Their frames, and P90's planner tapes, are left for the world-model rung.
- **P97b's actions:** the top-down Carry takes 2-D actions, so the still-camera models get zero actions
  (`slot_bench --zero-actions`), recorded in the bench's output. P43's egocentric actions were the robot's world step,
  which has no meaning in a first-person image.
- **The bench's 1 px ruler** was set for discs of one size. A first-person obstacle's width runs from about 6 to over
  30 px, so P97b also reads found at 2 and 3 px and at a tenth of the width, by distance (`diagnosis/p97_rulers.py`),
  for diagnosis.

### P97c. P38h's slot recipe from scratch on first-person frames, the camera still (26 November, about 10:30; your choice after P97b)

**Capability tested:** obstacles found from motion in a first-person view (capability C1 in the Go2's view): upright
objects in perspective, whose image size changes about tenfold with distance, among a floor and walls.

**Why** (STATUS P97b): untrained, P38h's and P43e's slots find 3–6% of first-person obstacles, and only 5–10% with the
camera still. So the first-person look defeats them before the camera's motion does.
- The slots' spread can grow to 32 px, but they have only been trained on discs of one size.
- With the camera still, the background is copyable, so P38h's moving-layers rebuild applies as it stands.
- Only the view changes: perspective, sizes, the floor and walls.
- The camera's motion is the next rung.

**The change:** P38h's recipe and configuration, unchanged (MESH, moving layers, scale locality, both ways, batch 16,
lr 4e-4, warm-up 1,000), from scratch on `reactive_balls_fp`'s still-camera training split (2,000 episodes; policy
`still`).
- Zero actions (`zero_actions`): every command is zero here, and the Carry takes 2-D actions.
- No labels.
- **4,000 steps,** not P38h's 10,000, to keep within the 45-minute default (0.64 s a step measured).
- Checkpoints every 500 steps are kept, so a longer run can resume if it is still learning.

**Before the run** (`diagnosis/p97c_device_check.py`): GPU against CPU on 4 first-person still windows. The devices
are given the same initial slots, so neither draws its own.
- The loss is identical on both.
- Against float64, the gradients are 6.4e-4 worst on the GPU and 7.2e-4 for the CPU's float32; GPU against CPU 1.6e-4.
- One step takes 0.64 s at batch 16 and peaks at 5.3 GiB; the cap is 0.3.

**The bench's first-person ruler** (`slot_bench.first_person_ruler`): an obstacle is found when a slot in use is within
a sixth of its width in the image, at least 1 px. That is the share 1 px is of the top-down disc (6 px). The 1 px
readings are reported beside it.

**P97c bars**, on the still-camera validation set (200 episodes), slots carried through whole episodes, at the
first-person ruler:
- **found at least 70%,** P43a's line on the egocentric toy (P38h on the top-down toy: 86.6%);
- **held 8 at least 65%** (P43a 64%; P38h 82%).

**Also read:** identity, the obstacle count, fresh windows, and the 1 px readings; found by distance (near, middle,
far); where the in-use slots sit (on an obstacle, the floor, the walls); and the moving-camera validation set, for
reference with no bar.

**What it decides:**
- **Passes:** the slot recipe learns first-person objects once its background can be copied. Next, P97d gives the
  rebuild's background the camera's motion.
- **Fails, with slots on the obstacles but small:** the moving layers cannot follow objects that change size. Each
  layer moves its part of frame s and does not scale it. Then the layers need a scale.
- **Fails, with slots off the obstacles:** reported, with where they sit.

**Length:** about 43 minutes of training, then about 5 of scoring.

**In the event** (STATUS P97c): found 3.4% and held 2.2%, so it fails. In the masks, near obstacles get rings round
their edges and far ones get points. The next rung is P97d below, and the moving camera becomes P97e.

### P97d. P97c with striped obstacles (26 November, about 11:15; your choice after P97c)

**Capability tested:** as P97c's, obstacles found from motion in the first-person view.

**Why** (STATUS P97c): a near obstacle is a large, nearly uniform area. When it moves a pixel only its edges change,
so the moving layers' rebuild has nothing to explain inside it, and the slots took its edges as rings (the aperture
problem). Real obstacles carry texture, and pedestrians on the Go2 do too.

**The change, a change to the toy (approved):** every obstacle carries the same 8 vertical stripes round its
circumference (`render(..., stripes=8)`), fixed to its surface.
- The light stripes are as before; the dark ones are at 0.6.
- The obstacles stay identical to one another, and nothing else is drawn differently.
- The corpus is `outputs/data/reactive_balls_fp_striped`: the same episodes and seeds as `reactive_balls_fp`, still
  and moving, training and validation. Its labels are the same.
- The run is P97c's unchanged otherwise: P38h's recipe from scratch, still-camera training split, zero actions, 4,000
  steps.

**The bench, beside the 14 px ruler:** "in use by ownership", where a slot counts when its mask holds some pixel at 0.5
or more (`slot_bench`, `OWNED`). P97c's masks showed the 14 px ruler misreading both ways: faint, wide idle blobs pass
it, and compact dots on far obstacles fail it. The bars stay on the 14 px ruler, as P97c's, so the two runs compare.

**Before the run:**
- A unit test for the stripes: they alternate across the silhouette, and with none the image is unchanged.
- The first-person tests pass (16, the GPU's included).
- GPU against CPU on the striped frames (`p97c_device_check.py` with `DATA`), in the run's script, which stops if it
  fails.

**P97d bars,** as P97c's: on the still-camera validation set, slots carried through whole episodes, at the
first-person ruler, found at least 70% and held 8 at least 65%.

**Also read:** the ownership readings, by distance, where the slots sit, the masks' picture
(`runs/p97/p97d_masks.png`), and the moving validation set for reference.

**What it decides:**
- **Passes:** P97e gives the rebuild's background the camera's motion.
- **Near obstacles are now held whole but the bars fail:** the next limit is read from the masks. Scale in the layers
  is the candidate for approaching obstacles.
- **Nothing changes:** the stripes are not the limit, and the masks are read again for what is.

**Length:** about 43 minutes of training, then about 6 of scoring.

**In the event** (STATUS P97d): found 26.6% and held 23.0%, so it fails, but it is eight times P97c's. Near obstacles
split into about four slots, and 70% of far ones have none. The next rung is P97e below, and the moving camera becomes
P97f.

### P97e. P97d with AdaSlot's keep-or-drop gate (26 November, about 12:50; your choice after P97d)

**Capability tested:** as P97c's and P97d's, with one slot to one first-person obstacle.

**Why** (STATUS P97d): each slot holds a patch of about one size. A near obstacle is split among about four slots,
and 4–5 idle slots a frame own pixels on static texture. A rigid object moved as four patches is rebuilt as well as
moved as one, so nothing asks for one slot per object.
- One mechanism is MESH's plan. Each slot gets a capacity, a share of the pixels, from a small network on its vector,
  and the plan must fill it. Slots with similar vectors get similar-sized shares, and an idle slot must take pixels
  somewhere.

**The change** (`keep_gate`, `keep_weight`): AdaSlot's gate (Fan et al., CVPR 2024).
- At every frame, each slot is kept or dropped by a hard sample of a learned probability from its starting vector.
  The gradient passes straight through, and the noise is a Gumbel sample's.
- A dropped slot's capacity in MESH's plan goes to the other columns, so the kept slots can take its pixels.
- Its share of the masks returns by renormalising (`gate_masks`).
- The gate starts by keeping (probability 0.88).
- Each slot kept costs `keep_weight` a frame, reached over the first 1,000 steps (the warm-up).
- No fixed number of slots, and no labels. The rest is P97d's: striped obstacles, still camera, from scratch, 4,000
  steps.

**The cost, set from marginal values, not totals (P38j's lesson)** (`diagnosis/p97e_marginal.py`; P97d's slots, 256
still training windows): the rebuild's rise when each slot is dropped.

| Slot sits on | Median rise | 90% |
|---|---|---|
| A near obstacle | 2.2e-4 | 2.7e-3 |
| A middle one | 3.3e-5 | 5.1e-4 |
| A far one | 7.6e-6 | 1.1e-4 |
| Nothing (idle) | about 1e-11 | 2e-6 |

- **`keep_weight` = 3e-6:** above 90% of idle slots' worth, and below the median far-obstacle slot's.
- So an idle slot pays more than it earns, and a slot on any obstacle mostly earns more.
- The merging of patches is meant to come through the capacities: a dropped slot's share of the plan goes to the
  kept ones.
- A dropped slot keeps its attention, so its gate can return when it is useful again. That is the trap P38j's cost on
  continuous masses fell into, and this avoids it.

**Before the run:**
- Unit tests (`tests/unit/test_slot_keep_gate.py`, 5):
  - `gate_masks` renormalises;
  - every slot kept is exactly the model without a gate;
  - every slot dropped leaves only the nothing, in the plan as well;
  - the cost reaches the gate;
  - the gate samples while training and is fixed in evaluation.
  - With the 48 existing slot tests: 53 passed.
- GPU against CPU with the gate (`p97c_device_check.py`, `EXTRA` and `KEEP`), the gate's noise off: the losses are
  identical; against float64, GPU 6.9e-4 and the CPU's float32 6.1e-4; 87 tensors, the gate's included. 0.64 s a step.

**P97e bars,** as P97d's: on the still-camera validation set, slots carried, at the first-person ruler, found at
least 70% and held 8 at least 65%.

**Also read:**
- slots on each obstacle by distance (`diagnosis/p97_split.py`; P97d: near 3.9, middle 2.7, far 0.45) and the slots on
  no obstacle (P97d: 5.3 a frame);
- the slots kept a frame, and the obstacle count;
- the masks' picture, and the moving camera for reference.

**What it decides:**
- **Passes:** P97f, the moving camera.
- **Fewer idle slots but the same split:** the capacity does not carry the merge, and a slot holds a patch for
  another reason. That would be the third failure in a row, so a step back.
- **Far obstacles lost:** the cost was too high for them. Read by distance.

**Length:** about 43 minutes of training, then about 7 of scoring.

**The first launch (13:56) had a bug, and was stopped by hand at 14:03.**
- **What was seen:** at step 250 the gradient norm was 1.4e5 (P97d's 0.05), the masks covered 77% of each frame, and
  the rebuild error was 0.14 (P97d's 0.03).
- **The cause:** the gate entered MESH's capacities as log(capacity × keep + 1e-6). For a dropped slot (keep 0) the
  straight-through gradient there is about capacity / 1e-6.
- **Why the check missed it:** every slot started kept, so no drop was tested.
- **The fixes, as built:**
  - the capacity takes the gate held fixed (AdaSlot's gate learns through the masks and its cost);
  - a dropped slot keeps 5% of its capacity in the plan (`DROPPED_CAPACITY`). Near zero, float32's plan drifted 0.3
    from float64's on both devices; with the 5%, 7.8e-5 on the GPU and 6.5e-5 on the CPU. Its mask is zeroed as
    before.
  - A new unit test fails on the old line (a gradient norm of 3.9e7) and passes now: 54 passed.
  - The device check now starts from differing slot vectors with the gate's weights spread, so about one slot in
    eight is kept, and it prints the gradient norm (0.81).
- The broken run is kept as `runs/p97e_broken`. The rerun is P97e as planned.

**In the event** (STATUS P97e): found 2.6%. The per-frame gate dropped every slot after a window's first frame, a
loophole in its placement. That is the third failure in a row, which took it to the step back after P97e (STATUS). The
next rung is P97f below, and the moving camera becomes P97g.

### P97f. P97d with each slot's layer moved and scaled (26 November, about 15:20; your choice at the step back after P97e)

**Capability tested:** as P97c–P97e's, with one slot to one first-person obstacle.

**Why** (STATUS, "The step back after P97e"): the moving layers rebuild frame t by sliding each slot's share of frame
s by one translation.
- A first-person object also grows or shrinks as its depth changes, so one translation cannot rebuild a near one and
  a few patches can.
- P97d's split grows with nearness: 3.9 slots near, 2.7 middle, 0.45 far.
- Layered-motion models use a parametric motion for each layer (Wang and Adelson 1994; Guess What Moves, 2022). This
  is the smallest such motion that covers approach and recession.

**The change** (`layer_scale`), on P97d:
- Each slot's layer is moved and also zoomed about its position: frame t's pixel x takes the layer at
  p_s + (x − p_t) / z. Here z is the slot's spread at t over its spread at s, both from its own mask
  (`layer_spreads`, as slot attention's scales), clamped to 0.5–2.
- The reverse rebuild uses 1/z about p_t.
- The gradient passes through the spreads as through the positions.
- No gate. The rest is P97d's: striped obstacles, still camera, from scratch, 4,000 steps, zero actions, no labels.

**Before the run:**
- Unit tests (`tests/unit/test_slot_layer_scale.py`, 4):
  - a zoom of one is the plain move;
  - a zoom of two quadruples a disc's area about its centre;
  - zooming a growing disc rebuilds it better than moving it;
  - the losses run with finite gradients.
  - With the other slot tests: 58 passed.
- GPU against CPU with `layer_scale`: the losses are identical; against float64, GPU 7.2e-4 and the CPU's float32
  9.4e-4. 0.64 s a step, 5.4 GiB.

**P97f bars,** as P97d's: on the still-camera validation set, slots carried, at the first-person ruler, found at
least 70% and held 8 at least 65%.

**Also read:** slots on each obstacle by distance against P97d's (3.9 / 2.7 / 0.45), slots on no obstacle, the masks'
picture, and the moving camera for reference.

**What it decides:**
- **Passes:** P97g, the moving camera.
- **Near obstacles held by fewer slots, found up from 26.6% but short of the bar:** scale was part of the split. The
  rest is read from the masks (the stripes sliding round the cylinder, or perspective).
- **No change to the split:** one translation was not what split them. Then the remaining routes are feature targets
  and affine layers, and the step back's options go back to you.

**Length:** about 43 minutes of training, then about 7 of scoring.

**In the event** (STATUS P97f): every slot emptied. The zoom opened a leak: shrunken layers let the rebuild copy the
target frame. That made four failures, two rungs without progress, and two loopholes, so a reassessment with you.

**Round 2 (your choice at the reassessment, about 16:10): the leak closed, so the scale idea is tested.**
- **The zoom is held fixed:** computed from the masks without a gradient, so the slots cannot steer it.
- **The target frame fills only what a plain slide would uncover** (`uncovered_fill`): min(1 − W_slide, 1 − W) M_s
  from frame t, the rest of the cover from frame s.
  - A shrunken layer can no longer copy more of the target than a slide could.
  - With no zoom the fill is P38h's exactly.
- **Tests:** two new ones (the fill is P38h's without a zoom and never copies more of the target with one; the zoom
  has no gradient). 60 slot tests pass.
- **GPU against float64:** 8.1e-4 (the CPU's float32 9.9e-4).
- The run is otherwise P97f's, with the same bars, in `runs/p97f2`. The leak's measure is read at the end, against
  P97d's.
- **The stop, set now:** if round 2 fails its bars, the pixel-rebuild route for the first-person view closes, and
  the routes left (feature targets, a scaffold, or rethinking the bridge) come back to you.

### P98. A frozen encoder as the first-person front end (26 November, about 17:30; your choices at the re-evaluation)

**Why** (your re-evaluation, 26 November): finding objects in video is not this project's contribution, and the
literature has it.
- VideoSAUR and DINOSAUR rebuild frozen pretrained features; C-JEPA builds on VideoSAUR's slots.
- P23 here bound 84.9% of walkers in Genesis Go2 frames with VideoSAUR-style slots on frozen DINOv2.
- From-pixel slots on the 64-px toy were forced by the toy's size, and in first person they met the failure modes
  that motivated those methods (P97c–P97f).
- DINOv3 and V-JEPA 2.1 were never tried for objects.
- The contribution is the object-level world model that predicts responses to the plan and plans with them (C3). Its
  object front end can be off the shelf.

**The bench: the first-person toy** (your choice). It keeps exact branches, exact labels and fair ceilings. It is
rendered at each encoder's resolution (`render(..., image, grid)`, byte-identical at 64 px). Genesis stays an outside
check.

**P98a, the probe** (`diagnosis/p98_encoder_probe.py`; diagnosis, labels for scoring only).
- **Encoders:** frozen DINOv2 ViT-S/14 and ViT-L/14 at 224 px (16 x 16 tokens), and V-JEPA 2.1 ViT-L at 384 px
  (24 x 24, single frames), against raw RGB patches. DINOv3 needs your download (gated); it is added when you have it.
- **Frames:** the first-person corpus's moving-camera episodes, plain and striped.
- **Readings:** a linear readout of obstacle patches; k-means grouping of each frame's tokens (the share of obstacles
  more than half visible whose best cluster has IoU 0.5 or more); next-frame correspondence (VideoSAUR's target), by
  distance.
- **The pixel baseline's smoke reading:** the linear readout is trivial on this toy (AUROC 1.000 plain, 0.997
  striped: the obstacles' colour). So the grouping and correspondence readings decide. Pixels group 24% (41% near, 2%
  far) and correspond 80% (chance 21%).
- **The rule, set before the run:** the front end is the encoder with the best grouping share, with correspondence at
  least the pixels'. P98b is VideoSAUR's slots on it (P23's model and trainer), on the first-person toy, scored on P38's
  bench in its first-person form. P98c is P83b's world model on those slots.

**In the event** (STATUS P98a): DINOv2 ViT-S, by the rule.
- It groups 52% of obstacles (78% of near ones) and matches 95% of their patches to the next frame.
- DINOv3 ViT-S is second (39%), but ahead on matching (98%).
- Every encoder leaves far obstacles below the 16 x 16 grid.
- Plain obstacles group better than striped ones (52% against 42%), so P98b returns to plain.

**P98b: VideoSAUR-style slots on frozen DINOv2 ViT-S features of the plain first-person toy (moving camera).**
- **Features** (`data.first_person_features`; `outputs/data/reactive_balls_fp_dinov2s`): 1,000 training and 200
  validation episodes of the plain corpus, rendered again at 224 px and encoded (256 tokens of 384, float16). Each
  validation patch's obstacle cover is kept for scoring. The layout is `data.dino_features`', so P23's trainer runs
  unchanged.
- **Model and training:** P23's `models.slots` with s0's configuration (6 slots, MLP decoder, similarity weight 0.25,
  SIGReg 0.05; P23's better run, 84.9% bound on Go2 frames) and 256 patches. Full precision, batch 32 clips of 4
  frames.
  - **4,400 steps** (0.61 s a step measured), to fit the 45-minute default; P23 ran 60,000. The warm-up is scaled
    to 500.
  - Checkpoints every 1,100 steps. If the bench shows binding still rising, a longer run is justified and set out
    then.
  - No labels.
- **Before the run:**
  - **GPU against CPU** (`diagnosis/p98b_device_check.py`; the initial slots shared; SIGReg off, its projections
    being each device's draw): the losses agree to 1e-6. Against float64 the median gradient error is 1.6e-5 and the
    worst real one 1.3e-4; no tensor fails. The only large relative error is on `attention.norm_slots.bias`, whose
    true gradient is 4e-21 (it cancels in the softmax over slots).
  - 2.3 GiB a step.
- **The bench** (`eval.feature_slot_bench`; labels for scoring only):
  - **Bound:** an obstacle more than half visible is bound when one slot's patches have IoU 0.5 or more with its own
    (P23's binding, in two dimensions).
  - **Held 8, identity:** the same slot bound across frames.
  - **Pure:** a slot on an obstacle holds mostly it.
  - Everything by distance, with slots carried through whole validation episodes. An untrained model is the null
    (21% on the smoke episodes; P23's null 21%).
- **P98b bars,** on near and middle obstacles (far ones are below the grid, P98a): **bound at least 70%** (P23
  84.9%) **and held 8 at least 65%**.
- **What it decides:**
  - **Passes:** P98c, P83b's world model on these slots.
  - **Short, but rising through the checkpoints:** a longer run, set out with the reading.
  - **Short and flat:** DINOv3 ViT-S as the features (P98a's second), or VideoSAUR's own settings (P23 s1).

**In the event** (STATUS P98b): bound 25.6% (null 18.5%), but held 95% of those bound.
- The 6 slots carve floor, walls and sky, and most obstacles share a background slot.
- k-means on the same features groups 78% of near obstacles, against the slots' 39%. So under-training is the likelier
  cause.
- The checkpoints were not benched, so "rising" could not be read.

**P98b round 2 (your choice after P98b, about 18:45): train longer.**
- P98b's run for **20,000 steps from scratch** on P23's own schedule (warm-up 2,000).
  - P98b's schedule had already decayed to zero at 4,400.
  - Length is the one change.
- **Over the 45-minute default:** about 2.6 hours at 0.47 s a step. The justification is P23's 60,000 steps;
  VideoSAUR's runs are longer still.
- **The bench** on the CPU beside the training, on snapshots of the checkpoint at 5,000, 10,000 and 15,000 steps, and
  on the final model. About 1.5 minutes each, so the rise is read.
- **The bars** as P98b's: bound at least 70% and held 8 at least 65%, near and middle.
- **What it decides:**
  - **Passes:** P98c.
  - **Rises but short:** more slots (11) next, then longer again.
  - **Flat from 5,000:** training is not the limit, and more slots or DINOv3 come back to you.

**In the event** (STATUS P98b round 2): **passes.** Bound 74.7%, held 8 94%.
- Near obstacles are bound 93%. Middle ones are bound 40%, still rising slowly. Far ones are below the grid (8%).
- The rise flattened after 10,000 steps (70.8%, 73.1%, 74.7%).
- By the rule: P98c.

### P98c. P83b's world model on P98b round 2's slots, first person (set out 26 November 22:00, under P98's rule)

**Why:** C3 is an object-level world model that predicts the obstacles' responses to the plan. On the first-person
toy its slots now come from the frozen encoder (P98b round 2). The world model is P83b's, unchanged where it can be.
Two things are new in first person:
- There is no robot slot: the robot is the camera.
- The action moves every slot in view (turning and walking shift the view), so the action's first effect is the
  view's shift. P83b's action reaches the obstacles only through its response head and the robot's slot (`action_blind`,
  `self_flag`), which do not exist here.

**One rung at a time.** P98c1 is the forecast with the action through the predictor (P42's path). The response to the
plan (paired branches, P67's measure) is P98c2, set out after P98c1's reading. The branches need each tape re-rendered
and re-encoded.

**P98c1: the forecast in view.**
- **Cache** (`training.world_cached cache_features`): P98b round 2's slot model, slots carried through the 1,000
  training and 200 validation feature episodes as the bench carries them (chunks of 10). Saved per frame and slot:
  - the vector (128);
  - the position, the decoder mask's centroid in 64-px view units;
  - the mass, the mask's sum in 64-px pixels (16 a patch);
  - each patch's slot, for scoring;
  - the episodes' 3-D body-frame commands (forward, sideways, turn).
- **World model:** `models.slot_world` with P83b's settings that need no robot slot: slot identity, raw slots, L1,
  relative steps, position Fourier, step scale, history 12. The action dimension is 3. No `self_flag`, `interaction` or
  `action_blind`: the action conditions the predictor (AdaLN), so it can move every slot.
- **Training:** `training.world_cached train` on the cache, P42's schedule, no branches. **30,000 steps,** P83b's
  length: a step takes 0.05 s here (no branches, 6 slots), so it is about 25 minutes, within the default.
- **Before the run** (`diagnosis/p98c_device_check.py`, on the validation cache, a fresh model with every weight
  perturbed, since its zero-initialised outputs pass no gradient back at birth): the loss agrees to 1e-6; against
  float64 the median gradient error is 8.7e-7 on the GPU, the worst 1.3e-6, the same as the CPU's float32; no tensor
  fails. 0.63 GiB a step.
- **The cache checked** (validation): the masses sum to the frame (4,096 px); bound near and middle obstacles 74.3% on
  every fifth frame (the bench 74.7%).
- **The bench** (`eval.first_person_forecast`; labels for scoring only):
  - At moments through the validation episodes, each obstacle bound at the last history frame (the bench's rule:
    one slot's patches IoU 0.5 or more with its own).
  - Its slot's forecast at 1, 4 and 8 steps against the obstacle's visible centroid (`obstacle`), where it is still
    more than half visible.
  - **The error read is the motion:** the forecast's move from the moment against the obstacle's. A bound slot's
    position sits a median 2.5 px from the obstacle's visible centroid (it spills onto neighbouring patches; the
    patches it should hold give 0.07 px). The offset is the same for every forecast, and the move removes it. The
    position error (P83b's reading) is reported beside.
  - In 64-px view units, by near and middle, and split into windows with turning and without.
  - Compared with **holding still** (the slot's last position), **constant velocity** (its last step), and the same
    model with the **actions zeroed**. A reference beside them: constant velocity on the labels themselves.
  - **The smoke** (300 steps on the validation cache, to test the bench only): holding still errs 3.0 / 8.0 / 10.4 px at
    1 / 4 / 8 steps. Constant velocity is far worse at 4 and 8 steps (12.8 / 25.9), on the labels too (11.8 / 25.1):
    the robot's turn changes from step to step, and 86% of windows turn. So holding still is the baseline that
    counts.
- **P98c1 bars,** on near and middle obstacles, the motion error:
  - At 4 and 8 steps, at least 10% below holding still's and constant velocity's.
  - With the actions zeroed, at least 10% above the true actions' at 4 steps (the view's shift is learned from the
    action).
- **What it decides:**
  - **Passes:** P98c2, the response to the plan (paired first-person branches, P67's measure), set out with the
    reading.
  - **Beats the baselines without using the action:** the action's path is the limit; first the action given to every
    token's relative steps (P59's `ego_steps` in its first-person form).
  - **Does not beat constant velocity:** the slot positions' noise (the mask centroids on a 16 x 16 grid) is read
    first, against the labels' own constant velocity.

**In the event** (STATUS P98c1): **passes** every bar. Motion error at 4 / 8 steps 6.52 / 8.19 px against holding
still's 8.01 / 10.37 (19% and 21% below); with the commands zeroed 7.69 at 4 (18% worse).
- **The headroom is large.** The slot floor is 0.76 / 1.31 / 1.60 px. A direct fit on the world model's own inputs
  forecasts step 1 at 1.63 px against P98c1's 2.64 (holding still 3.00).
- Training was flat from about 2,500 steps. Obstacle slots carry 16% of the mass-weighted loss.
- By the rule, P98c2 is next. Given the headroom, the order came to you; **your choice (22:33): P98c1b first.**

**P98c1b (your choice, 22:33): every slot weighted alike.**
- P98c1 with one change: each slot's error counts equally in the world loss (`world_cached train --set
  equal_slots=true`: the mass weight replaced by 1 for every slot), not by its mass.
- **Why:** 84% of the loss weight is on the floor, wall and sky slots, whose soft-mask centroids carry little.
  P83b's slots held only objects: its moving layers left the background out of the masses.
- **Bar,** on near and middle obstacles, the motion error: at 1 step, at most 2.2 px (half of the gap from P98c1's
  2.64 to the direct fit's 1.63), and at 4 steps at least 10% below P98c1's 6.52. P98c1's bars hold too.
- About 25 minutes. GPU against float64 with the equal weights: median 9.3e-7, no tensor fails. Nearly every slot is
  in use (under 1 px of mass in 0.02% of slot-frames), so the weight is 1 almost everywhere.
- **What it decides:**
  - **Passes:** P98c2 on it.
  - **Fails:** the vector part of the loss (128 dimensions of DINOv2-slot content against 2 of position) is the next
    suspect.

**In the event** (STATUS P98c1b): **passes** every bar. Motion error 2.06 / 5.62 / 6.75 px at 1 / 4 / 8 steps (P98c1
2.64 / 6.52 / 8.19); with the commands zeroed 42% worse at 4 steps. By your choice, P98c2 next on this setting.

**P98c2: the response to the plan, first person (set out 26 November 23:10; your choice after P98c1: "then P98c2 on
whichever is better").**
- **Data: the first-person corpus's paired branches** (`training.world_cached feature_branches`), built with it and
  left for this rung. From each moment (3 a training episode, 6 a validation one), the same world is replayed under 4
  tapes of 16 body-frame commands: hold, approach, retreat, random. The obstacles react as the simulator has them.
  - Each tape's frames are rendered at 224 px and encoded by frozen DINOv2 ViT-S. P98b round 2's slots are carried on
    from the moment's state through them, as through the episodes.
  - The 12-frame history comes from the episode's own carry.
  - Validation also gets labels for scoring: each tape's obstacle centroids, and every other tape's obstacles seen
    from that tape's poses.
  - Checked on 4 episodes: the history ends exactly at the episode cache's state. Where two tapes' obstacles take the
    same path, the cross-view labels equal the tape's own. On the tapes the bound slots' motion errs a median 1.42 px
    against the labels, as on the episodes.
- **The tapes' commands are new to the world model.** The episodes' policy never stands still and never sidesteps
  more than 1 px. Tape 0 holds still; tapes 1–2 walk at the 3 px maximum; tapes 1–3 sidestep more than 1 px in
  18–37% of steps; tape 3 turns at the maximum.
- **Training:** P98c1b's setting plus P68's counterfactual term on the training branches (two tapes from one history;
  the rolled-out difference against the observed one), weight 1, every slot alike in it too. 30,000 steps, as
  P98c1b, so the comparison is at the same length.
- **The bench** (`eval.first_person_response`; labels for scoring only). For each obstacle bound at the moment, near
  or middle, each pair of tapes and each step 1, 4 and 8:
  - **The contrast:** the obstacle's centroid on one tape less on the other. It is mostly the view's shift between
    the two plans.
  - **The response:** from the first tape's poses, where the obstacle went on that tape less where it went on the
    other. This is the obstacle's reaction to the plan, with the view's shift taken out.
  - **Response explained** = 1 - Σ|the model's contrast error|² / Σ|response|², over the pairs where the obstacle
    reacts (more than 1 px). Exact geometry with no reaction scores 0; predicting the reaction too scores up to 1. A
    95% interval by resampling episodes.
  - Also the contrast explained over all pairs, and the median contrast error on quiet pairs (under 0.1 px of
    response: the view's shift error alone).
  - References: the slot floor (the bound slot's own observed positions on the tapes) and the view's shift alone.
- **The reference, P98c1b on the validation branches** (read before the run; it is the model without the term):

  | Steps | Pairs (reacting, quiet) | P98c1b response | P98c1b quiet error | Slot floor response |
  |---|---|---|---|---|
  | 1 | 2,140 (572, 1,307) | -3.23 [-4.01, -2.61] | 8.40 px | +0.53 [+0.09, +0.82] |
  | 4 | 515 (268, 152) | -0.34 [-0.79, -0.04] | 5.18 px | +0.73 [+0.45, +0.92] |
  | 8 | 328 (196, 76) | -0.63 [-1.54, -0.08] | 9.62 px | +0.70 [+0.45, +0.89] |

  - The reactions are large: median 3.9 / 6.1 / 7.9 px in view.
  - P98c1b gets the view's shift between two plans wrong by 5–10 px even where nothing reacts: the tapes' commands
    are outside its data.
  - Fewer pairs count at 4 and 8 steps, because the obstacle must stay in view on both tapes.
- **Before the run** (`diagnosis/p98c2_device_check.py`, on the validation branches, a perturbed fresh model):
  - The term's gradients on the GPU against float64: median 3.8e-6, worst 3.3e-4. The CPU's float32 has the same
    worst error (3.1e-4); no tensor fails.
  - 1.7 GiB a step.
  - About 0.16 s a step on the free GPU, so 30,000 steps take about 80 minutes, over the 45-minute default. The
    justification is P83b's: the comparison is with P98c1b at the same length, and P79b and P83b showed that 8,000
    steps under-train the response. Launched 23:24, due about 00:45.
- **P98c2 bars,** on near and middle obstacles:
  - **Response explained above 0 at 4 steps, with the interval wholly above 0.** The model then predicts the reaction
    better than exact geometry that ignores it.
  - The same at 8 steps: reported, not a bar. P83b's 8-step bar was the one the top-down models missed.
  - **Guard:** the forecast bench's motion error at 4 steps no worse than P98c1b's 5.62 px by more than 10% (6.2 px).
- **What it decides:**
  - **Passes:** C3 shown in first person on the toy. The first-person planning test's design comes to you.
  - **The contrast is learned but the response stays at or below 0:** the model gets the view's shift between plans,
    not the reaction. Next: P83b's interaction head in first-person form, its geometry the slot's place and size in
    view.
  - **The contrast is not learned either:** the term does not take. Its weight and its slots are read first.

**In the event** (STATUS P98c2): **fails.** Response explained at 4 steps -0.03 [-0.39, +0.22] (P98c1b -0.34); the
forecast on the episodes improves to 1.93 / 4.80 / 5.79 px. Where nothing reacts, the view's shift between plans still
errs 4.6 px at 4 steps. That is the gap P99 addresses.

### P99. The first-person corpus rebuilt with the Genesis corpus's collection mix (your choice, 27 November 00:00)

**Why** (your point): the first-person corpus reused P33's chase-and-wander policy without the Genesis corpus's
command-coverage gate (P3's L0). Its robot never stands still, never sidesteps more than 1 px, and seldom turns hard
(it turns to face its steps). The planner's tapes do all three. P98c2's reference showed the cost: P98c1b gets the
view's shift between two plans wrong by 5–10 px where nothing reacts. The Genesis corpus was built with a mix of
collectors for exactly this (data-spec section 13: route teacher 30%, frontier 20%, primitive curriculum 20%, OU noise
10%, recovery 10%, loop revisit 10%).

**The policy** (`sim.first_person.Coverage`, `--policy coverage`; P33's world, kinds, bars and branch tapes unchanged).
Each robot switches source every 8–16 steps:

| Source | Share | Commands |
|---|---|---|
| Interactive (the first corpus's chase and wander) | 40% | Realistic approaches |
| OU noise in command space | 20% | Forward, sideways and turn each mean-reverting to 0, across their ranges |
| Primitive curriculum | 20% | Hold still, turn in place, sidestep, reverse, full forward, arc, orbit |
| Planner-like tapes (P33's branch tapes) | 20% | Hold, approach, retreat, random world steps, turned into commands |

- Outside the chase, the forward command is limited near a wall straight ahead, as the wander's rule limits it.
- **A sample of 200 episodes, against the first corpus:** the smallest of 10 bins over each command's range holds
  2.8% / 2.9% / 4.3% of steps (forward / sideways / turn; the first corpus 0% / 0% / 1.2%). Standing still 9.0%
  (0%), sidesteps over 1 px 23.4% (0%), turns at 90% of the maximum or more 21.2% (17.5%). Facing a wall within
  6 px 5.6% (0.7%). Steps cut short at a wall or an obstacle 5.5% (3.1%).
- 6 new tests (ranges, the mix, sources switching within an episode, standing still, sidesteps and reversing reached,
  determinism, the wall guard, `command_towards` as one step of `commands`).

**The corpus:** `outputs/data/reactive_balls_fp/coverage/{train,val}`, the first corpus's sizes (2,000 training and
200 validation episodes; 3 and 6 branch moments), with P33's 4 tapes at each moment.

**The L0 gate, before anything trains on it** (training split):

| Check | Bar |
|---|---|
| Each of 10 bins over forward (-3 to 3 px), sideways (-3 to 3) and turn (±20°) | at least 1% of steps |
| Standing still (every command under 0.05) | at least 5% |
| Sidesteps over 1 px | at least 10% |
| Turns at 90% of the maximum or more | at least 5% |
| Frames with an obstacle more than half visible | at least 0.8 x the first corpus's 59.5% (47.6%) |
| Frames facing a wall within 6 px | at most 10% |

**Then:**
1. Features (DINOv2 ViT-S, 1,000 training and 200 validation episodes), as P98b's.
2. **P98b round 2's slots re-benched** on the new validation split (`eval.feature_slot_bench`). The slots are kept
   if near and middle binding stays within 5 points of 74.7% and above the bar of 70%; otherwise retrained (P98b
   round 2's recipe) on the new features.
3. **P99a:** P98c1b's world model (equal slots, 30,000 steps) on the new corpus. The forecast bench on the new
   validation split, and the response bench on its branches. Bars:
   - forecast: P98c1's three bars on the new split;
   - the view's shift between plans: the median quiet-pair error at 4 steps at most half P98c1b's 5.18 px.
4. **P99b:** P98c2's term on the new corpus's branches, with P98c2's bar (response explained above 0 at 4 steps,
   interval above 0), if P99a passes.

P98c2 runs on to its end meanwhile (your choice). It reads whether the branches alone teach the commands' effect.

**In the event** (`diagnosis/p99_gate.py`):
- **Round 1 (00:11–00:12) fails the gate on one check:** an obstacle more than half visible in 42.5% of frames (bar
  47.3%; the first corpus 59.1%). Every coverage check passes. My mix gave goal-directed driving only 40%, where the
  Genesis mix gives it 60% (route teacher 30%, frontier 20%, loop revisit 10%). The other sources turn away from
  obstacles more.
- **Round 2 (00:13–00:15), the Genesis shares:** interactive 60%, primitive curriculum 20%, OU noise 10%,
  planner-like tapes 10% (in recovery's slot). The gate unchanged. **Passes:**

  | Check | Round 2 | Bar | First corpus |
  |---|---|---|---|
  | Smallest bin: forward / sideways / turn | 1.7% / 2.0% / 3.2% | at least 1% | 0% / 0% / 1.4% |
  | Standing still | 5.9% | at least 5% | 0% |
  | Sidesteps over 1 px | 14.0% | at least 10% | 0% |
  | Turns at 90% of the maximum or more | 19.2% | at least 5% | 17.7% |
  | Obstacle more than half visible | 47.6% | at least 47.3% | 59.1% |
  | Facing a wall within 6 px | 3.7% | at most 10% | 0.6% |

  Standing still and obstacles in view pass narrowly. Round 1's corpus was removed (it fails the gate and its mix is
  gone).
- Features from 00:15 (`outputs/data/reactive_balls_fp_cover_dinov2s`).
- **Step 2, the slots re-benched** (STATUS): 68.1% near and middle on the coverage corpus, short of the 70% rule. Near
  binding is unchanged (93.0%). Most of the drop is the mix of distances (57% of near and middle obstacles are near,
  against 65%; re-weighted, 72.0%). Middle binding is 6 points lower.
- **Your choice (01:10): P99a now on P98b round 2's slots, the slots retrained beside.** P99a's question is the
  commands, not the slots.
  - The slots are retrained on the coverage features with P98b round 2's recipe (20,000 steps, about 2.6 hours,
    benches at 5,000, 10,000 and 15,000; `runs/p99s`). They are used for P99b if they pass P98b's bars (bound at
    least 70%, held 8 at least 65%) and bind more than P98b round 2's slots on this corpus.
  - Both from 01:13, one GPU process each.

**In the event** (STATUS P99a):
- **P99a fails** the view-shift bar. The quiet-pair error at 4 steps is 7.03 px (bar at most 2.59). The forecast bars
  pass narrowly: 6.95 / 9.03 px at 4 / 8 steps, 14% and 11% below holding still; with the commands zeroed, 12% worse at
  4 steps.
- **It ran long.** Training took 2 hours 19 minutes (01:44–04:03) against P98c1b's 24 minutes alone. Sharing the GPU
  with the slots' retraining slowed it about sixfold. My estimate assumed a free GPU; the 45-minute rule was broken
  without a justification in PLAN.
- **The cross-check** (benches only): P99a is worse than P98c1b on both corpora, its own included (6.95 against 5.99
  px at 4 steps on the coverage episodes). The corpus did not teach the commands' effect.
- **The direct fit on the tapes** (`diagnosis/p99a_direct_fit.py`): P98c1's direct fit (a small network fitted on the
  coverage training slots' positions alone) reads the tapes' first step at 3.09 px. P99a reads it at 5.10, P98c1b at
  5.52 and P98c2 at 3.81. On a hard turn with a full step (34% of the tapes' first steps, 1.3% of the training samples),
  the direct fit errs 4.20 px and the world models 6.4–9.0. **The information is in the inputs; the world model's path
  for the command is the limit, not the corpus.**
- **The slots' retraining (`runs/p99s`)** binds 71.1% near and middle at 20,000 steps (near 92.5%, middle 42.4%), held
  8 93.6%. It passes P98b's bars and binds more than P98b round 2's 68.1%, so by the rule above it is the slots for
  P99b.
- **The rules:**
  - The progress ledger: P99a is no progress on the bars' readings (best: P98c2's 4.80 px at 4 steps and 4.63 px
    quiet).
  - The iterate rule: the second failure in a row (P98c2, P99a), so my recommended fix runs (P99c). A third failure
    means the step back.

### P99c. P99a with the command in every slot's token (27 November, launched 04:17; the iterate rule)

**Why:** the direct fit has the command beside each slot's position and reads the tapes' first step at 3.09 px.
The world model gets the command only through AdaLN, a scale and shift shared by every token in a frame, and errs
5.10 px. A slot's shift in view depends on the command and the slot's place in view together:
- a turn moves everything sideways by about the same amount;
- a step moves things outward from the centre, the nearer ones more.

This is the first-person form of P98c1's planned fix for "the action's path is the limit" (P59's `ego_steps` adds
the robot's step to each slot's step; in first person the view's shift is not the robot's step).

**The change** (`models.slot_world`, option `action_per_token`): each token's input to the predictor also carries
its frame's command (forward, sideways, turn: the one leading to the next frame), beside its position and last two
steps. Everything else is P99a's: the corpus, P98b round 2's slots and caches, equal slots, 30,000 steps. AdaLN is
unchanged.

**Before the run:**
- a unit test (the option adds three inputs and starts as P99a's model);
- GPU against float64 on the validation cache, with every weight perturbed;
- about 25 minutes alone on the GPU.

**Bars:**
- **The tapes' first step** (P99a's direct-fit reading, every bound near and middle obstacle under each tape's first
  command): median error at most 3.09 px, the direct fit's. The command's path then reads what the inputs hold.
- P99a's bars, reported again: the forecast bars, and the quiet-pair error at 4 steps at most 2.59 px.

**What it decides:**

| Reading | Next |
|---|---|
| Passes the tapes' bar | P99b on P99c's setting (the paired term on the coverage branches, P98c2's bar), on the p99s slots by P99's rule; the caches rebuilt |
| Better than P99a by 10% or more (4.59 px or less), short of 3.09 | The path helps but is not all of it; this is the third failure in a row, so the step back |
| Within 10% of P99a | The path is not the limit; the suspect becomes the objective (the 128-d vector learned with the position). Third failure: the step back, and two rungs without progress mean the reassessment with you |

**In the event** (STATUS P99c): **fails every bar, worse than P99a.** The tapes' first step is 6.59 px (P99a 5.10); the
forecast is only 8% / 5% below holding still at 4 / 8 steps; with the commands zeroed it is only 5% worse.
- With more ways to read the command, the model uses it less.
- It is the third failure in a row (the step back) and the second rung without progress (the reassessment with you).

### The step back after P99c (27 November, 04:50; for your decision)

**What the diagnosis rules out** (STATUS P99c, all on the CPU with a direct fit on the same data):
- the corpus: the fit reads the tapes' first step at 2.5–2.9 px;
- training on every slot (the background's 96% of the loss): with the slot's vector the fit does better on every slot
  than on obstacles alone;
- weighting by slot size: obstacle slots are the larger ones;
- the inputs' scale;
- the vector target.

**What it finds:**
- The world model's small batch (16 windows a step) costs the fit about 0.6 px overall and 2 px on hard turns.
- About 1.6–1.9 px of P99a's gap remains in what the fit lacks: the transformer over 12 frames, the rollout term, or
  run-to-run spread. Every rung since P98c1 is one run, and the pattern (P99a below P98c1b on its own corpus, P99c below
  P99a with strictly more inputs) fits noisy training as well as real effects.

**The options:**

| Option | What | Why | Cost |
|---|---|---|---|
| **A (recommended): P99d, the batch, two seeds** | P99a with 128 windows a step instead of 16; the steps set so that each run takes 45 minutes or less (measured in the device check); two seeds | The one part of the world model's training measured to cost the fit; the two seeds measure the spread | Two runs, about 45 minutes each |
| B: the spread first | P99a twice more, unchanged, with seeds 1 and 2 | Says whether rung-to-rung differences of 1–1.5 px are real before anything else changes | Two runs, about 25 minutes each |
| C: a per-slot step head | A small network gives each slot's position step from its position, last two steps, vector and the command, added to the predictor's step and trained with it (P71's pattern, first person) | That form reads the tapes at 2.5–2.9 px from the same data | One run, about 25 minutes, plus a build |
| D: the rollout term off | P99a trained teacher-forced only | L1 on an 8-step rollout favours damped forecasts, which use the command less | One run, about 25 minutes |

**Bars for A–D:** the tapes' first step at most 3.09 px (the direct fit's), and P99a's bars reported. For A, both seeds
must pass. For B there is no bar: it is a measurement.

**Your choice (about 09:50): A.**

### P99d. P99a at 128 windows a step, two seeds (27 November, launched 09:52)

- **The change:** `world_cached train --set batch=128`. Everything else is P99a's: the coverage corpus, P98b round 2's
  slots and caches, equal slots, lr 3e-4 with the same warm-up and decay.
- **Length:** 10,000 steps (1.28 million windows, 2.7 times P99a's 480,000). At 0.21 s a step that is about 35
  minutes, plus about 6 minutes of benches, within the 45-minute rule.
- **Seeds 0 and 1,** one after the other, alone on the GPU (`runs/p99d0`, `runs/p99d1`).
- **Before the run** (`diagnosis/p99d_device_check.py`, P98c1's check at the run's batch): GPU against float64 median
  3.6e-7, the worst 9.4e-7; no tensor fails; 4.4 GiB at the peak, under the 0.3 cap.
- **Bars:**
  - the tapes' first step at most 3.09 px **on both seeds**;
  - P99a's bars reported: the forecast bars, and the quiet-pair error at 4 steps at most 2.59 px.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | Both seeds pass | The batch was the limit. P99b on P99d's setting: the paired term on the coverage branches, the p99s slots, P98c2's bar |
  | Both improve on P99a (5.10) by 10% or more, short of 3.09 | The batch is part of it. The rest is in the transformer or the rollout term: C or D, to you |
  | Neither improves | The batch is not the limit. The two seeds' spread says how far single runs can be read; to you |
  | The seeds differ by more than the gain | Single runs are not readable at this size. Seeds become standard for every rung; to you |

**In the event** (STATUS P99d): **fails.** The tapes' first step is 5.59 px on seed 0 and 7.94 on seed 1 (P99a 5.10).
Seed 1 diverged at about 5,000 steps and ends ignoring the commands. The batch is not the limit, and the seeds
differ by more than any gain since P98c1, so single runs at this setting are not readable.

### P99e. P99d with inverse dynamics on the forecast (your choice, 27 November about 10:00; queued after P99d)

**Why** (your point): the LeWM Go2 runs settled on inverse dynamics for this failure (idm100: weight 100 with SIGReg
0.08, `go2_idm100.yaml`; later spans 1 and 8), and the slot route dropped it without saying so. LeWM's term trained the
encoder; here the front end is frozen, so the term moves to the predictor's forecast.

**The change** (`models.slot_world`, `inverse_weight`, 4 new tests): a set head recovers each frame's action from the
slots' positions and their teacher-forced predicted steps. The head is a per-slot MLP averaged over the slots that hold
something, then an MLP. Its error, each action part over its own spread, is added to the world loss, and its gradient
reaches the predictor. Two guards:
- the head reads positions only, so the action cannot hide in the 128-d vector;
- it never reads the action history (phase C's copying).

**Weight 1:** at the start the term is 1.18 against the world loss's 2.65 (teacher-forced 0.80, rollout 1.85).

**The check before the run** (`diagnosis/p99e_ceiling.py`, `p99e_room.py`; CPU, no labels). How much of the action
the slots' steps show (R²; forward / sideways / turn):

| Steps read | Forward | Sideways | Turn |
|---|---|---|---|
| True next steps | 0.11 | 0.07 | 0.43 |
| P99a's predicted steps | 0.37 | 0.25 | 0.81 |

- P99a's forecast already shows the action more than the truth does: a forecast has no noise.
- So over the slots pooled, the term has no room, and **my prediction is no gain**, with a risk of forecasts that
  over-respond to the action.
- The failure is the obstacles' movement under the action, not the action being ignored overall.
- It runs as you chose; the result will say.

**Settings:** P99d's (batch 128, 10,000 steps, seeds 0 and 1, one after the other, alone on the GPU), with GPU against
float64 at that batch as a gate before training (`diagnosis/p99d_device_check.py`). `runs/p99e0`, `runs/p99e1`.

**Bars:**
- the tapes' first step at most 3.09 px on both seeds;
- P99a's bars reported;
- **guard:** the forecast at 1 step no more than 10% worse than P99d's same seed.

**What it decides:** passes → P99b on P99e's setting. Otherwise inverse dynamics on the forecast is not the fix here,
for the reason the check gives.

**Dropped (your choice, about 10:45)** before it started, on the check above. Nothing ran; `runs/p99e*` do not
exist.

### P100. Patches for the scene, slots for the dynamic objects (set out 27 November, 11:10; your direction, for approval)

**Why** (STATUS, the cause after P99d):
- The slot world model learns mostly from region slots: 95% of slot-frames are floor, walls, sky and fragments. Their
  centroids are not positions of anything.
- So it predicts the obstacles' moves at a third of their size: 2.2–3.0 px against 9.3 px on the plans' first step.
- The view's shift is a field over the whole frame. DINOv2's patches carry it: P98a matched 94–98% of patches from
  frame to frame.
- Slots then only have to carry what moves on its own.

**The design** (your direction: slots for dynamic objects, the rest as patches):
- **Scene tokens:** the frozen DINOv2 ViT-S/14 patch grid (16 x 16 x 384) pooled 2 x 2 to 8 x 8, so 64 tokens a frame.
  They cover the whole frame, objects included. Not one pooled token for the remainder: one summary of the background
  barely changes when the view turns, which is P99's failure.
- **Object slots:** a few slots, only for what moves on its own (stage 2: bound to what the scene stream cannot
  predict from the action).
  - **The number is a ceiling, not a count** (your question, 27 November). A slot with nothing to bind stays empty,
    carries no weight in the object loss (as an empty slot does now, under 1 px of mass), and costs one token a frame
    beside the 64 scene tokens.
  - Binding to the residual is what lets slots stay empty. Today's slots rebuild every patch, so they must cover the
    background, which is why 5 of 6 went on it. The residual is about zero where nothing moves on its own, so no
    keep-or-drop gate is needed (P97e's AdaSlot gate failed).
  - The toy's ceiling is 8 (episodes have 1–3 obstacles; a held-out first-person split with 4–5 is to be generated).
    On the Go2 the ceiling only has to cover the things moving on their own at once; everything static stays in the
    scene stream.
- **One predictor over both,** the robot's action by AdaLN as now. The object slots attend to the scene tokens around
  them, so each obstacle takes the view's shift at its own place.
- **Separate loss terms,** each over its own spread: the scene (patch features) and the objects (slot states). 64
  scene tokens must not drown 1–3 obstacles.

**Stages,** one change each, **two seeds every run** (P99d: the seeds differ by more than any gain since P98c1):

| Stage | What trains | Question | Bar |
|---|---|---|---|
| **P100a** | The scene stream alone | Does a world model over patches learn the view's shift? | Below |
| P100b | Slots on the scene stream's residual, **a ceiling of 8 slots, not a count** | Do slots then bind the dynamic obstacles and leave the background to the scene? | P98b's (bound at least 70%, held 8 at least 65%), plus the share of slots on obstacles, set out with P100a's reading; **also on held-out episodes with 4–5 obstacles** (training has 1–3; your rule of 18 November: a ceiling is allowed, a known count is not) |
| P100c | The joint model | Does it predict the obstacles' responses to the plan? | P98c2's (response explained above 0 at 4 steps, interval above 0) |

**The settled Go2 parts, carried or not** (the rule from 27 November):

| Part | Here |
|---|---|
| The coverage mix and its L0 gate | Carried: the same coverage corpus |
| Continuous body-frame commands | Carried |
| Inverse dynamics (idm100) | Held as the planned fix if the scene stream ignores the action. It applies to a whole-view latent, as on the Go2 |
| SIGReg | Not needed: the encoder is frozen, so nothing upstream can collapse |
| Seeds | Two a run, from P99d |

**P100a: the scene stream alone (for approval; not built)**
- **Data:** the coverage corpus's DINOv2 features (1,000 training and 200 validation episodes,
  `outputs/data/reactive_balls_fp_cover_dinov2s`), pooled to 8 x 8. The validation tapes are re-encoded with their
  patch features kept (`feature_branches` keeps only the slots today).
- **Model:** the slot world model's predictor (4 blocks, width 128, AdaLN-zero on the action, residual from the last
  frame), with 64 tokens a frame and an embedding for each grid position. A linear layer in (384 to 128) and out (128
  to 384). History 4 frames (256 tokens a window; 12 would be 768): the action, not the history, sets the view's
  shift.
- **Loss:** L1, teacher-forced and rolled out 8 steps, on the patch features, each over its spread (as the slot
  vectors' part now).
- **Scoring the view's shift** (labels only to pick the obstacles and score them):
  - At each moment, each bound near or middle obstacle is described by its patches' mean feature (the labels' cover).
  - In each tape's predicted patch grid at step k it is found by matching: a soft-argmax over the cosine similarities,
    which gives places finer than a cell.
  - The same matching on the tapes' true features is **the matching floor**: the error of the method itself.
  - Then P99's readings: the tapes' first step, and the quiet-pair error between two plans.
- **Before training:** the matching floor at 1 step at most 1.5 px. If the 8 x 8 grid is too coarse, the measure moves
  to 16 x 16 before anything trains. GPU against float64; the step time sets the length, 45 minutes or less a seed.
- **Bars, both seeds:**
  - the tapes' first step at most 3.09 px (the direct fit's);
  - the quiet-pair error at 4 steps at most 2.59 px (P99a's bar);
  - with the commands zeroed, at least 10% worse at 4 steps.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | Passes | P100b, slots on the residual |
  | Fails, and zeroing the commands changes little | The scene stream ignores the action: inverse dynamics on its predicted grid (the Go2 fix) |
  | Fails, and the commands are used | The patch predictor's form: a step back, to you |

**Your approval (about 11:15). Built and checked before the run** (`models.patch_world`, `training.patch_world`,
`eval.patch_view_shift`; 6 new tests):
- **Caches** (`cache/p100_{train,val}.npz`): 1,000 and 200 episodes, 64 tokens of 384 features, standardised by the
  training split.
- **The matching, changed before anything trained.** The single best-matching token failed the floor: 5.8 px at 1
  frame on training episodes, worse than holding still (the obstacles move 2.9 px).
  - The match lands on the right obstacle (98% one frame on).
  - But a near cylinder covers many tokens, and the best one wanders across it from frame to frame
    (`diagnosis/p100a_matching.py`).
  - The locator is now the obstacle's region: the connected tokens whose similarity with its descriptor is at least
    0.4, chosen on training episodes from 0.2–0.5. Its similarity-weighted centre is the place
    (`diagnosis/p100a_region.py`).
- **The floor, on validation (1,302 obstacles):** 0.96 / 1.27 / 1.49 px at 1 / 4 / 8 frames. **It passes the 1.5 px
  check**, so the grid stays 8 x 8; 16 x 16 would give 0.56 / 0.81 / 0.92 on training. P99's slot floor was 0.76 /
  1.31 / 1.60.
- **GPU against float64** (`diagnosis/p100_device_check.py`): median 1.3e-5, the worst 4.8e-5 against the CPU's
  float32 3.4e-5. No tensor fails.
- **Timing:** 0.118 s a step at batch 16, 2.1 GiB at the peak, plus the 4.9 GB training cache on the GPU.
- **Length: 18,000 steps a seed,** about 35 minutes, plus 1 minute of benches. That's within the 45-minute rule.
  P99a had 30,000 steps at 0.05 s.
- **The smoke** (300 steps on the validation cache) runs the whole bench in 17 s, on P99's samples (1,245 tapes'
  first steps; 1,544 / 403 / 275 pairs).
- **Seeds 0 and 1,** one after the other (`runs/p100a0`, `runs/p100a1`).

**In the event** (STATUS, P100a): it fails two of three bars on both seeds. The tapes' first step is 3.37 / 3.24 px
(bar 3.09) and the quiet-pair error 4.57 / 3.45 (bar 2.59). The commands are used: zeroed, the forecast is holding
still. It is the best reading yet by about a third, and the seeds agree. The table's row is "fails, and the commands
are used": a step back, to you (below).

### The step back after P100a (27 November, 13:10; for your decision)

**What the diagnostics found** (STATUS, P100a; no training):
- The forecast moves obstacles about half as far as they go. Ruled out: the 128-wide output, and depth (pure turns are
  short too). The locator under-reads blended grids a little.
- **The deciding reading:** the one-step error is spread over the whole frame. On the obstacles it is 0.435 a token,
  on the background 0.385 (AUC 0.56).
- On the background P100a removes 25% of the change above DINOv2's jitter. The best shift of each token's content, an
  oracle, also removes 25%. So the scene stream is at the bound of any forecast that moves content. The other three
  quarters is DINOv2 re-describing the view as it moves.
- So stage 2's premise fails as written. "What the scene stream cannot predict" is, in feature space, the whole
  background.
- Motion separates better than feature error: each token's matched motion less the command's gives AUC 0.77 even at a
  crude 8 x 8. And DINOv2 finds an obstacle again across frames to within 0.96 px.

**The options:**

| Option | What | For | Against |
|---|---|---|---|
| **A (recommended): motion, not feature error** | Stage 2 binds slots to each place's matched motion less the motion the scene stream predicts from the action. First a gate with no training: DINOv2's frame-to-frame correspondence at 16 x 16, each match weighted by how peaked it is (plain floor and sky match ambiguously and count little). Bar: obstacles against background, AUC at least 0.85 with the command's motion taken out. If it passes, the scene stream gains a motion head (each token's motion from the action, trained on the matches), and P100b binds slots, a ceiling of 8, to the motion it leaves | What the measurements point to: objects found from motion they make themselves, the paper's C3. The correspondence comes from DINOv2 itself, with no labels | A new signal to build. The toy's plain surfaces may make the gate hard; textured worlds (the Go2's) should match better |
| B: P100b as planned | Slots on the feature residual | Cheapest; already designed | The measured premise says it fails (AUC 0.56) |
| C: a bigger scene stream | DINO-WM's form: all 16 x 16 patches at full width, the action joined to every patch | A known recipe for world models on DINOv2 patches | P100a is already at the bound of moving content. DINO-WM's tasks are seen from fixed cameras, not egocentric |

**Your choice (13:15): A.**

### P101. Objects from their own motion: slots bound to the motion the action does not explain (27 November, 13:20; your choice A)

**Stages,** one change each:

| Stage | What | Bar |
|---|---|---|
| **P101a** | The gate, no training: does matched motion less the command's single out the moving obstacles? | Below |
| P101b | P100a's scene stream gains a motion head: each token's motion from the action, trained on DINOv2's matches (no labels) | Set out with P101a's reading |
| P101c | Slots, a ceiling of 8, bound to the motion the head leaves (P100b with the new signal) | P100b's, held-out 4–5 obstacles included |
| P101d | The joint model | P100c's: the response to the plan explained above 0 at 4 steps |

**P101a: the gate** (CPU or GPU, no training; labels only to score):
- **Features:** the 16 x 16 DINOv2 patches of the coverage corpus, standardised as P100's caches.
- **Matched motion:** for each token at t, the cosine similarity with every token at t+k within a window (radius 4
  tokens at k = 1, 8 at k = 4). A soft arg-max at temperature τ gives where it went. **The match's confidence** is
  1 less the softmax's entropy over the log of the window's size. Plain floor and sky match flatly, so they score
  low.
- **The command's motion:** for each grid position, a linear map from the commands summed over the k steps (and a
  constant). It is fitted on training background tokens, weighted by confidence. It's crude: P101b's head will read
  the features too, and so depth.
- **Each token's score:** its confidence times the size of its matched motion less the command's.
- **Chosen on training episodes,** before validation is read: τ from 0.02, 0.05 and 0.1, and the confidence weight on
  or off, by the AUC at k = 4.
- **The bar** (validation, P99's moments t = 11, 15, …): **AUC at least 0.85 at k = 4**. It compares the tokens
  covered by obstacles moving on their own (cover over 0.5, and world speed over 0.5 px a step over the window; 89%
  of visible obstacle steps) with background tokens (cover under 0.05). k = 1 and all obstacles are also reported.
  P100a's feature error gives 0.56; crude 8 x 8 matching 0.77.
- **What it decides:** passes → P101b. Fails → back to you, with the AUC by distance and by obstacle size.
- **Settled Go2 parts** (the rule from 27 November): none apply to a gate without training. P101b carries P100's list.

**In the event** (STATUS, P101a): it fails, at AUC 0.759 at 4 frames. By distance: under 10, 0.81; beyond 30, 0.49.
The confidence weight hurts, because the plain cylinders match less surely than the background. A label-free
dominant-motion fit makes it worse (0.59): a near cylinder fills enough of the frame that a smooth fit absorbs it.
So part of the near obstacles' signal is parallax. On this toy an obstacle's own motion (1.24 px a step, the robot
1.39) looks in view like a static thing's at another depth. Back to you.

### The reassessment after P101a (27 November, 13:55; for your decision)

**Where things stand:**
- P100a and P101a fail since the step back. The progress ledger and P101a's table both call for a reassessment.
- **Finding the obstacles from motion is weak on this toy, for two physical reasons:**
  - The plain cylinders match only at their edges.
  - Their own motion is about the robot's speed, so in view it looks like a static thing's parallax.
- Feature error is weaker still (P100a).
- **What has worked:**
  - Appearance finds the obstacles: P98b round 2's slots bind 75% of near and middle obstacles, and 93% of near ones.
  - Patches learn the view's shift: P100a is the best reading yet by a third.

**The options:**

| Option | What | For | Against |
|---|---|---|---|
| **A (recommended): appearance finds the objects, and the world model gets the scene** | P98b round 2's slots and P100a's 64 scene tokens in one predictor, with separate losses. The slots attend to the scene tokens, so each obstacle can take the view's shift at its own place, as learned from the whole frame. This is P100c without stage 2's binding. Bars: P99's on the obstacle-bound slots, both seeds (the tapes' first step at most 3.09, quiet pairs at most 2.59, commands zeroed at least 10% worse). Then the response to the plan (P98c2's bar) | It goes straight at C3, the response to the plan, with the two parts that have each passed or gained. It tests P99's cause directly: do the scene tokens stop the region slots teaching small moves? | The slots still carve the background (5 of 6), so it's not yet "slots only for dynamic objects". On this toy, the claim becomes objects found by appearance, with their dynamics from the world model. Discovery from motion would wait for textured worlds (the Go2's) |
| B: a textured toy, then the gate again | Re-render the coverage corpus with textured obstacles and walls, as the Go2's world has. Re-encode, rerun P101a. About half an hour | Tests whether plain surfaces are the limit | The parallax ambiguity stays. P98a found stripes hurt DINOv2's grouping |
| C: P101b anyway | A motion head that reads the features (so depth, from where an obstacle meets the floor and its size), trained on the matches. Then the gate again | It's what a full route from motion would need | A third layer of machinery before any slot trains, on matches that are weak on this toy |

**Your choice (14:00): A.**

### P102. Appearance slots and the scene stream in one world model (27 November, 14:10; your choice A)

**Stages:**

| Stage | What | Bar |
|---|---|---|
| **P102a** | P99a with P100a's 64 scene tokens beside its 6 slots: one change | Below |
| P102b | P102a with P68's paired term on the tapes (P98c2's recipe) | P98c2's: the response to the plan explained above 0 at 4 steps, the interval above 0 |

**P102a:**
- **The model:** P99a's slot world model unchanged, with its slots, settings, equal slot weights and 12-frame
  history. Beside each frame's 6 slot tokens go the 64 scene tokens of P100a's cache (8 x 8 DINOv2 patches,
  standardised).
  - Each scene token has its own linear layer in (384 to 128) and out (128 to 384, zero-initialised, added to its last
    value). One predictor covers both, with a learned embedding for each slot index and grid place, and the action by
    AdaLN as before.
  - So each slot can attend to the scene at its place and read the view's shift there.
- **Loss:** the slots' terms exactly as P99a's. The scene's are P100a's L1, teacher-forced and rolled out 8 steps,
  added at weight 1.
- **The bench:** P99's, unchanged, on the obstacle-bound slots: the forecast, the response and the tapes' first step,
  plus P99's cause measure (how far the obstacles' moves are predicted against their true 9.3 px).
- **Built and checked** (`models.slot_world` `scene_tokens`, `training.world_cached` `scene`, the benches' `--scene`;
  5 new tests, 510 passing in all). GPU against float64: median 1.1e-6, no tensor fails.
- **Length:** a step takes 0.394 s at batch 16 (12 frames of 70 tokens; P99a's 0.05 s), 6.7 GiB at the peak, plus the
  4.9 GB scene cache on the GPU (a cap of 0.5). **6,500 steps a seed,** about 43 minutes, within the 45-minute rule.
  P99a had 30,000 steps. P98c1 was flat from 2,500 and P83a reached most of P79b's level at 8,000.
- **Two seeds** (0 and 1), one after the other (`p102a.sh`, `runs/p102a0`, `runs/p102a1`; launched 14:11). The
  smoke run (60 steps) ran every bench end to end and reads as holding still. P99a's row reproduces its 5.10, so
  the benches are unchanged for slot-only models.
- **Bars, both seeds** (P99's):
  - the tapes' first step at most 3.09 px (P99a 5.10);
  - the quiet-pair error at 4 steps at most 2.59 px (P99a 7.03);
  - commands zeroed at least 10% worse at 4 steps.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | Passes | P102b, the response to the plan |
  | Fails, with the obstacles' predicted first step still under half their true move (P99a: a third) | The scene tokens do not fix P99's cause: a step back, to you |
  | Fails otherwise | The recommended fix (the iterate rule) |
- **Settled Go2 parts:** as P100's table. The coverage corpus and continuous commands are carried. Inverse dynamics is
  held as the fix if the commands are ignored. SIGReg is not needed (the front end is frozen). Two seeds.

**In the event** (STATUS, P102a): it fails every bar on both seeds. The tapes' first step is 8.21 / 8.11 px, and the
obstacles' predicted move is 1.1 px against 9.3. The control, P99a at the same 6,500 steps, reads 6.7–7.0 px with a
predicted move of 2.2–2.7. So the scene tokens make the slots worse at equal length, and both halves fit less well
than in their own models. By the table: a step back, to you.

### The step back after P102a (27 November, 16:00; for your decision)

**Three failures in a row** since the step back after P99c/P99d: P100a, the P101a gate, and P102a. By the iterate
rule: first principles and the literature.

**First principles.** An obstacle's move in view is two parts:
- **the view's shift at its place,** set by the command and the obstacle's depth;
- **its own motion,** its kind and its reaction (about 1.2 px a step in the world).

On the plans' first step the first part is most of the 9.3 px. Every first-person world model has fallen short on it:

| Model (the tapes' first step, P99's obstacles) | Predicted move (truth 9.30) | Error |
|---|---|---|
| The direct fit: an MLP on a bound obstacle slot's position, last two steps and the command, one step, L1 | — | **3.09** |
| P99a, the slot world model, 30,000 steps | about 3.0 | 5.10 |
| The same at 6,500 steps (P102a's control) | 2.2–2.7 | 6.7–7.0 |
| P102a, with the scene tokens | 1.1 | 8.1–8.2 |
| P100a, patches (read by the locator, another instrument) | about 0.5–0.7 of the move | 3.2–3.4 |

- **The information is in the slots' inputs:** the direct fit reads 3.09.
- **And the slot vector tells which slot is which.** Trained on every slot with its vector, the fit does as well on the
  obstacles (P99c's step back). Blind to that, it errs 6.7, as the world models do.
- **So the slot world model misses what a small MLP gets from the same data.** The P99c step back ruled out:
  - the corpus, training on every slot, slot weights, the inputs' scale and the vector target (in the fit);
  - the batch (P99d).
- **Two suspects that separate the fit from the world model were never run:**
  - the 8-step rollout term, two thirds of the world loss (1.27 against 0.69 for the teacher-forced term), where
    compounding uncertainty pays a shrunk step;
  - the transformer's form, the command arriving only by AdaLN, where the fit takes it as a direct input. P99c's
    command in every token did worse.

**The literature:**
- **Fixed cameras.** The object-centric world models that work (SlotFormer, OCVP, SOLD) are all on fixed cameras.
  Their slots are objects, so region slots never arise. DINO-WM's patch world model also has fixed cameras.
- **Moving cameras.** Here the systems give the model geometry or predict whole frames. SAVi++ adds depth to cope with
  camera motion. Motion-based discovery (Guess What Moves) explains optical flow with a model of the camera's motion.
  Navigation World Models predict whole egocentric frames from the relative pose, by diffusion.
- **The gap.** None of these learns each object's ego-induced motion from slots alone. That is the step our
  first-person world models fail.

**The options:**

| Option | What | For | Against |
|---|---|---|---|
| **A (recommended): P99a with the rollout term off** | Teacher-forced one step only, as the direct fit is. Two seeds at P99a's 30,000 steps (about 20 minutes each). Bar: the tapes' first step at most 3.09 on both seeds, with the predicted move reported | The cheapest test of the first untested suspect, one change. If it passes, the rollout's compounding is what shrinks the moves, and the fix is in how the rollout trains (no gradient through the fed-back steps, or each step's error over its own spread). If it fails, B | A diagnosis, not a recipe: the planner needs rollouts |
| B: a per-slot dynamics head | Inside P99a, each slot's step from a small MLP of the direct fit's form (its position, last two steps, vector and the command), the transformer adding the interactions | It builds the fit's form into the world model | Bigger than A, and only needed if A fails |
| C: the ground-frame bridge | Place each obstacle slot on the floor from where it meets it (the Go2's camera height and lens are known). The robot's own motion then becomes a rigid move from its odometry, and the world model learns only the obstacles' own motion and reactions: the top-down toy's setting, where C3 was shown | The literature's way with moving cameras: give the model the geometry | A built geometric step, against your fully-learned rule. Each slot's floor contact has to be found |
| D: re-scope | C3 rests on the top-down toy (P89c). First person shows discovery (P98b) and the scene stream (P100a). The first-person world model moves to the Go2 stage | Protects the paper's time | Leaves C3 unshown in first person |

**Your choice (16:05): A.**

### P103a. P99a with the rollout term off (27 November, 16:10; your choice A at the step back)

- **One change from P99a:** the world loss is the teacher-forced term alone, each history frame's next state. There is
  no 8-step rollout term, the direct fit's setting. Everything else is P99a's: the slots, settings, equal slot
  weights, 12-frame history, batch 16 and 30,000 steps.
- **Built:** `rollout=0` in the trainer (a window of the history plus one frame). Validation still reads an 8-step
  rollout. One new test; GPU against float64 median 3.7e-7, no tensor fails. 0.006 s a step, so about 4 minutes a
  seed, plus snapshots every 2,500 steps.
- **The bench:** P99's, with the rollouts made at test time as always, plus P99's cause measure.
- **Bars, both seeds:** the tapes' first step at most 3.09 px (P99a 5.10). Reported beside it: the predicted move
  (truth 9.30, P99a about 3.0), the forecast at 1 / 4 / 8 steps, commands zeroed, the quiet-pair error.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | Passes on both seeds | The rollout's compounding shrinks the moves. Next: a rollout term that does not, for example no gradient through the fed-back steps, so planning keeps its rollouts |
  | Fails, but the predicted move reaches at least half the truth (4.65 px) on both seeds | The rollout term is part of it. B (the per-slot head) with the rollout off |
  | Fails, with the predicted move near P99a's | Not the rollout term: B, the per-slot head (the iterate rule) |

**In the event** (STATUS, P103a): **it passes on both seeds.**
- The tapes' first step is 2.14 / 2.21 px (P99a 5.10, the direct fit 3.09).
- The obstacles' predicted move is 6.1–6.4 px against 9.3 (P99a's about 3).
- The commands are used heavily.
- As expected, rolled out on its own predictions it drifts: at 8 steps it is worse than holding still (10.7–11.5
  against 10.19).

By the table: a rollout term that does not shrink the moves.

### P103b. P99a with the rollout's fed-back steps carrying no gradient (27 November, 16:42; P103a's table)

- **One change from P99a:** the 8-step rollout term stays.
  - Each prediction fed back into the next step is detached: the pushforward trick (Brandstetter, Worrall and Welling,
    2022, for neural PDE solvers).
  - Every rollout step still learns from the model's own inputs, so drift is still trained against. But step 8's
    uncertainty cannot reach step 1 through the chain, and that chain is what taught P99a to hedge (P103a).
- **Built:** `rollout_detach` in the slot world model's config. The rolled-out values are unchanged, and only the
  gradient is cut (one new test). GPU against float64: median 2.6e-7, no tensor fails.
- **Length:** 0.047 s a step. 30,000 steps as P99a, about 23 minutes a seed. Snapshots every 2,500 steps give the
  shorter lengths free (P103a's validation plateaued by about 12,000).
- **Bars, both seeds:**
  - the tapes' first step at most 3.09 px (P103a's gain kept);
  - **the forecast at 8 steps at least 10% below holding still** (at most 9.17 px; P99a 9.03, P103a 10.7–11.5),
    which is the rollout's purpose.

  Reported beside them: the predicted move, the forecast at 1 and 4 steps, commands zeroed, the quiet-pair error at 4
  steps (P99's 2.59) and the response.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | Both pass | The first-person slot world model's recipe candidate. Next: the response to the plan, P68's paired term on it (P98c2's recipe and bar) |
  | The first step passes, 8 steps fails | The detached rollout does not stop the drift: the recommended fix (the iterate rule) |
  | The first step fails | Even the detached rollout teaches short moves: the rollout term at a lower weight (the iterate rule) |

**In the event** (STATUS, P103b): **both bars pass on both seeds.**
- The tapes' first step is 2.59 / 2.54 px.
- The forecast is 1.6 / 4.1–4.4 / 6.5–6.6 px at 1 / 4 / 8 steps: the best first-person forecast at every horizon,
  46–50% below holding still at 4 steps.
- The commands carry it (zeroed, 82–91% worse).

It is the first-person slot world model's recipe candidate. Not yet shown: the response to the plan (−0.7 to −0.9 at
4 steps), and P99's quiet-pair bar (4.7–5.6 against 2.59). Next by the table: the paired term.

### P104. The response to the plan: P103b with P68's paired term (27 November, 17:35; P103b's table)

- **One change from P103b:** P68's term on paired branches, as P98c2 added it to P98c1b.
  - From one moment's history the model rolls out two of the moment's four tapes.
  - The difference between its two forecasts is trained towards the difference the slots saw, by L1 over that
    difference's spread (weight 1).
  - **Its rollouts are detached as P103b's** (`rollout_detach` now also reaches the paired term), so the term cannot
    bring back the chain that taught hedging.
- **The training branches** (`cache/p99_train_branches.npz`, building from 17:32, about 10 minutes):
  - the coverage corpus's 1,000 training episodes, 3 moments each, 4 tapes of 16 commands;
  - rendered, encoded by the frozen DINOv2 and carried by P98b round 2's slots, with no labels.
  - The validation branches (`p99_val_branches`) are the bench's, unchanged. P99's plan had the p99s slots here; they
    stay P98b round 2's, so this is one change.
- **Built and checked:**
  - The branches were built 17:32–17:45. Each history matches the slot cache at its moment exactly, and the tapes'
    first commands differ by 1.3 a tape on average.
  - GPU against float64 passes (no tensor fails).
  - A step takes 0.133 s, so P103b's 30,000 steps would take 66 minutes. **20,000 steps a seed** (about 44 minutes)
    fits the 45-minute rule: P103b's validation loss plateaued by 9,000. Snapshots every 2,500 steps show the
    rest.
  - Two seeds, one after the other (`p104.sh`, `runs/p104{0,1}`).
- **Bars, both seeds:**
  - **P98c2's:** the response to the plan explained above 0 at 4 steps, with its interval above 0 (P103b −0.7 to −0.9);
  - **kept from P103b:** the tapes' first step at most 3.09 px, and the forecast at 8 steps at most 9.17.

  Reported beside them: the quiet-pair error (P99's 2.59), the contrast between plans and the response at 1 and 8
  steps.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | All pass on both seeds | C3 shown in first person on learned slots: the planning test in first person, set out for you |
  | The response passes, a kept bar fails | The term's weight (the iterate rule) |
  | The response fails | The response's own path. As on the top-down toy (P71b), the interaction head is the next rung |

**In the event** (STATUS, P104): **the response bar fails on both seeds.**
- At 4 steps the response is −0.39 / −0.26 (P103b −0.89 / −0.70). At 8 steps it is +0.09 / +0.25, with intervals
  across 0.
- Everything else improves or holds: the contrast between plans (0.73–0.74 at 4 steps), the first step (2.30 / 2.26),
  the forecast (8 steps 6.4–6.7) and validation.

By the table: the response head.

### P105. P104 with a per-slot command-response head (27 November, 19:17; P104's table, the iterate rule)

- **The head:** each slot's position step gains h(x, a) − h(x, 0) px.
  - x is the slot's place in view, its last two steps (and whether they exist); a is the frame's command over its
    range. h is a small network (two layers of 128), zero at birth.
  - So it is exactly the command's effect on that slot, and zero with no command. The predictor (with the command by
    AdaLN, as before) carries every other motion.
- **Why this form:**
  - It is the response head's first-person form. The top-down head (P71) reads each obstacle relative to the robot's
    own slot, and in first person there is none: the robot is the camera, so the slot's place in view *is* its place
    relative to the robot.
  - Its inputs are exactly the direct fit's (P98c1: 3.09 px on the tapes' first step). So it is also the step back's
    option B: the fit's form inside the world model.
  - The paired term then trains the head directly on how two commands' outcomes differ.
- **One change from P104;** everything else is P104's, the detached rollouts included.
- **Built:** `command_head` in the slot world model (3 new tests). GPU against float64: median 4.1e-7, none of 72 tensors
  fail.
- **Length:** 0.148 s a step. **18,000 steps a seed** (about 44 minutes); P104's 17,500-step snapshot is the
  like-for-like comparison.
- **Bars, both seeds** (P104's):
  - the response to the plan explained above 0 at 4 steps, its interval above 0;
  - the tapes' first step at most 3.09 px;
  - the forecast at 8 steps at most 9.17.

  Reported: the quiet-pair error (P99's 2.59; a per-slot command effect is the view's shift at each place) and the
  response at 1 and 8 steps.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | All pass on both seeds | C3 in first person on learned slots: the first-person planning test, set out for you |
  | The response fails, but rises above P104's on both seeds | The head's inputs (the slot's size or vector, a depth cue) (the iterate rule) |
  | The response no better than P104's | Two rungs without progress on the response: a reassessment with you |

**In the event** (STATUS, P105): no better than P104. The response at 4 steps is −0.37 / −0.37, and the kept bars
pass. By the table: a reassessment with you.

### The reassessment after P105 (27 November, 21:00; for your decision)

**Where the first-person world model stands:**
- **Forecasting passes** (P103b to P105).
  - The plans' first step is 2.3 px (P99a 5.1).
  - The forecast is 1.6 / 4.1–4.6 / 6.4–6.9 px at 1 / 4 / 8 steps, the best yet, 45–50% below holding still at 4 steps.
  - The commands carry it.
- **The response to the plan does not pass** (−0.26 to −0.39 at 4 steps). It moved from −0.7 to −0.9 with the paired
  term (P104); the response head added nothing (P105).

**Why** (STATUS, P105):
- **The view's shift dominates between plans.** In first person every obstacle's difference between two plans is
  mostly the view's shift: 11–15 px, against reactions of 5.3 px.
- **The rollout shrinks that difference.** The models get its direction right but shrink it as they roll out: a gain
  of 0.87 at 1 step, 0.64–0.70 at 4 and about 0.35 at 8. Each step builds on the last step's slightly short move.
- **It is the compounding, not the step.** Fed the slots' true history, the same models are 2.1–2.3 px off at 4 steps.
  Rolled out on their own predictions, they are 4.3–4.4 px off, as large as the reactions the response score looks
  for.
- **The top-down toy never had this.** Its camera is fixed, so between plans only the robot and the reactions differ.

**The options:**

| Option | What | For | Against |
|---|---|---|---|
| **A (recommended): the command's effect per horizon, not stepped** | P105's head made open-loop. For each horizon h, the slot's displacement due to the plan is predicted directly from the slot's state at the moment (its place in view, its last two observed steps) and the plan's commands up to h. It never reads its own predicted steps, so nothing compounds; the predictor still rolls out the rest. Bar: P99's quiet-pair error at 4 steps at most 2.59 on both seeds (rolled out: 4.1–4.4), then P98c2's response bar | It targets the measured cause, and it is learned, with no geometry built in. P94 on the top-down toy: a per-horizon head did not fade over the horizon | A new head (P94's machinery adapted). P94's started low on the reaction, though here it carries the view's shift, which is set by the commands |
| B: the ground-frame bridge | Each obstacle on the floor plane from the Go2's known camera geometry, the view's shift from odometry; the model learns the obstacles' own motion and reactions (the top-down setting) | It removes the view's shift from the learning altogether | A built geometric step, against your fully-learned rule |
| C: re-scope | First-person forecasting is shown (P103b); the first-person response moves to the Go2 stage; C3 rests on the top-down toy (P89c) | Protects the paper's time | Leaves C3 unshown in first person |

**Your choice (about 21:00): A.**

### P106. P104 with an open-loop trajectory head (27 November, launched 21:04; your choice A at the reassessment)

- **The head:** each slot's positions over a rollout come from a head that never reads a predicted step.
  - Its inputs are the slot's state at the history's last frame (its vector, its place in view, its last two observed
    steps and whether they exist) and the plan's commands up to each horizon.
  - A GRU runs over the plan (hidden 128), and its increments add up to the slot's displacement at each horizon. It is
    zero at birth, so it starts by holding still.
- **The predictor is unchanged.** It still rolls out the vectors (its own positions fed back internally, detached) and
  trains its one-step positions by the teacher-forced term.
- The rollout term and the paired term now train the head on the positions at every horizon.
- **Why not the command's effect added on top** (how option A was worded): the predictor sees the commands too.
  - If the head only added the commands' effect, the view's shift would be counted twice, and the predictor's share of
    it would still compound.
  - Splitting it cleanly needs a world with no commands, but the history's observed steps already carry past commands'
    view shift.
  - So the positions over the horizon come from the open-loop head alone. That is the measured cause's direct fix
    (P105: fed the true steps, 2.1–2.3 px at 4 steps).
- **One change from P104.** P105's per-step command head is dropped: it added nothing.
- **Built:** `trajectory_head` in the slot world model. Three new tests: it holds still at birth, its positions are
  independent of the predictor's rollout and causal in the plan, and the rollout term trains it. GPU against float64:
  median 3.7e-7, none of 76 tensors fail. 0.136 s a step; **18,000 steps a seed** (about 41 minutes); two seeds.
- **Bars, both seeds:**
  - **the quiet-pair error at 4 steps at most 2.59 px** (P99's; P104 4.3–4.5, no model has passed it);
  - the response to the plan explained above 0 at 4 steps, its interval above 0 (P98c2's);
  - kept: the tapes' first step at most 3.09, and the forecast at 8 steps at most 9.17.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | All pass | C3 in first person on learned slots: the first-person planning test, set out for you |
  | The quiet pairs pass, the response fails | The view's shift is fixed and the reactions are now the limit: the response's own path (the iterate rule) |
  | The quiet pairs fail | The open-loop head does not hold the view's shift either: back to you |

### The re-scope after P107 (27 November, 23:55; overnight, by the stop written before P107)

**P107 fails the stop.** Its quiet-pair error is 6.2 / 6.7 px at 4 steps, not below P104's 4.3.

**So, C:**
- **First-person forecasting is recorded as shown.** P103b / P104 forecast the plans' first step at 2.3 px and the
  obstacles at 1.6 / 4.1–4.4 / 6.4–6.7 px at 1 / 4 / 8 steps, 45–50% below holding still at 4 steps. The commands
  carry it.
- **The first-person response to the plan is not shown,** and moves to the Go2 stage with its limit measured. Between
  plans, the view's shift (11–15 px) dominates the reactions (5 px), and the rollout shrinks it. Fed the true steps
  the error is 2.1–2.3 px; rolled out, 4.3–4.4 (STATUS, P105). Two learned fixes failed: the per-slot head (P105) and
  the open-loop trajectory heads (P106, P107).
- **The paper's C3 rests on the top-down toy** (P86, P89c).

**For the morning, open to you:**
- the Go2 stage's plan;
- whether the ground-frame bridge, ruled out overnight by the fully-learned rule, is worth an exception for the
  first-person response;
- the P99s slots and a held-out split, not yet used.

### P108. The ground-frame step, its first part: the robot's turning taken out by the lens and the odometry (28 November; your approval of the fix, after a literature re-review)

**Your direction:** "Continue with the fix, but re-review the relevant literature before doing so." The fix is the
ground-frame step: an exception to the fully-learned rule for the camera's known geometry and the robot's odometry.

**The literature, re-reviewed** (28 November):

| Work | How it handles the camera's own motion | What it means here |
|---|---|---|
| [Yagi et al. 2018, future person localisation in first-person video](https://arxiv.org/abs/1711.11217) | The camera wearer's ego-motion is an input stream, with the person's apparent size as the perspective cue | Ego-motion stated to the model, in image space |
| [Yao et al. 2019, egocentric future vehicle localisation](https://arxiv.org/abs/1809.07408) | The ego-vehicle's planned future motion is modelled explicitly, and it helps most when there is a motion plan | Our plans are exactly such a future ego-motion |
| [Park et al. 2016, egocentric future localisation](https://openaccess.thecvf.com/content_cvpr_2016/papers/Park_Egocentric_Future_Localization_CVPR_2016_paper.pdf) | The view is re-mapped onto the ground plane, aligned with the heading | A heading-aligned frame |
| [Lift-Splat-Shoot](https://arxiv.org/abs/2008.05711), [FIERY](https://arxiv.org/abs/2104.10490), [MILE](https://arxiv.org/abs/2210.07729) | Camera features lifted to a bird's-eye view with the known calibration. Past frames are warped into the present by the ego-motion, and the world model predicts in that frame | The driving world models' standard: predict the world, not the camera |
| [SAVi++](https://arxiv.org/abs/2206.07764) | Slots with a moving camera, helped by depth targets | No slot world model with explicit ego-motion compensation was found, so ours would be a new combination |
| [Navigation World Models](https://arxiv.org/abs/2412.03572) | Whole egocentric frames predicted by diffusion, conditioned on the relative pose | The other route: generate the view |

- **The common lesson:** systems that predict objects from a moving camera remove or state the ego-motion with the
  camera's known geometry. They do not learn it from the objects' motion.

**What the geometry can give here, measured** (`diagnosis/p108_rotation.py`; labels only to score):
- The camera is level, on the robot's centre.
- A turn rotates the view exactly: a column x = 32 + F tan(bearing), F the focal length (39.3 px for 78.3°). A positive
  turn turns the robot right, and every bearing falls by it.
- **The turns explain 89–94% of the between-plan view shift where nothing reacts.** At 1 / 4 steps the true
  difference is 15.8 / 9.9 px; after the turns, 2.3 / 2.7 px is left (translation's parallax and the obstacles' own
  motion).
- A full ground frame would also need each slot's range, from where it meets the floor. On the 16 x 16 patch masks
  that is too coarse beyond about 15 px. So the first part is the rotation, which needs no depth.

**The design (one change from P104, the recipe):** `heading_frame` in the slot world model.
- Inside every prediction, each slot's column becomes its bearing, plus the robot's accumulated turn since the
  window's last frame (from the commands' turns). The view's x becomes a heading-fixed coordinate; the rows are
  unchanged.
- The predictor works on that, then converts its prediction back to the view with the turn of the step it predicts.
- So at birth it predicts a still world under the robot's turns, not a still view.
- The losses, the paired term and the bench all stay in the view's coordinates, unchanged. The predictor still reads
  all three commands, so translation's parallax is still learned.
- On the Go2 the same step needs the front camera's horizontal field of view and the yaw from its odometry or IMU.

**Built and checked:** `heading_frame` (3 new tests: the conversion round-trips; at birth a turn moves every slot as
a level camera's turn does; it trains). GPU against float64: median 7.4e-7, none of 66 tensors fail. 0.138 s a step;
**18,000 steps a seed** (about 41 minutes; P104's 17,500-step snapshot compares). Launched 00:10 (`p108.sh`).
- **Untrained, the turns alone** (the model at birth) read the quiet-pair error at 4 steps at 3.01 px (P104 4.3–4.5)
  and the tapes' first step at 2.86 px (bar 3.09). On the episodes it is worse than holding still (9.7 / 16.8 at
  4 / 8 steps): the robot turns to follow obstacles, so they stay put in view, and the floor and sky regions stay
  put under any turn. Training has to learn which slots follow the turn (from their vectors).
- Predictions beyond 0.9 rad off the view's axis are held there (the view spans 0.68). That cut the untrained
  model's outliers at 8 steps (response −16.9 to −4.2).

**Bars, both seeds** (P104's, with P99's quiet pairs):
- the response to the plan explained above 0 at 4 steps, its interval above 0 (P104 −0.39 / −0.26);
- the quiet-pair error at 4 steps at most 2.59 px (P104 4.3–4.5);
- kept: the tapes' first step at most 3.09, and the forecast at 8 steps at most 9.17.

**What it decides:**

| Reading | Next |
|---|---|
| All pass on both seeds | C3 in first person: the checks without training (P89c's ablation in first person), then the first-person planning test, set out for you |
| The quiet pairs pass, the response fails | The view's shift is fixed and the reactions are the limit: P95's budget for the paired term (the iterate rule) |
| The quiet pairs fail | The second part: range for the translation (the slot's floor contact, or a learned range), set out for you |

**In the event** (STATUS, P108): the quiet pairs fail (4.32 / 4.54 px), and trained it reads exactly as P104. The
turns alone, untrained, read 3.01. Training cancels the rotation partly for every slot, because the floor, walls and
sky regions (most slots) stay put in view under a turn.

**My decision** (01:35, still overnight; your last direction "continue with the fix"):
- The table's row for this reading was "the second part, range for the translation, set out for you". Its premise
  was that the translation is what is missing. The measurement contradicts that: the rotation was given, and training
  removed it.
- So the next rung is the targeted fix, one change: P109.

### P109. P108 with a learned gate per slot: how much the slot turns with the world (28 November, 01:35; my decision, overnight)

- **The gate:** each slot's heading compensation is scaled by g, between 0 and 1, from its vector at the window's last
  frame (a small network, 64 wide, then a sigmoid).
  - g = 1: the slot is fixed in the world, so a turn moves it in view exactly (an obstacle).
  - g = 0: the slot is fixed in the view (the floor and the sky).
- It starts at g = 0.88 for every slot (the untrained heading frame's reading). It is learned by the same losses, with
  no labels.
- The predictor no longer has to learn a step that cancels the rotation for the regions, so nothing of it can leak to
  the obstacles or compound.
- **Bars and table:** P108's. If the quiet pairs fail again, the gate's values are read per slot kind (labels to score
  only) before anything else trains.

**In the event (P109, seed 0; seed 1 running):**
- The quiet pairs read 4.05 px and the response −0.55, as P108.
- **The gate learned to switch the compensation off for every slot:** 0.04 on obstacle slots, 0.00 on the others
  (`diagnosis/p109_gates.py`).

**Why** (`diagnosis/p109_confound.py`; labels only to score):
- In the training episodes an obstacle's true view move under a turn is only **0.73** of what the turn alone does (the
  turn explains 58%).
- On the plans' tapes it is **1.06** (92%).
- The behaviour policy mostly chases obstacles. When it turns, the obstacle has usually moved that way already, so in
  the episodes a turn carries information about the obstacle's own motion. A world model trained on them learns that
  turns move obstacles about 0.7 as far as geometry says, and the plans, which do not chase, expose it.
- This is the confounding the literature names:
  - [BECAUSE](https://arxiv.org/abs/2407.10967): "sub-optimal behavior policies introduce spurious correlations
    between actions and states" in offline model-based RL;
  - [de Haan et al. 2019](https://arxiv.org/abs/1905.11979): interventions, not observational data, settle the
    causal model.

### P110. P108 trained on the interventional tapes too: the world loss on the training branches as trajectories (28 November, 02:35; my decision, until 10:00)

- **One change from P108** (the heading frame, no gate). Beside the episodes' world loss and the paired term, each
  step trains the same world loss on 16 windows from the training branches:
  - the moment's 12 observed history frames, then the first 8 steps of one of its tapes (hold, approach, retreat,
    random), at weight 1;
  - the tapes are chosen at the moment and do not follow the obstacles afterwards, so on them a turn's effect is the
    geometry's, which the heading frame states;
  - 1,000 episodes x 3 moments x 4 tapes, already cached (no labels).
- **Bars and table:** P108's. If the quiet pairs pass and the response fails: P95's budget for the paired term.
- **Otherwise:** the episodes' share. Train on the branches alone, or rebuild the corpus with less chasing.
- **Built and checked:**
  - `branch_world_losses` and `branch_world_weight` (one new test: the window is the moment's history, then the
    tape, the same loss as an episode window).
  - GPU against float64 with the term: median 4.3e-7, none of 66 tensors fail.
  - 0.187 s a step on a free GPU, so **14,000 steps a seed** (about 44 minutes). P108's validation plateaued by
    about 12,000; its 12,500-step snapshot compares.
  - Launched 03:03 (`p110.sh`). P109 seed 1 agrees with seed 0 (quiet pairs 4.54, gate 0.04).
- **What P110 decides** (written at 03:20, before its result):

  | P110 reading (quiet pairs at 4 steps; response at 4) | Next |
  |---|---|
  | Quiet pairs at most 2.59, response above 0, both seeds | C3 in first person: P89c's ablation in first person without training, then the planning test set out |
  | Quiet pairs pass, response fails | P111: the paired term at P95's budget (64 moments a step, every tape about the tapes' mean) |
  | Quiet pairs below 4.0 on both seeds but above 2.59 | P111: the branches' world loss at weight 3, shifting the balance further to the interventional data |
  | Quiet pairs 4.0 or worse | Three failures in a row (P108–P110): a step back with first principles and the literature, then my recommendation |

**In the event** (STATUS, P110): no better. The quiet pairs read 4.32 / 4.22 px. Three failures in a row (P108–P110),
so a step back.

### The step back after P110 (28 November, 04:35; my decision, until 10:00)

**First principles** (STATUS, P110):
- Learned models make the between-plan rollout worse than no learning: the turns alone read 3.0 px, every trained
  model 4.1–4.5.
- Fed the truth they read 2.1–2.3, so each single step is good.
- **The shortfall travels through the obstacle's own predicted history,** mostly its positions and the recent steps
  read from them. The context costs almost nothing, nor does the episodes' confounding at one step (the learned turn
  effect is 0.87 against the slots' 0.91).

**The literature:**
- **[Sanchez-Gonzalez et al. 2020](https://arxiv.org/abs/2002.09405)** (learned simulators). Models trained on true
  one-step data never see inputs corrupted by accumulated noise. In a rollout their own predictions are out of
  distribution, so the errors compound. The fix is noise on the input history in training, with the targets true, so
  the model learns to correct its own drift.
- **[Brandstetter et al. 2022](https://arxiv.org/abs/2202.03376)** (the pushforward trick, P103b) trains on the model's
  own rolled inputs. It is in the recipe already, and it did not close this gap.
- **[Bengio et al. 2015](https://arxiv.org/abs/1506.03099)** (scheduled sampling) is the same idea for sequence models.

**My decision:**
- P111: the recipe (P104) with noise on the input positions in training.
- The heading frame and the branch world loss stay out. Neither changed anything, so the attribution is clean.

### P111. P104 with noise on the input history's positions in training (28 November, 04:40; the step back)

- **One change from P104:** in the world loss, every input frame's slot positions get independent Gaussian noise (σ =
  0.5 px a frame, so about 0.7 px on each step read as velocity, a quarter of a typical step). The targets stay true.
  - So the model learns to predict the true next state from a slightly wrong history, as it must in a rollout.
  - The vectors, the paired term and the bench are unchanged.
- **Bars and table** (written before the result):
  - The bars are P108's (quiet pairs at most 2.59; response above 0; first step at most 3.09; 8 steps at most 9.17).
  - All pass: P89c's ablation in first person, then the planning test set out.
  - The quiet pairs pass, the response fails: P95's budget.
  - The quiet pairs below 4.0 but above 2.59: the noise scale (1.0 px), or the obstacle's held velocity.
  - The quiet pairs 4.0 or worse: the held observed velocity in the rollout (a structural cut of the route) is my
    next recommendation.
- **Built and checked:** `input_noise` in the trainer, `noise` in `raw_world_losses` (one new test: the inputs move,
  the targets do not). P104's device check passes (none of 66 tensors fail); the noise only moves inputs. 0.132 s a
  step, **20,000 steps a seed** as P104 (about 44 minutes). Launched 04:36 (`p111.sh`).

**In the event** (STATUS, P111): no better (4.39 / 4.40 px). Four failures in a row (P108–P111), and two rungs without
progress: a reassessment, mine.

### The reassessment after P111 (28 November, 06:05; my decision, until 10:00)

- **Every trained variant reads 4.1–4.5 px between plans at 4 steps,** whatever changed: the head, the frame, the gate,
  the interventional data, the noise.
- The untrained heading frame reads 3.0, and the recipe fed the true history 2.1.
- So the limit is common to every run: the loss's make-up. The region slots are 95% of the slot-frames, so they carry
  95% of every term, and the obstacles' multi-step behaviour gets about a twentieth of the signal (P99's cause, still
  in the loss).
- The pre-written next step (the held velocity) would not touch that.
- **My decision: test the common cause directly first.** P112 is a diagnosis with labels (allowed for diagnosis, never
  a recipe).

### P112. Diagnosis: P104 with the world loss on the obstacle-bound slots alone (labels choose them) (28 November, launched 06:07)

- **One change from P104:** the episodes' world loss weighs only the slots bound to a near or middle obstacle at each
  frame (P99's rule: the labels' cover, more than half visible, within 30 px). Every other slot weighs 0. The paired
  term is unchanged.
- **Two seeds of 10,000 steps** (about 22 minutes each; the validation plateaus by 9,000).
- **What it decides:**

  | P112's quiet pairs at 4 steps | Reading | Next |
  |---|---|---|
  | 3.0 px or better on both seeds | The loss's make-up is the limit | A label-free weight for the obstacles (P113), set out from P112's reading |
  | Between 3.0 and 4.0 | Part of it | The same, with the rest weighed |
  | 4.0 or worse | Not the make-up: the limit is the slots' rolled targets themselves | Stop the rungs; the report at 10:00 |

**In the event** (STATUS, P112):
- The quiet pairs read 4.60 / 4.86 px. By the table: not the loss's make-up, so **the rungs stop** (07:00).
- Weighing only the obstacles did give the best forecast yet (3.5–3.75 px at 4 steps, a fifth below P104), with
  labels.
- **The measured limit:** the between-plan error is two plans' nearly independent forecast errors (correlation +0.19),
  so the 2.59 px bar needs each plan's 4-step forecast within about 2.2 px. The best here is about 3.5.

**For you at 10:00** (my recommendations, not acted on):
1. **Make the forecast precise at 4 steps, not the view's shift alone.** P112 shows the region slots' share of the
   loss costs a fifth. A label-free way to weigh the obstacles is the first thing to find. The two cues tried, the
   turn-following of a slot's history and its mask's compactness, are weak (AUC 0.58, and size not objectness), so
   it is an open question.
2. **Or measure the response where per-plan error cancels.** For example, both plans' forecasts from one shared
   rollout up to where the plans diverge, or the planner's own test (P86's form) in first person, which needs no
   2.6 px bar.
3. **The paired-plan term at P95's budget** is the cheap label-free test of 1. That term is weighted towards plan-
   sensitive (object) slots by construction, since the floor and sky barely differ between plans.

### P113. P104 with the paired term at P95's budget: label-free weight on the obstacles (28 November, launched 06:56; my decision, until 10:00)

**Against the stop written before P112:**
- That row read "4.0 or worse: not the loss's make-up". The decomposition after it shows something more specific:
  - the make-up does cost the forecast (P112: a fifth at 4 steps);
  - the between-plan bar needs per-plan precision of about 2.2 px, which needs that fifth and more.
- So one label-free test of the weighting is worth the time left before 10:00 (your direction: iterate until then).

**The rung:**
- **One change from P104:** the paired term at P95's budget, 64 moments a step with every tape about the tapes' mean
  (`branch_tapes all`, `branch_batch 64`).
- The paired term weighs slots by how they differ between plans, so the floor and sky, which barely differ, count
  little. It is a weight on the obstacles by construction, with no labels.
- **Checks:** GPU against float64 for the all-tapes term (median 2.9e-7, none of 66 tensors fail). 0.393 s a step, so
  **6,500 steps a seed** (about 43 minutes); P104's 7,500-step snapshot compares.
- **What it decides** (written now):

  | P113 reading | Reading | Next (for you at 10:00) |
  |---|---|---|
  | The episodes' forecast at 4 steps at least 10% below P104's on both seeds | Label-free weighting works | Carry it, and target per-plan precision |
  | Less | Not by this route | The two other recommendations above |

  The response and the quiet pairs are reported as always.
- **The comparison, fixed before the result:** P104 at the matched length, its 7,500-step snapshots, reads the
  episodes' forecast at 4 steps at 4.64 / 4.76 px (at 20,000 steps, 4.44 / 4.12). So "10% below" is at most
  4.18 / 4.28 px on seeds 0 / 1. (The snapshots made this comparison without retraining.)

**In the event** (STATUS, P113): the episodes' 4-step forecast reads 4.38 / 4.58 px, 4–6% below P104 at the same
length, against the 10% bar (P112 with labels: 15–22%). Not by this route. The rungs stop (08:25).

### The night's close (28 November, 08:30): where the first-person world model stands, and my recommendations

**Shown:**
- forecasting in first person (P103b, P104), best with labels weighing the obstacles (P112, a diagnosis);
- the measured route of every failure since P99 (STATUS, P105–P113).

**Not shown:** the response to the plan in first person.

**The limit, measured:** per-plan precision. Each plan's 4-step forecast is 3.7–3.9 px off, and the two plans' errors
nearly independent. The between-plan bar needs about 2.2 px; the slots' own outcomes reach 1.4.

**My recommendations, in order:**
1. **A first-person planning test** (P86's form) on P104, as the response's real test.
   - On the top-down toy the planning gain was the response to the plan (P89c), while the between-plan score was
     much weaker than here.
   - A planner compares candidates from one shared history, so errors common to the candidates matter less.
   - The test needs a first-person planner and task, to be built and set out for you.
2. **A label-free weight on the obstacles.**
   - P112 shows the region slots' share of the loss costs a fifth of the forecast.
   - Three cues are weak: turn-following (confounded), compactness (it measures size), and the paired term (4–6%).
   - The cue that should work is the interventional one: slots whose outcome differs between the branches' plans
     as the geometry says. Measured once per moment and carried by the slot's identity through the window.
3. **The Go2 stage,** with the recipe as it stands (P104), the response test there being the planner's.

### P114. The first-person planning test (28 November, 09:58; set out for your approval, your "Approved" to setting it out)

**Why:** the response's real test, as on the top-down toy, where the planning gain was the response to the plan (P86,
P89c) although the between-plan score was weaker than here. A planner compares candidates from one shared history, so
errors common to them matter less than in the between-plan bench (STATUS, P112).

**The test (M3b's, in first person):**
- **Tasks:** P86's 1,000 all-yielding tasks, kinds hidden, 48 steps. The robot is the camera, starting with the goal
  ahead and the three obstacles across the way.
- **Reading:** steps to the goal paired task by task (`diagnosis/paired_steps.py`), with clean success as the guard.
- **Perception at every step, as the robot would run it:** render, the frozen DINOv2, and P98b round 2's slots carried
  through the task.
- **The planner:** P86's CEM over body-frame command tapes (forward, sideways, turn): 12 steps, 64 samples, 3 rounds,
  replanning every step.
- **The cost:**
  - the robot's own path from its commands (its odometry, exact) and the distance to the goal at the tape's end;
  - plus a clearance cost from each obstacle slot's predicted place relative to the robot: its bearing from its
    predicted column (the lens), its range from its apparent size.
- **Forecasters:**
  - truth;
  - `marginal` (the kinds averaged, the fair ceiling);
  - `slots_cv` (constant velocity on the slots);
  - the JEPA, P104;
  - P104 with each obstacle's response replaced by its mean over the candidates (P89c's ablation).
- **Bars** (M3b's):
  - the JEPA faster than `slots_cv` (the paired steps' 95% interval below 0), with clean success no lower;
  - the ablation slower than the JEPA, so the gain is the response to the plan.

**Measured for the cost** (09:50, labels only to score):
- A slot's apparent size gives its range. Log mass against log distance correlates −0.97 on the validation
  obstacles: range goes as mass^−0.57, within about 11%. That is the perspective cue future-localisation work uses
  (Yagi et al. 2018).
- The world model does not forecast mass. Read linearly from its slot vector, log mass has R² 0.79 (about 25% in
  range).

**For your choice: how the planner reads an obstacle's range along a candidate.**

| Option | What | For | Against |
|---|---|---|---|
| **A (recommended)** | P104 also predicts each slot's apparent size (log mass): one added output, retrained (about 45 minutes a seed). Range from size, scaled by the lens and the toy's obstacle size (a harness assumption, stated) | Everything from observation; the size cue is strong (−0.97) | A retrain, and the scale assumes known obstacle size |
| B | Size read from P104's predicted vector by the linear readout (R² 0.79) | No retraining | Noisier (about 25% in range) |
| C | Range from the simulator in the cost (a diagnosis) | Tests the response's value alone | Not a deployable result |

**Build** (after your choice):
- `eval.fp_planning`: the task, the perception loop, the planner and the forecasters, with tests and the GPU check.
- On the GPU, a few hours a forecaster (perception at every step of 1,000 tasks by 48 steps, plus the CEM rollouts).
- About a day for the full table.

**Your choices (about 10:00–11:05):**
- **The range: A,** P104 also predicts each slot's apparent size (P114a, training from 10:50 on the size caches).
- **Obstacle slots for the planner: solve objectness first** (P115).

### P115. Objectness from the robot's own interventions (28 November, 11:10; your choice)

**P115a, done without training** (STATUS, P115): the interventional score and a head learned from it. The head
separates obstacle-bound slots at every frame at AUC 0.93, with no labels.

**P115b: the world loss weighted by the head**, P112's gain without labels (written before the run):
- **One change from P114a:** each slot-frame's weight in the episodes' world loss is clip((h − 0.3) / 0.4, 0.05, 1),
  h the head's objectness from the slot's vector. So the floor and sky weigh about 0.05 and obstacles about 1.
- **Two seeds,** at P114a's length, after P114a.
- **Bar:** the episodes' 4-step forecast at least 10% below P114a's on both seeds (P112 with labels reached 15–22%).
- **Then P114** (the planning test) runs on the better of P114a and P115b. Its obstacle slots are those with h above
  0.5, and their range comes from the predicted size.

**P114, built** (`eval.fp_planning`; 4 new tests: the lens lift inverts the projection, the drive path is the
odometry, the size calibration is monotone, truth plans to the goal):
- **The size calibration** (fitted once on the training split's labels, a stated harness constant): log distance =
  −0.5794 · log(mass + 1) + 6.3578, within about 11%.
- **The online perception against the caches** (`diagnosis/p114_perceiver_check.py`): order-free, each online slot
  lies a median 0.6–1.0 px from a cached one (90th percentile about 5 px). Slot order differs with the first
  frame's random draw.
- **Smoke runs, 10 tasks each:** truth 20 of 20 clean, `slots_cv` 9 of 10, the JEPA (P114a's 12,500-step snapshot)
  9 of 10, `jepa_mean` 8 of 10. A batch of 10 tasks takes about 5 s for `slots_cv`.
- **Running now:** truth, `marginal` and `slots_cv` on the 1,000 tasks (`p114_refs.sh`), beside P114a's training.
  The JEPA and its ablation follow on the better of P114a and P115b.

### P116. Option A: Lifted ego-stabilised ground-frame world model, online objectness, and a frozen held-out test split (28 November; approved)

**Why (audit of P104–P115):**
1. **The P114 comparison was asymmetric against the world model:** `slots_cv` lifted observations to world coordinates
   first (using exact camera intrinsics and odometry) and ran constant velocity there, removing 100% of camera rotation.
   `jepa` rolled out for 12 steps in unstabilised camera pixels (where `p114a0` underpredicts turns with 10.48 px quiet
   error at 8 steps) and was lifted afterwards with exact heading, causing stationary obstacles to drag into every
   candidate turn (`p114a0` read 0.890 clean at 300 episodes against `slots_still` 0.905 and `slots_cv` 0.941).
   `jepa_mean` was similarly confounded because averaging lifted positions cancelled both reactions and turn-drag.
2. **Validation split exhaustion:** `p99_val` has been reused across 20+ iterations (`P98c1`–`P115`). A brand-new
   held-out `test` split (200 coverage episodes, 6 branch moments each, fresh seeds; plus fresh planning seed `116`)
   is generated and kept strictly untouched until final scoring.
3. **Two bugs fixed first:** `branch_losses` / `branch_losses_all` now separate `size_channel`; `fp_planning.py` loads
   the world model once per run rather than 480 times.

**Design (clean, self-contained `models.lifted_world` & `training.lifted_world`, directly transferable to Go2 RGB-D):**
- **Moment-local ground frame (zero global GPS, zero privileged inputs at deployment):**
  - At every decision moment $t_0$, the coordinate origin is the robot's current pose $(0, 0)$ facing $+x$.
  - Past history poses $(t_0 - H + 1 \dots t_0)$ and future candidate poses $(t_0 + 1 \dots t_0 + S)$ come strictly from
    local odometry (executed commands and candidate commands).
  - Every slot's observation `(column, log(mass + 1))` is lifted into this moment-local ground frame using known camera
    focal length and local odometry (on the Go2: RGB-D depth + VO).
- **Objectness (label-free):** compare online single-trajectory yaw-consistency (no simulator resets needed) against
  P115's branch-interventional head on `p99_val`; freeze the objectness head and threshold before touching `test`.
- **World model (`models.lifted_world.LiftedWorldModel`):**
  - Operates on lifted slot trajectories in the moment-local ground frame: slot vectors (ablated: `use_vectors=True` vs
    `False` to verify whether latent vectors help beyond geometry), lifted local position, last two lifted steps, and
    position relative to the robot's local trajectory.
  - Explicit local robot-interaction head (conditioned on obstacle position relative to the robot's next pose, smoothly
    faded to zero beyond 24 px, zero at birth) + transformer over slots for passive dynamics and slot-vector prediction.
  - Trained with L1 loss, pushforward-detached 8-step rollouts, objectness-weighted episode loss, and sim-time paired
    counterfactual branch loss (`branch_losses` in the moment-local ground frame).
- **Two seeds (`0`, `1`) + `no_vectors` ablation.** Run GPU-vs-float64 gradient check and unit tests before training.

**Bars (set before training; evaluated on `val` for gate, then scored ONCE on the frozen `test` split):**
1. **Offline response & forecast (on lifted world-frame obstacle positions):**
   - Quiet-pair error at 4 steps at most `2.0 px` (lifted geometry removes camera rotation by construction).
   - Response to the plan explained (`R²`) strictly above `0` at 4 and 8 steps, 95% bootstrap CI wholly above `0`.
   - 4-step and 8-step obstacle forecast error beats lifted `slots_cv` on both seeds.
2. **Closed-loop first-person planning (`eval.fp_planning`, fresh held-out seed `116`, 1,000 all-yielding tasks, 48 steps):**
   - Both `slots_cv` and `jepa` receive the exact same lifted object slots and objectness filter.
   - `jepa` beats `slots_cv` on paired clean steps to goal (95% CI wholly below 0) with clean success at least `slots_cv`'s
     (no contact regression).
   - `jepa_mean` (now an unconfounded reaction ablation in the moment-local ground frame) is significantly slower than
     `jepa` (95% CI wholly above 0), proving the gain comes from plan-dependent obstacle reactions.
3. **Stop rule (strictly enforced, no overrides):**
   - If the lifted world model fails the offline response bar (`R²` CI not above `0` at 4 steps on both seeds) after at
     most one targeted diagnostic fix, stop toy iteration and bridge directly to Go2/Genesis (`M4`) with the measured
     limits documented.

### P117. Milestone M4: Go2 in Genesis — lifted ego-stabilised camera-slot world model (28 November; approved)

**Why:** P116 resolved first-person response (`R² +0.70–0.75`) and closed-loop planning (`−1.63 / −1.85` steps vs
`slots_cv`, `−2.87` causal reaction effect) on the toy, with a small contact gap attributable to ~11% apparent-size
depth noise. On the Go2 in Genesis (`corpus_v2`), trained VideoSAUR slots on `32×24` DINOv2 features
(`outputs/camera_slots/s2/model.pt`) already bind `79.5%` of walkers in view and onboard 2D range lifting achieves
`3.1–3.6 cm` median localisation error (`eval.slot_measures`, 15-unit check: `5.8 cm` slot floor at `1.6 s` vs
`0.292 m` `lifted_cv` and `0.344 m` `hold`).

**Splits (strict zero-leakage discipline):**
- `train`: `600` walker-bearing `lewm_train` units already in `features_vits14_x2` (`459,524` frames; `356` polite,
  `184` rude, `60` reactive).
- `val`: `100` walker-bearing `lewm_val` units already in `features_vits14_x2` (`72,491` frames; `22` `transfer`).
- `test` (frozen, untouched until final scoring): `150` walker-bearing `lewm_val` units strictly disjoint from
  `features_vits14_x2` (including all remaining unseen-appearance `transfer` units), never seen during `s2` training
  or validation.

**Pipeline (`data.go2_lifted`, `training.go2_lifted`, `eval.go2_lifted`):**
- **Deployment perception (zero privileged inputs):** carried `s2` VideoSAUR slots (`6` slots, `128-D`) lifted via
  onboard camera pinhole + onboard 2D range scan (`range.npz`) + Go2 odometry (`pose`) into the moment-local ground
  frame (zero global GPS, zero wall map, zero walker labels/kinds/counts).
- **Model:** exact `models.lifted_world.LiftedWorldModel` (with optional per-frame `valid` mask for occluded/absent
  slots), at `STEP_FRAMES = 4` (`0.4 s`/step), `history = 8` (`3.2 s`), `rollout = 8` (`3.2 s`), metric scales
  (`scale_px = 4.0 m`, `step_px = 0.15 m`, `reach_px = 1.2 m`, `cutoff_near = 1.6 m`, `cutoff_far = 2.2 m`,
  `passive_weight = 0.25`, `rollout_detach = True`).
- **Training objective (explicit sim-to-deploy disclosure):**
  - Episode loss (`lifted_world_losses`): 100% self-supervised on real carried `s2` lifted slots and `128-D` slot
    vectors, weighted by a label-free moving-slot objectness cue (floor weight `0.1` on static corridor slots so
    corridor context stays in the slot latents).
  - Sim-time counterfactual branch loss (`lifted_branch_losses`): deterministic kinematic walker replay
    (`eval.mover_probe.replay` + `branch`) from shared `train` moments under 4 tapes (`hold`, `advance +0.30 m/s`,
    `retreat −0.25 m/s`, `random_safe`), supervising the between-tape position contrast about the 4-tape mean.
    Zero simulator states or branches are ever used at inference/evaluation.
- **Runs:** two seeds (`p117_s0`, `p117_s1`) + `use_vectors=False` ablation (`p117_novec`) + episode-only ablation
  without counterfactual branches (`p117_nobranches`). GPU-vs-float64 gradient check and unit tests before launch.

**Pre-registered bars (gated on `val`, scored ONCE on frozen `test`, broken out by `all`, `waiting`, `polite`, `rude`,
`reactive`, and `transfer`):**
1. **Offline Go2 forecast (`1.6 s` and `3.2 s`):** median walker error beats both `hold` and speed-clamped `lifted_cv`
   on both seeds (including on unseen-appearance `transfer` units).
2. **Offline Go2 counterfactual response (`retreat` vs `hold` and `advance` vs `hold` at `1.6 s` and `3.2 s`):**
   - Response `R²` strictly above `0` (95% unit-cluster bootstrap CI wholly above `0`) on both seeds.
   - Response slope on reacting walkers (`|true_diff| > 0.05 m`) strictly above `0.25` (95% CI wholly above `0`).
   - Far quiet spurious response (`dist > 2.2 m`) identically `0.000 m`; nearby non-reacting median `< 0.10 m` at `1.6 s`.
3. **Ablation:** full `p117` beats `p117_nobranches` on response `R²`/slope (confirming counterfactual branches cure Go2
   policy confounding) and reports `p117_novec` honestly to measure the value of `128-D` DINOv2 slot vectors on Go2.
4. **Stop rule:** at most one targeted diagnostic fix on `val` before scoring frozen `test` once.

### P118. Option 1: Appearance-invariant interaction synthesis + Go2 closed-loop planning (29 November; approved)

**Why (from `P117b`'s frozen `test` ablation):**
1. **Clean division of labour:** `128-D` DINOv2/VideoSAUR slot vectors improved Go2 episode forecasting across every
   subset (`0.192–0.200` vs `0.213 m`; `transfer` `0.212–0.218` vs `0.242 m`), whereas removing visual appearance from
   the interaction predictor (`p117b_novec`) lifted cross-scene counterfactual generalisation (`retreat` `R² +0.572 /
   +0.551` vs `+0.446–0.467`, `transfer_retreat` `+0.551 / +0.540` vs `+0.302–0.354`, `random` `+0.183 / +0.106` CI
   wholly `> 0`, `advance` `+0.056 / +0.030`).
2. **Go2 closed-loop planning gap:** `P117b` validated Go2 offline; closed-loop planning on Go2 mazes (`eval.decision_bank`
   and `eval.kinematic_missions` under P22's frozen rule) has not yet been measured for `LiftedWorldModel`.

**Part 1 — Hybrid `LiftedWorldModel` (`interaction_geom_only=True`):**
- `self.predictor` (`OwnHistoryPredictor`, `128-D`, `depth=4`) keeps the full `128-D` DINOv2 slot vectors + lifted
  positions/steps to predict passive motion (`dp_own`) and next slot vectors.
- `self.geom_predictor` (`OwnHistoryPredictor`, `64-D`, `depth=2`) reads ONLY appearance-invariant lifted geometry
  `[pos, steps, has]` over the full `3.2 s` history and feeds the interaction head (`dp_react`).
- Train two seeds (`p118_s0`, `p118_s1`, `4,000` steps) + a second geometry-only seed (`p117b_novec_s1`) for two-seed
  closed-loop planning; verify GPU-vs-float64 gradient parity and unit tests before launch; gate on `val`, then score
  ONCE on frozen `test`.

**Part 2 — Go2 closed-loop planning (`planning.lifted_model`, `eval.decision_bank`, `eval.kinematic_missions`):**
- Wire `lifted:<path>`, `lifted_mean:<path>` (P89c reaction ablation), and `lifted_off:<path>` (passive-only ablation)
  into `planning.sampling.make_model` using the exact same onboard `ring_walkers.Tracker` + `Slots(6)` as
  `ring_velocity` (zero privileged inputs, zero wall raster—zero-shot transfer of the Go2 camera-slot-trained
  `LiftedWorldModel` into closed-loop Go2 maze planning!).
- Evaluate across 32 CPU cores under P22's frozen rule (`GO2NAV_EXACT=1 GO2NAV_RECOVER=1 GO2NAV_WALKER_PRICE=300
  GO2NAV_W_STILL=0`, `horizon=6.4 s`, `terminal=walkers`):
  1. **Paired Go2 decision bank** (`outputs/decision_bank/bank`, `2,237` moments across `rude4`, `rude12`, `polite12`,
     `reactive12`): compare `lifted` (both seeds), `lifted_mean`, `lifted_off`, `ring_velocity`, `M5`, `dice:8`, `true`.
  2. **Closed-loop Go2 round-trip missions** (`eval.kinematic_missions`, `validation` mazes `10–29`, ep `0, 1`):
     - `1–2` walkers (`polite`, `rude`, `reactive`, 80 missions each) and `4` `rude` walkers (40 missions), comparing
       `lifted` (seed 0 & seed 1) vs `ring_velocity` vs `lifted_mean` (causal reaction ablation) vs `lifted_off`.

**Pre-registered bars:**
1. **Part 1 (Hybrid model on frozen `test`):** forecast matches `p117b_s0`/`s1` (`≤ 0.205 / 0.405 m`, beating
   `p117b_novec` and `lifted_cv`) AND counterfactual response matches `p117b_novec` (`retreat` `R² ≥ +0.50` at `1.6 s`,
   `transfer_retreat` `R² ≥ +0.45`, `random_vs_hold` 95% CI wholly `> 0`).
2. **Part 2 (Go2 closed-loop planning):** `lifted` (zero-shot from Go2 Genesis camera slots, zero wall raster!) reduces
   contact stops and decision-bank regret sharply vs `ring_velocity` while staying at or above parity on round trips,
   and `lifted` vs `lifted_mean` / `lifted_off` isolates the causal effect of predicted walker reactions cleanly.

### Overnight, 27–28 November (your authorisation, 21:25)

**Extended (28 November, about 02:30):** "Iterate until 10am, I trust your recommendations as next steps, iterate until
then."
- Until 10:00 I take my recommendation at every decision point. I write it here before acting.
- Every rule below still holds. Your approval of the ground-frame step (the lens and the odometry) stands as given.



**What you said:** "Ensure you have enough approved to run overnight. Use your recommendation, stick to prior rules
other than that."

**So:**
- At every point that would come to you (a step back, a reassessment, a table's "back to you"), I take my recommended
  option, write the reasoning here first, and go on.
- **Every other rule holds:**
  - one change a rung, two seeds, runs of 45 minutes or less (longer only with a reason here);
  - GPU against float64 and a smoke run before each launch, and rocm-smi before it;
  - at most two GPU processes, training never shared when the length matters;
  - the stop rule and no patch loops;
  - the iterate rule (three failures in a row: first principles and the literature), and the progress ledger (two
    rungs without progress: a reassessment, now mine);
  - labels only to score;
  - the fully-learned rule: no built geometry, so the ground-frame bridge stays out;
  - snapshots and logs every run;
  - STATUS, PLAN, memory and the status page after each result, and commits, with no pushing.

**My recommendation at each of P106's outcomes, written before its result:**

| P106 reading | Next |
|---|---|
| All pass | Two checks before the planning test, each without training. (1) The ablation in P89c's form: each obstacle's predicted response replaced by its mean over the tapes, so the response's share of the bench is measured. (2) The bench on P99's held-out first-person episodes, if they exist (otherwise built). Then the first-person planning test, set out here for the morning |
| The quiet pairs pass, the response fails | P107: the paired term at P95's budget (64 moments a step, every tape about the tapes' mean). P95 found the response data-starved on the top-down toy |
| The quiet pairs improve on P104 (under 4.3 px) but fail | The open-loop head under-trained, or short of inputs: P107 tests which by the snapshots and a direct fit of the head's form (no training first) |
| No better than P104 | The open-loop head does not hold the view's shift either. With B ruled out, my recommendation is C, re-scope: record first-person forecasting as shown, and leave the first-person response to the Go2 stage. I would use the night for the paper's write-up of what is shown and stop GPU work |

### The step back after P106 (27 November, 22:27; overnight, my decision)

**Three failures in a row** (P104, P105, P106).
- P104 moved the response from −0.8 to −0.3 and is the best reading.
- P105 changed nothing.
- P106 fell back to P99a's short moves.

**First principles:**
- **What works** is one step predicted from the slots' true recent motion. Fed the true history, P104 is 2.1–2.3 px off
  between plans at 4 steps where nothing reacts (P105's check), at the slot floor's gain.
- **What has failed** is every multi-step training signal, by L1 on the slots' noisy positions, that lets a late,
  uncertain horizon's error reach an early prediction:
  - the stepped rollout (P99a; cut by detaching, P103b);
  - the compounding through the model's own short steps (P104, P105; not cut);
  - the open-loop head's sum of increments (P106).
- Each shrinks the moves.

**The literature:**
- Recursive multi-step forecasts compound their errors. Direct forecasts per horizon do not, but each horizon must be
  trained on its own (Ben Taieb, Bontempi et al. 2012, a review of multi-step strategies).
- The pushforward trick (Brandstetter, Worrall and Welling 2022) cuts the gradient between steps and keeps the training
  on the model's own inputs.
- Scheduled sampling (Bengio et al. 2015) moves training towards the model's own inputs.
- Applied to P106's head: each horizon's loss must train only that horizon's own increment.

**Against the pre-written row** ("no better than P104: C, re-scope"):
- That row assumed a failure would show that open-loop prediction cannot hold the view's shift. P106 does not show
  that: it rebuilt the chain, and its first step reads exactly as P99a's. So the row's premise did not occur.
- **My decision:** one more rung, P107, with its stop written now. If P107's quiet-pair error is not below P104's on both
  seeds (4.3 px), I take C, re-scope, and stop GPU work for the night.

### P107. P106 with the head's chain cut: each horizon's loss trains only its own increment (27 November, launched 22:29; the step back)

- **One change from P106** (`trajectory_detach`):
  - The head's running sum carries no gradient from earlier increments.
  - Its recurrent state is detached between horizons.
  - The slot's encoding joins every horizon's input, so the encoder still learns from every horizon, as the history's
    true frames train the predictor at every step of P103b's rollout.
  - This is the pushforward trick inside the head.
- **Built:** `trajectory_detach` (one new test: horizon 5's loss reaches the output layer once, not five times). GPU
  against float64: median 3.3e-7, none of 76 tensors fail. Smoke run passes. 18,000 steps a seed from 22:29
  (`p107.sh`, `runs/p1070`, `runs/p1071`).
- **Bars, both seeds:** P106's.
- **What it decides:**

  | Reading | Next |
  |---|---|
  | The quiet-pair error not below 4.3 px on both seeds | C, re-scope: first-person forecasting recorded as shown (P103b, P104), the first-person response left to the Go2 stage. GPU work stops for the night; the paper's section on it is drafted |
  | Below 4.3 but above 2.59 | Progress on the measured cause: the head's training length and inputs, by its snapshots, before anything else trains |
  | The quiet pairs pass (at most 2.59) | P106's table: the response next (P95's budget if it fails, the checks and the planning test if it passes) |

### Priorities from 19 November (your direction): dynamic obstacles first, as the Go2 sees them

- **What you said:** on the Go2 the robot is not visible in its own egocentric camera. The aim is a model that learns
  to detect dynamic obstacles, and predict them, self-supervised.
- **Measures:** the obstacle measures are primary: found, error, identity, held 8 steps, and a new obstacle-only
  count (`obstacle_count_right` in `eval.slot_bench`, which leaves out a slot on the agent). The obstacles' forecasts
  likewise. The agent's measures (agent found, the count with the agent, the agent's forecast) are reported beside,
  not as the headline. The bar values are unchanged.
- **A gap to close before the Go2:**
  - The moving-layers rebuild assumes a still camera: whatever did not move is copied from frame s. On an egocentric
    camera everything shifts with the robot's motion, static obstacles included.
  - The bridge is a toy variant where the camera follows the agent and the agent is not drawn. The rebuild must then
    explain ego-motion, and the predictor's action-conditioning becomes how the view shifts with the action:
    capability 1 in its Go2 form.
  - It is to be set out once the obstacles' own motion is learned on the current toy.

## Compute and order

| Phase | Compute |
|---|---|
| P1 | About a day, mostly CPU missions |
| P2 | Development, plus about 240 R7 missions (about 5 h) |
| P3 | About 10 h on the CPU |
| P4 | About 14 h per model on the GPU |
| P4b | About 12 h on the GPU (the 3 x 4 grid), after H-JEPA v2 |
| P5 | Mostly missions; CEM costs scale with candidates times rollout |

- P1 and P2 run in parallel. P3 waits for both, and P4 waits for P3.
- P5 step 1 (command representation) can start any time, since it changes no behaviour.
- Nothing here approaches 3 GPU-days at once. P4's two models are about 28 h.
- **Every training run logs and keeps its weights as it goes** (your rule, 27 November; `training.run_log`, in the slot
  and scene trainers):
  - a resume checkpoint every 1,000 steps;
  - numbered weight snapshots every 2,500 steps (`snapshots/stepNNNNNN.pt`, loadable by every bench);
  - a metrics row every 250 steps with the epoch, windows seen, learning rate, time and every loss term;
  - every 500 steps, the terms on 256 fixed validation windows.

  Before rerunning anything to see it at another length, use a snapshot. The P102 control is the last run made
  because earlier weights were gone.

## Risks

- **Ghost trails could dominate R7.**
  - If the accumulating map makes most R7 failures the same, that is the first harness part to hand over or fix.
  - The minimal functional fix is to decay occupied cells that are seen empty again.
  - The question is whether to fix it in the harness for every arm or let the world model own it. Decide after the R7
    taxonomy.
- **Perception at higher speeds.** Visual odometry and mapping were validated at 0.2 m/s. M3 and the first
  continuous missions check it, and the range shrinks if pose loss rises.
- **Kinematic obstacles in Genesis** may not report contacts or stay deterministic as walls do. The P2 spike settles
  this before anything else is built on it.
- **One policy for every arm.** Once P1 lands, every new run uses the new policy. Static comparisons against the
  frozen baselines rely on M2 and M3.
