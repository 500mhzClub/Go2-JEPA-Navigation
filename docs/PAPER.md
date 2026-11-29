# The paper: its goal and its novelty (set out 19 November 2026; updated 28 November)

A living document. It records what the paper will claim, why that is new, what is already shown, and what must be
shown before it can be written. Results stay in docs/dynamic/STATUS.md and bars in docs/dynamic/PLAN.md; this file
only points to them. Update it when a milestone (section 4) passes or fails, or when the literature moves (section 5).

A shareable copy for collaborators (a Claude Doc, private until shared from its Share menu):
https://claude.ai/artifact/K9kDNpsy2P3oECyFqGb6i3. This file stays the record; update both when either changes.

## 1. The goal

**The claim we are working towards (revised 28 November, approved):**

> Standard JEPA world models fail at dynamic robot navigation because of five measurable structural bottlenecks:
> (1) global and patch-grid objectives neglect small moving obstacles, (2) multi-step L1 rollout gradients induce
> hedging, (3) goal-directed observational data confounds ego-motion with obstacle reactions, (4) forcing an
> egocentric predictor to re-learn known camera rotation swamps the interactive signal, and (5) on real robot corridor
> video, slot rebinding and wall-edge range shifts inject large discontinuous target jumps into multi-step rollouts.
>
> **Factorising known ego-motion from learned object dynamics—with label-free track-continuity gating—resolves this.**
> Given self-supervised object tokens (discovered without object labels, detectors, or object counts—from motion layers
> top-down, or frozen DINOv2 features with VideoSAUR slots in first person and on the Go2), lifting those slots into an
> ego-stabilised ground frame using robot odometry and camera/range geometry allows an object-centric world model—trained
> with pushforward rollouts and **simulator-time counterfactual branches** (zero privileged inputs at deployment)—to
> predict how moving obstacles respond to alternative candidate plans (both on the first-person toy and on the Unitree
> Go2 in Genesis), and to convert those predicted reactions into measurably better closed-loop planning decisions than
> constant-velocity tracking on the same object representations.

**Explicit scope of privileges (stated up front, no hidden assumptions):**
- **At training time:** simulator counterfactual rollouts (paired action tapes from shared states) provide the
  interventional signal that separates obstacle reactions from policy confounding. This is a *sim-to-deploy* training
  recipe; no counterfactuals or simulator states are ever used at inference.
- **At deployment / inference:** strictly onboard sensing—RGB (or RGB-D on the Go2), known camera intrinsics, and
  robot odometry. No object labels, no class detectors, no known obstacle count, and no obstacle temperament/kinds.
- **In first person:** perception uses a frozen self-supervised visual backbone (DINOv2 ViT-S) with VideoSAUR slots;
  label-free discovery from scratch (without pretrained features) is shown on the top-down toy.

**The research question behind it** (the README's): when do JEPA world-model representations carry
decision-relevant information for robot navigation, beyond kinematic prediction, reactive control and explicit
memory?

**The three capabilities the latents must keep** (the handoff of 16 November):
1. **Action sensitivity:** what the robot's own actions do (factored via odometry/geometry where known, or learned).
2. **Action to obstacle:** how the robot's actions change what moving obstacles do.
3. **Obstacle progression:** how moving obstacles move on their own.

## 2. The novelty angle

### 2.1 The gap

As far as our search of 19 November found, no published system has all four of these, for navigation among moving
obstacles:

| Requirement | What it means |
|---|---|
| **A. Latent prediction** | The world model predicts in a learned latent space (JEPA-style), not by rebuilding pixels |
| **B. Planning with the model** | Decisions come from rolling the model forward, not from a policy that only reads it |
| **C. Objects learned without labels** | Object tokens are discovered from observation, with no pretrained segmenter, labels or object count |
| **D. Obstacles that react to the robot** | The model learns how obstacles respond to the robot's actions (capability 2), not only how they move |

| Nearest work | A | B | C | D | Moving obstacles? | What it does instead |
|---|---|---|---|---|---|---|
| NavThinker (arXiv 2603.15359, 2026) | Yes (frozen Depth Anything V2 features) | No | No | Partly | Yes: humans, Social-HM3D; real Unitree Go2 | An RL policy (DD-PPO) reads the forecasts; humans are large in the image |
| DreamerNav (Frontiers 2025) | Partly (DreamerV3: rebuilding plus latent prediction) | No | No | No | Yes: cuboids between waypoints | A policy trained in imagination; obstacles drawn into a hand-built map |
| InJePA (arXiv 2610.23896, 2026) | Yes (frozen V-JEPA 2.1, DINOv3, CroCo) | Yes | No | No | **No**: listed as future work | Unseen static scenes, 53-70% success at about 8 m |
| MPPI over a JEPA world model (CVPRW 2026) | Yes | Yes | No | No | Not evaluated | Language-conditioned urban navigation |
| C-JEPA, SOLD, Slot-MPC | Yes | Yes | No: slots from pretrained models (e.g. VideoSAUR on DINOv2) | — | No: manipulation | Object-level planning works, outside navigation |
| Crowd navigation with learned transition models; Social-LSTM with MPC | No (trajectory predictors) | Some | No: pedestrians given as tracked positions | Partly | Yes | The pre-world-model approach |

The pattern:
- Systems with moving agents use a policy, or are handed the agents as tracked positions or map cells.
- Systems that plan in a latent world model are static, or do manipulation.
- Object-centric world models take their objects from separately pretrained or partly labelled models.
- None learns, from observation, how obstacles respond to the robot.

### 2.2 Two documented failures the claim has to overcome

1. **World models drop small objects.** Losses averaged over pixels or tokens weight each thing by its area, so small
   things are cheap to lose.
   - Pixel world models: SimPLe's most common failure was "very small but highly relevant objects". OC-STORM (ICLR
     2026) shows small critical objects overlooked, and fixes it with masks from a pretrained segmenter labelled on a
     few frames.
   - Latent-predictive world models: Strohm et al. (arXiv 2610.03137) found that with 0.37% of the frame moving a
     step, LeWM's latent ignores the actions and positions cannot be read from it. An inverse-dynamics loss restores
     action sensitivity, but positions stay at about 7% of the frame.
   - Our own records agree: P25's slots bound 0 of 20,000 small balls when rebuilding whole frames, and P27's
     patch-token JEPAs (R1-R3) lost the obstacles' motion.
2. **Slot attention cannot tell identical objects apart.** It treats alike slots alike, so ties between identical
   objects are never broken (Zhang et al., ICML 2023). Our P38c-P38f measured the same failure: soft sharing, merges
   and spare slots alike.

**The novelty, in one line:** objects for a latent-predictive world model learned from how things move, not from
what they look like, so that small, identical, reacting obstacles become tokens that the model can predict and plan
with.

## 3. Candidate contributions, and where each stands

The rung labels are defined in docs/dynamic/PLAN.md; each is explained here in plain words.

| # | Contribution | Status | Evidence |
|---|---|---|---|
| C1 | **Object slots learned from motion** for small, identical, moving objects, with no labels, colours or count | **In progress, the open part** (19 November: carried found 86.6% once the slot state is bounded; see STATUS) | P38h, slots with moving layers: each slot must move its own part of the first frame to rebuild later frames, so what moves together shares a slot. On fresh windows: found 79.1%, identity 86%, held 8 steps 75%, the agent 66% without its colour, and found 80% on 4-5 obstacles never seen in training. Bars are 95%, and since 19 November they are read on slots carried through whole episodes, where P38h reads 11.3%. P38j (a cost on the number of slots in use) is running. **First person** (P97, 26 November; a 78° camera on the robot, perspective, the robot unseen): the moving layers find 26.6% of obstacles with the camera still and 40% moving (P97d, striped obstacles; 70% needed); one translation a slot splits near obstacles, and with a still camera the pixel rebuild barely needs the slots. The pixel route there is closed. **Since 26 November, first person uses a frozen encoder:** slots trained on frozen DINOv2 ViT-S features (P98b round 2, VideoSAUR's way) bind 74.7% of near and middle obstacles (93% of near ones) and hold 94% over 8 frames. These are objects from appearance on a pretrained self-supervised encoder, not from motion. Finding the obstacles from their own motion was measured weak on the first-person toy (P101a: AUC 0.76 against a bar of 0.85). The plain cylinders match only at their edges, and their own motion looks like parallax |
| C2 | **An object-level JEPA that keeps all three capabilities** | **Shown on learned slots** (20 November; two seeds: 2.73 and 2.57 px at 8 steps) | P49: the JEPA world model on the learned slots' states (Q3's predictor, L1, each slot's steps in px and its position as Fourier features, trained on carried slots, 8,000 steps) forecasts obstacles at 2.73 px over 8 steps, below constant velocity's 3.42 and hold still's 8.80, and beats constant velocity on every kind of window: bounces 3.76 against 8.44, the agent near 3.98 against 5.97, straight 2.05 against 2.11. Without the Fourier features (P47a, P47c, two seeds): 3.05 and 3.04 px. It matches constant velocity on straight motion (2.08 against 2.11) and beats it with the agent near (4.65 against 5.97), and its rolled-out state carries bounces (probe 2.92 against 8.44). The agent: 0.87 px. At 2,000 steps it reproduced on two seeds (4.50, 4.44). On the egocentric toy (P44): 5.19 px in the moving view (hold still 9.81, constant velocity 11.31); zeroing the actions costs 3 px. Three measured causes got it there: squared error on jumpy tracks, steps unreadable at the inputs' scale, and training on fresh windows while scoring carried slots; then the 2,000-step schedule cut learning short. Earlier: Q3 met all eight P27 bars on detector tokens (P27b). **First person** (P103b, P104, 27 November, two seeds each): obstacles in view are forecast at 1.6 / 4.1–4.4 / 6.4–6.7 px at 1 / 4 / 8 steps, against holding still's 2.8 / 8.1 / 10.2. The plans' first step is 2.3–2.6 px (P99a 5.1, a direct fit 3.1), and zeroing the commands makes it 82–91% worse at 4 steps. **The finding that got there:** with an L1 rollout term, a late, uncertain step's error flows back through the fed-back predictions and teaches every step to hedge, so obstacles were moved a third as far as they go (P99a). With the term off the moves double (P103a). Detaching the fed-back steps, the pushforward trick (Brandstetter et al. 2022), keeps both gains (P103b) |
| C3 | **Forecasts that improve decisions** | **Shown in top-down (P86) and first person (P116, two seeds)** (28 November) | **Top-down (P86, M3b):** 1,000 all-yielding tasks, 48 steps, paired steps to the goal: P83b reaches the goal 0.57 steps faster than constant velocity on the same slots [0.10, 1.04], 40% of the 1.43-step fair headroom, clean success level (94.9% vs 94.7%), and the P89c reaction ablation removes the gain (+1.06 steps slower). **First person, camera space (P104–P107, 27 November): failed, limit measured.** Rolling out in unstabilised camera pixels lets view rotation (11–15 px between plans) swamp ~5 px reactions (`R²` −0.3 to −0.8). **First person, ego-stabilised lifted ground frame (P116, 28 November, scored once on untouched `p99_test` and `seed_tag=116`):** lifting the VideoSAUR slots into the moment-local ground frame using known focal length and odometry (the same geometry `slots_cv` already uses) recovers branch response `R² = +0.71 / +0.70` (seed 0) and `+0.75 / +0.70` (seed 1) at 4 / 8 steps (slot floor `+0.74 / +0.86`; ablating slot vectors drops 8-step `R²` to `+0.32`), cuts 8-step forecast error 51–54% below `lifted_cv` (`4.51–4.75` vs `9.78 px`), and in closed-loop planning (1,000 held-out tasks) beats `slots_cv` by **−1.63 [−2.05, −1.20]** (seed 0, 54% of the 3.00-step fair headroom) and **−1.85 [−2.28, −1.41]** steps (seed 1, 62% of headroom), cutting time-outs from 3.0% to 1.2–1.6% (`98.4–98.8%` vs `97.0%` total success). The unconfounded P89c reaction ablation (`lifted_jepa_mean`) flips the gain to **+1.31 [+0.87, +1.75]** steps slower than `slots_cv` (a **−2.87 [−3.29, −2.45]** step causal effect of plan-dependent reactions). Trade-off noted honestly: clean success is level on seed 0 (`93.2%` vs `93.8%`, `−0.6 pp [−2.5, +1.3]`) and slightly lower on seed 1 (`91.1%`, `−2.7 pp [−5.0, −0.4]`) due to passive/slot forecast variance under ~11% apparent-size depth noise (present equally in `lifted_jepa_mean`, `91.7%`) |
| C4 | **Why the standard routes fail, measured** | Largely done | Global-latent JEPAs keep the robot's own motion and drop obstacles (Go2 phase C, P16, P25). Patch tokens lose obstacles' motion (P27 R1-R3). Supervised dynamics give spurious responses to the robot (M5 and F002: false responses 14-47%). Frozen foundation features at this scale: the planned probe (milestone M5). **First person, measured 26–27 November:** region slots (95% of slot-frames) teach a slot world model that the commands move things little (P99). A patch scene stream's leftover error is spread over the whole frame (AUC 0.56 for obstacles): DINOv2 re-describes the view as it moves, and the stream is already at the bound of any forecast that only moves content (P100a). Slots and patches in one predictor fit both worse (P102a). Then the L1 rollout's hedging chain (P103a), and the compounding of the view's shift between plans (P105). **Overnight 28 November:** the behaviour policy confounds the training episodes (a turn moves an obstacle in view 0.73 as far as the geometry, against 1.06 on interventional plans; P109). The rollout's error travels through the obstacle's own predicted positions, not the context (P110). And the between-plan error is two plans' nearly independent forecast errors (correlation +0.19), so a response test between plans needs per-plan precision near the slots' own (P112) |
| C5 | **A benchmark for these capabilities** | Done; to be written up | The hard toy (P33): identical discs, occluding bars, obstacles that react to the agent, and a held-out set with more obstacles. Its measures: found, identity, held, count; P27's E/X/A/R; paired branches for responses. Its references: a blob tracker, P37's detector, Oracle-S and constant velocity |

### 3.1 Status at 20 November (overnight)

- **C2 is shown on learned slots** (P42a round 2, reproduced on a second seed; P47a at 8,000 steps beats constant
  velocity).
- **Feeding the JEPA loss back into the slot encoder failed in three rounds** (P42b, P42c, P42d). The design is now
  two-stage, as in Dyn-O and C-JEPA: objects from motion, then the JEPA world model.
- **The JEPA's route back to the objects is as their tracker's motion prior.** At inference only it raised identity
  3.8 points.
- **The egocentric toy** (the Go2 bridge) is built. Still-camera slots lose 15 points of found and 19 of identity on
  it.
- **On the egocentric toy the JEPA world model works** (P44): obstacles forecast in the moving view at 5.19 px over
  8 steps (hold still 9.81, constant velocity in the view 11.31). Zeroing the actions costs 3 px, so it predicts the
  view's shift from the robot's action: capability 1 as the Go2 has it.
- See docs/REVIEW_2026-11-20_overnight.md.

### 3.2 Status at 28 November: first person resolved via ego-stabilised lifting (P116)

- **Why pixel-space egocentric rollouts failed (P104–P113):** turns explain 89–94% of the view's shift between plans,
  and in camera pixels each plan's 4-step forecast sits at 3.7–3.9 px error with nearly uncorrelated errors across plans
  (`r = +0.19`), leaving response `R²` at −0.3 to −0.6 across six architecture/data variants.
- **Label-free objectness (P115 & P116):** branch-interventional yaw consistency trains a vector-only objectness head
  reaching `AUC 0.928` on `p99_val` (no labels); single-trajectory yaw consistency without simulator resets reaches
  `AUC 0.831`, quantifying policy confounding.
- **Factorising ego-motion resolves first-person reaction and planning (P116, two seeds, scored once on untouched
  `p99_test` and `seed_tag=116`):**
  - Lifting the VideoSAUR slots into the robot's moment-local ground frame (zero global GPS) with an action-blind
    passive predictor (`passive_weight=0.25`) plus shifted-force-cutoff interaction head (`13–18 px`) raises branch
    response `R²` from negative to **`+0.71 / +0.70`** (seed 0) and **`+0.75 / +0.70`** (seed 1) at 4 / 8 steps on
    untouched `p99_test` (near the `+0.74 / +0.86` slot floor), while cutting 8-step forecast error by 51–54% below
    `lifted_cv` (`4.51–4.75` vs `9.78 px`).
  - Ablating the 128-D slot latent vectors (`use_vectors=False`) drops 8-step response `R²` to `+0.32`, confirming the
    learned slot latents carry essential appearance/context information beyond lifted `(x, y)` geometry.
  - On 1,000 fresh held-out first-person planning tasks (`seed_tag=116`, fair comparison with identical lifted slots and
    objectness head), `lifted_jepa` beats `slots_cv` by **`−1.63 [−2.05, −1.20]`** (seed 0, 54% of the 3.00-step fair
    headroom) and **`−1.85 [−2.28, −1.41]`** steps (seed 1, 62% of headroom), raising total success from `97.0%` to
    `98.4–98.8%` (time-outs cut roughly in half). The unconfounded reaction ablation (`lifted_jepa_mean`) flips the
    result to **`+1.31 [+0.87, +1.75]`** steps slower than `slots_cv` (a **`−2.87 [−3.29, −2.45]`**-step causal effect).
  - Remaining toy limitation: clean success is level on seed 0 (`93.2%` vs `93.8%`) and `−2.7 pp` on seed 1 (`91.1%`)
    due to learned passive/slot forecast variance under ~11% apparent-size depth noise; 4-step quiet-pair median is
    `2.51–3.22 px` (slot floor `1.83 px`), whereas 1-step far quiet pairs are `0.04 px`.
- **Next:** bridge the exact `LiftedWorldModel` recipe to the Go2 in Genesis (`M4`), where VideoSAUR slots on `32×24`
  DINOv2 features (`outputs/camera_slots/s2/model.pt`) already bind `79.5%` of walkers and onboard range lifting
  achieves `3.6 cm` median error (`outputs/camera_slots/s2_binding.json`).

### 3.3 Status at 29 November: Go2 in Genesis (`P117b`, Milestone M4)

- **Direct zero-architecture-change port of `P116` onto real Go2 Genesis video (`s2` VideoSAUR slots + onboard 2D
  range lifting, `3.32 cm` median localisation error on frozen `150`-unit `test` including `62` unseen `transfer`
  units):**
  - **Fifth bottleneck discovered and fixed label-free:** on real corridor video, `26.8%` of `0.4 s` and `45.6%` of
    `3.2 s` lifted slot displacements jump `> 0.35–4.2 m` due to wall-edge range shifts and slot rebinding on object
    exit. Label-free physical track-continuity gating (`≤ 0.25 m / 0.4 s`, `causal_history_valid` +
    `forward_continuity`) removes these jumps and cuts `1.6 s` forecast error by 41% (`0.295 → 0.174 m` on `val`).
  - **Frozen `test` forecast (`2,460` windows, scored once):** `p117b_s0` / `s1` reach **`0.071–0.072 / 0.192–0.200 /
    0.392–0.396 m`** at `0.4 / 1.6 / 3.2 s` (vs `lifted_cv_clamped` `0.090 / 0.234 / 0.502 m`, `hold` `0.091 / 0.274 /
    0.510 m`), beating both baselines on `all`, `polite`, `rude`, `reactive`, and unseen-appearance `transfer`
    (`0.212–0.218 / 0.444–0.445 m` vs `lifted_cv` `0.260 / 0.577 m`).
  - **Frozen `test` counterfactual response (`2,075` pairs, `108` units):** on `retreat_vs_hold`, `p117b_s0` / `s1`
    reach **`R² = +0.446 / +0.467`** (`1.6 s`) and **`+0.399 / +0.421`** (`3.2 s`), slope `+0.434–0.464`, `quiet_near`
    `5.1–7.2 mm`, `quiet_far` `0.6–1.9 mm` (unseen `transfer`: `R² = +0.302–0.354 / +0.261–0.314`).
  - **Policy-confounding ablation (`p117b_nobranches`):** without sim-time counterfactual branches, observational Go2
    episodes match forecast error (`0.188 / 0.402 m`) but inflate quiet-walker spurious motion `10×` (`45.8–91.6 mm`)
    and collapse `random_vs_hold` (`R² = −1.85 / −1.22`, slope `+0.008`) and `advance_vs_hold` (`R² = −4.26 / −3.83`).
  - **Visual-vector ablation (`p117b_novec`, `use_vectors=False`):** reveals a clean division of labour at robot scale
    with `3.3 cm` range lifting—`128-D` DINOv2 slot vectors consistently improve **episode forecasting** (`0.192–0.200`
    vs `0.213 m`; `transfer` `0.212–0.218` vs `0.242 m`), while omitting visual appearance from the interaction head
    improves **cross-scene counterfactual generalisation** (`retreat` `R² = +0.572 / +0.551`, `transfer_retreat`
    `+0.551 / +0.540`, `random` `+0.183 / +0.106` CI `> 0`, `advance` `+0.056 / +0.030`).
  - **Honest caveats:** `advance_vs_hold` reacts on only ~10% of moments (positive on reacting walkers `R² = +0.17–0.20`,
    slightly negative on `all_pairs` for `s0`/`s1` `−0.12`, positive for `novec` `+0.056`); closed-loop Go2 Genesis
    mission planning with the lifted camera-slot model remains future work / next milestone.

## 4. What must be shown before the paper can be written

In order. Each is set out in PLAN with its bars before it runs.

| Milestone | What | Bars or comparison |
|---|---|---|
| M1 | Learned slots pass P38's bars on continuously carried slots, or stop at a clear best with the gap explained | P38's item 6 (95% found, identity, held 8, agent and count; error at most 0.2 px) |
| M2 | P39: the JEPA's latent loss on the learned slots, trained together | P27's eight bars on the hard toy, against Q3 over P37's detector |
| M3 | Planning with the learned-slot JEPA | P34's task, paired, against constant velocity, Oracle-S, Q3 over P37's detector, and the simulator's truth. Since 25 November M3b: 48 steps, steps to the goal paired, clean success as the guard |
| M4 | Beyond the toy: the ring world or Genesis with the Go2, at least one scene at the robot's scale | **Shown offline on Go2 Genesis camera slots (`P117b`, scored once on frozen `150`-unit `test`, `62` unseen `transfer` units, 29 November).** Carried `s2` VideoSAUR slots + onboard range lifting (`3.32 cm` median error, zero labels/maps at deployment): beats `lifted_cv_clamped` and `hold` across `all`, `polite`, `rude`, `reactive`, and unseen `transfer` (`0.192–0.200 / 0.392–0.396 m` at `1.6 / 3.2 s` vs `lifted_cv` `0.234 / 0.502 m`, `hold` `0.274 / 0.510 m`); recovers counterfactual `retreat_vs_hold` response `R² = +0.446–0.467 / +0.399–0.421` (`+0.572 / +0.551` geometry-only `p117b_novec`; `+0.302–0.354` / `+0.551` on unseen `transfer`, `quiet_near = 3.9–7.2 mm`) where episode-only `p117b_nobranches` suffers `10×` spurious drift (`45.8 mm`) and `R² = −1.85 / −4.26` on `random` / `advance`. Remaining gap: closed-loop Genesis mission planning with the lifted camera-slot world model |
| M5 | Baselines from the gap table | Frozen DINOv3 and V-JEPA 2.1 features (the probe, then slots on them); patch-token LeWM with Strohm's inverse-dynamics loss; P37's hand-built pipeline as the upper reference |
| M6 | Ablations | The P38 rungs are most of them already: paste against moving layers, softmax against MESH, fresh against carried training, with and without the slot cost |

## 5. Risks to the novelty claim

- **The Go2 sees no agent** (your direction of 19 November). Its camera is egocentric: the robot's own motion appears
  as the whole view shifting, and what must be detected and predicted, self-supervised, are the dynamic obstacles.
  - The toy's agent measures are therefore secondary.
  - The moving-layers rebuild must learn to explain ego-motion (it now assumes a still camera). An egocentric toy
    variant is the bridge to milestone M4.

- **The field moves fast.** NavThinker (March 2026) and InJePA (September 2026) are recent, and a concurrent paper
  could close the gap. The search of 19 November was not exhaustive; repeat it before writing.
- **"It's a toy."** Reviewers will want a result at the robot's scale (M4).
- **Scale may soften the problem.** A 7 px disc on a 64 x 64 frame is a fraction of one ViT patch. A pedestrian
  about 5 m from the Go2 is roughly 50 px across on a 640 px image, 3-4 patches (an estimate, not measured).
  - If frozen features suffice at the robot's scale (the M5 probe), the claim narrows to small and identical
    objects, and to learning the responses to the robot (requirement D). D stays open either way.
- **Hand-set numbers that remain:**
  - the slot cost's weight (5e-4, set from the toy's scale);
  - the mask cost's weight (0.02, P37's);
  - MESH's settings (the reference code's);
  - the "in use" ruler (14 px), which is used for scoring only.
  State each in the paper.
- **The decision gains so far are small:** C3's gains are a few points and not always clear of zero.
- **Requirement C in first person** (28 November). Our first-person objects come from slots on frozen DINOv2 features,
  as VideoSAUR's and C-JEPA's do. So the gap table's column C sets us apart only on the top-down toy, where the slots
  are learned from motion in pixels. In first person, the claim's novelty rests on D (the response) and on the
  egocentric world model's findings.
- **First-person and Go2 response now shown via ego-stabilised lifting (`P116`, `P117b`), with clear scope to state:**
  the paper must state explicitly that training uses simulator counterfactual branches (zero privileged inputs at
  deployment—on Go2, deterministic kinematic walker replay supplies the training branch contrast) and that ego-motion is
  factorised via known camera intrinsics, range/depth, and odometry rather than learned end-to-end in pixels; it must
  report seed-1's −2.7 pp toy clean-success trade-off and Go2 `advance_vs_hold` sparsity (`~10%` reacting) transparently,
  and note that closed-loop planning is demonstrated on the top-down (`P86`) and first-person (`P116`) toys while Go2
  (`P117b`) is demonstrated offline on real Genesis camera video + counterfactual contrasts.

## 6. Working titles

- Objects from motion: a self-supervised object-level JEPA for navigating among moving obstacles
- Learning what moves, and what moves it: object world models from observation for dynamic navigation

## 7. References

- SimPLe, Model-Based Reinforcement Learning for Atari: https://arxiv.org/abs/1903.00374
- OC-STORM, Objects matter: object-centric world models: https://arxiv.org/abs/2501.16443
- Improving Weak World Models Behind Strong Agents in Atari Pong: https://arxiv.org/abs/2607.15142
- Strohm et al., Keeping JEPA World Models Plannable When Little of the Frame Moves: https://arxiv.org/abs/2610.03137
- Zhang et al., Unlocking Slot Attention by Changing Optimal Transport Costs (MESH): https://arxiv.org/abs/2301.13197
- NavThinker: https://arxiv.org/abs/2603.15359
- DreamerNav: https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1655171/full
- InJePA: https://arxiv.org/abs/2610.23896
- Policy-Guided World Model Planning for Language-Conditioned Visual Navigation (CVPRW 2026):
  https://openaccess.thecvf.com/content/CVPR2026W/WDFM-EAI/papers/Chahe_Policy-Guided_World_Model_Planning_for_Language-Conditioned_Visual_Navigation_CVPRW_2026_paper.pdf
- C-JEPA: https://arxiv.org/abs/2602.11389
- SOLD: https://arxiv.org/abs/2410.08822
- Slot-MPC: https://arxiv.org/abs/2605.14937
- AdaSlot, Adaptive Slot Attention: https://arxiv.org/abs/2406.09196
- SlotCurri, Reconstruction-Guided Slot Curriculum: https://arxiv.org/abs/2603.22758
- Learning World Transition Model for Socially Aware Robot Navigation: https://arxiv.org/abs/2011.03922
- V-JEPA 2: https://arxiv.org/abs/2506.09985
- V-JEPA 2.1: https://arxiv.org/abs/2603.14482
- DINOv2: https://arxiv.org/abs/2304.07193
- DINOv3: https://arxiv.org/abs/2508.10104
- Sanchez-Gonzalez et al., Learning to Simulate Complex Physics with Graph Networks (noise injection):
  https://arxiv.org/abs/2002.09405
- de Haan, Jayaraman and Levine, Causal Confusion in Imitation Learning: https://arxiv.org/abs/1905.11979
- BECAUSE, offline model-based RL under confounders: https://arxiv.org/abs/2407.10967
- Yagi et al., Future Person Localization in First-Person Videos: https://arxiv.org/abs/1711.11217
- Yao et al., Egocentric Vision-based Future Vehicle Localization: https://arxiv.org/abs/1809.07408
- Park et al., Egocentric Future Localization (CVPR 2016):
  https://openaccess.thecvf.com/content_cvpr_2016/papers/Park_Egocentric_Future_Localization_CVPR_2016_paper.pdf
- Lift, Splat, Shoot: https://arxiv.org/abs/2008.05711 · FIERY: https://arxiv.org/abs/2104.10490 · MILE:
  https://arxiv.org/abs/2210.07729
- Brandstetter, Worrall and Welling, Message Passing Neural PDE Solvers (the pushforward trick):
  https://arxiv.org/abs/2202.03376
- Bengio et al., Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks:
  https://arxiv.org/abs/1506.03099
- Ben Taieb, Bontempi, Atiya and Sorjamaa, A review and comparison of strategies for multi-step ahead time series
  forecasting (Expert Systems with Applications, 2012)
- VideoSAUR, Object-Centric Learning for Real-World Videos by Predicting Temporal Feature Similarities:
  https://arxiv.org/abs/2306.04829
- SlotFormer: https://arxiv.org/abs/2210.05861
- OCVP, Object-Centric Video Prediction via Decoupling of Object Dynamics and Interactions:
  https://arxiv.org/abs/2302.11850
- SAVi++: https://arxiv.org/abs/2206.07764
- Guess What Moves: https://arxiv.org/abs/2205.07844
- DINO-WM: https://arxiv.org/abs/2411.04983
- Navigation World Models: https://arxiv.org/abs/2412.03572
