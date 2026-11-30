# The paper: its goal and its novelty (set out 19 November 2026; updated 28 November)

A living document. It records what the paper will claim, why that is new, what is already shown, and what must be
shown before it can be written. Results stay in docs/dynamic/STATUS.md and bars in docs/dynamic/PLAN.md; this file
only points to them. Update it when a milestone (section 4) passes or fails, or when the literature moves (section 5).

A shareable copy for collaborators (a Claude Doc, private until shared from its Share menu):
https://claude.ai/artifact/K9kDNpsy2P3oECyFqGb6i3. This file stays the record; update both when either changes.

## 1. The goal

**The thesis we are working towards (tightened 29 November — framed around prospective counterfactual fidelity in egocentric world models, with interactive navigation as the experimental domain):**

> We investigate the representational and training requirements for prospective counterfactual prediction in egocentric
> interactive environments. Through a systematic analysis of five empirically identified failure mechanisms in our
> evaluated architectures—(1) small-object erasure despite discriminative frozen backbones, (2) slot track
> discontinuity on simulated corridor observations, (3) camera-rotation swamping in pixel-space rollouts, (4)
> observational policy confounding, and (5) multi-step L1 rollout hedging—we develop a geometrically grounded
> object-centric world model with selective visual conditioning and matched simulator counterfactual supervision that
> mitigates these failures. We demonstrate that candidate-dependent obstacle responses contribute directly to planning
> utility through controlled, identical-weight interventions (`P89c`), and evaluate the resulting benefits and
> limitations across first-person and simulated quadrupedal navigation (Unitree Go2 in Genesis).

**Five-question manuscript structure (figures organised by scientific question, not chronologically):**
- **Q1 (`M5` / `P98a` foundation encoder probes):** *Is the necessary information available?* Frozen patch encoders reach `0.984–0.994` unseen-appearance walker AUROC on simulated Go2 frames.
- **Q2 (Five failure mechanisms):** *Does predictive learning preserve it?* Representation erasure (`P4b`–`P4f`), track discontinuity (`P117b`), camera-rotation swamping (`P104`–`P113`), policy confounding (`P109`, `P117b_nobranches`), and L1 rollout hedging (`P99a`–`P103b`).
- **Q3 (`P116`–`P118`):** *Can the model recover action-dependent responses?* Positive counterfactual response `R²` across first-person (`+0.71–0.75`) and simulated Go2 (`+0.568–0.588`, unseen appearances `+0.514–0.520`).
- **Q4 (`P118`–`P119`):** *Which information supports transferable interactions?* Selective visual conditioning (`hybrid`) and controlled single-environment range-noise study (`0% → 5% → 10% → 20%`).
- **Q5 (`P89c`, `P118` Decision Bank, `P120` full-physics Genesis):** *Does this information improve decisions?* Controlled planning gains from candidate-dependent reactions and honest mixed closed-loop trade-offs.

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

## 2. The novelty angle (historical lab record; see `MANUSCRIPT_DRAFT.md` for current paper framing)

### 2.1 The gap

> **Framing note (updated 30 November):** The four-column table below records the original 19 November project roadmap. As measured in `C1` below, *label-free discovery from motion without pretrained features* (column C) was achieved on the top-down toy (`P38h`), whereas first-person and simulated Go2 experiments use frozen self-supervised encoders (`DINOv2` + `VideoSAUR`, or depth/range lifting). The manuscript (`paper_bundle/MANUSCRIPT_DRAFT.md`) therefore frames the core novelty around **prospective counterfactual fidelity under action-coupled moving obstacles**: five empirically isolated failure modes, matched simulator branch supervision vs observational policy confounding, selective visual conditioning (`Hybrid`), and calibrated Decision Bank vs closed-loop planning trade-offs.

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
| Counterfactual World Models (Balestriero, LeCun & Varaku, arXiv 2611.24778, Nov 2026) | Yes (frozen ViTs + JEPA WM) | Yes (hindsight / residual replanning) | No (scene latent) | No (additive exogenous disturbance) | Rendered physical sims & underwater vehicle | *Retrospective* residual reuse ($\hat y_{\text{CF}}(a') = y(a)+\mu(z,a')-\mu(z,a)$) after observing factual outcome; proves observational factual accuracy cannot identify counterfactuals, and notes failure under action-dependent disturbances/contacts—complementary to our *prospective* branch-trained reactive-agent planning |
| Content–Geometry Tradeoff (Ren, Wang, Hoang, Kuang & LeCun, NYU/AMI Labs, 2026) | Yes (JEPA latent maps + Slow SVReg) | Yes (latent goal-reaching) | No (scene latent) | No | Visual navigation & object manipulation | Studies smooth *latent-manifold* geometry vs persistent object content via SVReg; complements our small-object erasure diagnosis (`M5` shows frozen backbones already carry `0.984–0.994` AUROC walker signal) whereas our geometry is calibrated metric ground-plane lifting for physical interactions |
| AdaJEPA (Wang, Bounou, LeCun & Ren, arXiv 2606.32026, June 2026) | Yes (JEPA WM) | Yes (online TTA + MPC) | No | No | Visual goal-reaching under shift | Lightweight self-supervised test-time adaptation on executed transitions; complementary future direction for adapting interaction heads online |
| Adapt for Planning, Not Just Prediction / OpTTA (Mete, Kalathil & Kumar, arXiv 2610.35636, Oct 2026) | Yes (JEPA WM) | Yes (optimistic TTA + MPC) | No | No | Shifted visual control benchmarks | Shows prediction-only adaptation diverges from planning utility and adds an optimistic planning-cost term; aligns with our prediction-vs-planning gap and motivates a safety question on reactive pedestrians (avoiding unsafe optimism) |
| Social-WM (arXiv 2609.40177, Sept 2026) | Yes (frozen DINOv2 + latent WM) | Yes (candidate trajectory scoring) | No (scene latent) | No | Yes: humans, Social-HM3D / Social-MP3D | Models nominal vs realisable *robot* action discrepancy via inverse dynamics for safety scoring (`21.7%` collision); does not predict counterfactual pedestrian responses to candidate plans |
| FactorWorld (arXiv 2611.32228, Nov 2026) | Yes (disentangled visual WM) | Yes (semantic-routed MPC) | No (ego/exo scene factors) | No (exogenous) | MiniGrid, MetaDrive, CARLA, Push-T | Uses paired counterfactuals to separate ego from *exogenous* (non-reactive) background dynamics, not coupled reactive agents responding to robot plans |
| Look Back (arXiv 2611.29259, Nov 2026) | Model-based counterfactual RL | No (policy gradient) | No | Partly | Stochastic RL benchmarks | Retrospective counterfactual return baseline (`REINFORCE Look Back`) conditioned on observed trajectories with fixed noise; not an online forward MPC planner |
| NavThinker (arXiv 2603.15359, 2026) | Yes (frozen Depth Anything V2 features) | No | No | Partly | Yes: humans, Social-HM3D; real Unitree Go2 | An RL policy (DD-PPO) reads the forecasts; humans are large in the image |
| DreamerNav (Frontiers 2025) | Partly (DreamerV3: rebuilding plus latent prediction) | No | No | No | Yes: cuboids between waypoints | A policy trained in imagination; obstacles drawn into a hand-built map |
| InJePA (arXiv 2610.23896, 2026) | Yes (frozen V-JEPA 2.1, DINOv3, CroCo) | Yes | No | No | **No**: listed as future work | Unseen static scenes, 53-70% success at about 8 m |
| MPPI over a JEPA world model (CVPRW 2026) | Yes | Yes | No | No | Not evaluated | Language-conditioned urban navigation |
| C-JEPA, SOLD, Slot-MPC | Yes | Yes | No: slots from pretrained models (e.g. VideoSAUR on DINOv2) | — | No: manipulation | Object-level planning works, outside navigation |
| SICNav-Diffusion (IEEE RA-L 2025); TrafficBots (ICRA 2023); Social WM (ICRA 2021) | No (trajectory predictors) | Yes (bilevel MPC / closed-loop) | No: pedestrians given as tracked coordinates | Partly | Yes (incl. physical robot in SICNav) | Interactive trajectory prediction and MPC over pre-tracked agent coordinates rather than self-supervised visual object tokens |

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
| C3 | **Forecasts that improve decisions** | **Shown in top-down (P86) and first person (P116, two seeds)** (28 November) | **Top-down (P86, M3b):** 1,000 all-yielding tasks, 48 steps, paired steps to the goal: P83b reaches the goal 0.57 steps faster than constant velocity on the same slots [0.10, 1.04], 40% of the 1.43-step fair headroom, clean success level (94.9% vs 94.7%), and the P89c reaction ablation removes the gain (+1.06 steps slower). **First person, camera space (P104–P107, 27 November): failed, limit measured.** Rolling out in unstabilised camera pixels lets view rotation (11–15 px between plans) swamp ~5 px reactions (`R²` −0.3 to −0.8). **First person, ego-stabilised lifted ground frame (P116, 28 November, scored once on untouched `p99_test` and `seed_tag=116`):** lifting the VideoSAUR slots into the moment-local ground frame using known focal length and odometry (the same geometry `slots_cv` already uses) recovers branch response `R² = +0.71 / +0.70` (seed 0) and `+0.75 / +0.70` (seed 1) at 4 / 8 steps (slot floor `+0.74 / +0.86`; ablating slot vectors drops 8-step `R²` to `+0.32`), cuts 8-step forecast error 51–54% below `lifted_cv` (`4.51–4.75` vs `9.78 px`), and in closed-loop planning (1,000 held-out tasks) beats `slots_cv` by **−1.63 [−2.05, −1.20]** (seed 0, 54% of the 3.00-step fair headroom) and **−1.85 [−2.28, −1.41]** steps (seed 1, 62% of headroom), cutting time-outs from 3.0% to 1.2–1.6% (`98.4–98.8%` vs `97.0%` total success). The controlled identical-weight P89c reaction ablation (`lifted_jepa_mean`) flips the gain to **+1.31 [+0.87, +1.75]** steps slower than `slots_cv` (a **−2.87 [−3.29, −2.45]** step difference from candidate-dependent reactions). Trade-off noted honestly: clean success is level on seed 0 (`93.2%` vs `93.8%`, `−0.6 pp [−2.5, +1.3]`) and slightly lower on seed 1 (`91.1%`, `−2.7 pp [−5.0, −0.4]`) due to passive/slot forecast variance under ~11% apparent-size depth noise (present equally in `lifted_jepa_mean`, `91.7%`) |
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
    `98.4–98.8%` (time-outs cut roughly in half). The controlled identical-weight reaction ablation (`lifted_jepa_mean`) flips the
    result to **`+1.31 [+0.87, +1.75]`** steps slower than `slots_cv` (a **`−2.87 [−3.29, −2.45]`**-step difference from candidate-dependent reactions).
  - Remaining toy limitation: clean success is level on seed 0 (`93.2%` vs `93.8%`) and `−2.7 pp` on seed 1 (`91.1%`)
    due to learned passive/slot forecast variance under ~11% apparent-size depth noise; 4-step quiet-pair median is
    `2.51–3.22 px` (slot floor `1.83 px`), whereas 1-step far quiet pairs are `0.04 px`.
- **Next:** bridge the exact `LiftedWorldModel` recipe to the Go2 in Genesis (`M4`), where VideoSAUR slots on `32×24`
  DINOv2 features (`outputs/camera_slots/s2/model.pt`) already bind `79.5%` of walkers and onboard range lifting
  achieves `3.6 cm` median error (`outputs/camera_slots/s2_binding.json`).

### 3.3 Status at 29 November: Go2 in Genesis (`P117b`, Milestone M4)

- **Direct zero-architecture-change port of `P116` onto simulated onboard Go2 observations in Genesis (`s2` VideoSAUR slots + onboard 2D
  range lifting, `3.32 cm` median localisation error on frozen `150`-unit `test` including `62` unseen `transfer`
  units):**
  - **Fifth bottleneck discovered and fixed label-free:** on simulated corridor observations, `26.8%` of `0.4 s` and `45.6%` of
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
    with `3.3 cm` range lifting—`128-D` DINOv2 slot vectors consistently improve **episode forecasting** across moving
    subsets (`0.192–0.200` vs `0.213 m`; `transfer` `0.212–0.218` vs `0.241 m`), while omitting visual appearance from
    the interaction head improves **cross-scene counterfactual generalisation** (`retreat` `R² = +0.572 / +0.551`,
    `transfer_retreat` `+0.551 / +0.540`, `random` `+0.183 / +0.106` CI `> 0`, `advance` `+0.056 / +0.030`).
  - **Hybrid architectural decoupling (`P118` Part 1, `interaction_geom_only=True`, two seeds on the fixed held-out
    `test` split reused for follow-up):** keeping `128-D` visual slot latents in `OwnHistoryPredictor` while routing an
    appearance-invariant `64-D` geometry-only temporal encoder into the interaction head achieves both simultaneously:
    forecasting `0.072 / 0.192–0.202 / 0.402–0.412 m` (`transfer` `0.218–0.228 / 0.451–0.464 m`) and counterfactual
    `retreat_vs_hold` `R² = +0.568 / +0.588` (`1.6 s`), `+0.530 / +0.537` (`3.2 s`), unseen `transfer` `+0.514–0.520`
    (`+20` points over visual interaction), `random_vs_hold` `+0.171 / +0.181` (CIs wholly `> 0`), and positive
    `advance_vs_hold` (`+0.029–0.056`).
  - **External Go2 planning validation without weight updates (`P118` Part 2, `SO(2)` bearing-aligned inference,
    geometry-only `p117b_novec` / `s1`):**
    - On the `2,237`-moment Go2 Decision Bank (`6.4 s` horizon, frozen rule, zero wall-map neural inputs), both seeds
      improve directionally over `ring_velocity` (`48.04 s` regret, `14.3%` contact, `312` misses), with seed 1
      statistically significant (`40.88 s`, `−7.47 s [−11.15, −3.97]` paired excluding wall-clipped moments, `11.3%` contact, `246` misses, AUC `0.829` vs
      `0.826`, beating `ring_velocity` on `8/8` sources). Candidate-averaged reaction ablation (`lifted` vs identical-weight
      `lifted_mean`) hurts both seeds with mission-clustered 95% CIs wholly away from zero: **`−3.76 s [−6.19, −1.36]`**
      (`−2.15 pp`) on seed 0 and **`−5.61 s [−8.28, −3.05]`** (`−2.32 pp`) on seed 1.
    - Across `28` closed-loop kinematic mission arms (`1,960` missions), both seeds cut total walker contacts over `280`
      missions (`17 → 13–14`) while trading `+7–13` extra timeouts (`24 → 31–37`, mirroring in-domain wall-map `M5`'s
      `40.75` timeouts). On `rude4`, enabling reactions monotonically increases round trips on both seeds (`s0`:
      `13 → 14 → 16`; `s1`: `11 → 14 → 20`, with `lifted_s1` achieving `20/40` RT and `2` walker contacts vs
      `ring_velocity` `18; 7; 15` and `M5` `16.75; 0.5; 22.75`), while showing honest seed- and environment-dependence
      across `polite12` / `reactive12` / `rude12`.
  - **Single-environment sensing-regime crossover (`P119`, full two-seed `24`-run matrix at `σ ∈ {0%, 5%, 10%, 20%}`
    radial range noise, scored on both fixed `test` and strictly untouched `197`-unit `confirm` in `P121`):** directly
    confirms inside one Go2 environment on **both seeds independently** that metric geometric accuracy drives the
    appearance-conditioning crossover. On `test`, two-seed `novec − full` on `retreat 1.6 s` `R²` shifts monotonically
    `+0.116 → +0.070 → +0.007 → −0.013` (`20%`: `full +0.519/+0.523` vs `novec +0.513/+0.502`); on strictly untouched
    `confirm`, it shifts even more sharply **`+0.092 → +0.061 → +0.005 → −0.038`** (`20%`: `full +0.640/+0.637` vs
    `novec +0.606/+0.593`, and `full` also overtakes `novec` at `3.2 s`: `+0.520` vs `+0.507`), while `full`'s `0.4 s`
    denoising gain grows `4.1×` (`4.5 → 18.5 mm` on `confirm`). Clean-input (`0%`) evaluation of noise-trained checkpoints
    (`p119_controls.json`) decomposes the `20%` crossover (`novec − full = −0.043 [−0.088, −0.004]` on untouched `confirm`)
    into training-time noise regularisation of `full`'s visual interaction head (`+0.551 → +0.634` even on clean inputs)
    plus `2–3×` stronger inference-time denoising under `20%` range noise—while confirming that noise regularisation never
    fixes `full`'s OOD action-branch failure (`random 1.6 s` stays `+0.111` vs `+0.274` `hybrid` / `+0.291` `novec`). Across
    `0%–10%` noise, `hybrid` matches `full`'s short-horizon forecasting while retaining `novec`'s response generalisation.
  - **Strictly untouched `197`-unit confirmatory split (`P121`, `confirm`, `159,376` frames, `1,682` branch moments
    across `161` units, `3.34 cm` localisation error):** scoring all `25` frozen `P117b`/`P118`/`P119` checkpoints once
    on zero-overlap `lewm_val` units reproduces every `P117b`, `P118`, and `P119` claim cleanly, eliminating the
    fixed-test-set reuse asterisk.
  - **Direct empirical benchmark of Balestriero, LeCun & Varaku (`2611.24778`) Residual Reuse (`P122`, scored on both
    `test` and untouched `confirm`):** confirms their $O(h^2)$ exogenous-disturbance leap on `quiet` pairs (`< 2 cm`,
    `3.2 s`: `hybrid_s1` disp `R²` `+0.041 → +0.951` `test` / `+0.955` `confirm`), while showing that on **strong
    coupled robot–walker reactions (`≥ 35 cm`, `3.2 s`)**, our **pre-action prospective `hybrid_s1` beats retrospective
    Residual Reuse** on both splits (`0.264` vs `0.321 m`, `+0.665` vs `+0.586` on `test`; `0.157` vs `0.186 m`,
    `+0.699` vs `+0.623` on untouched `confirm`, `n = 1,386`), and that observational `nobranches + RR` still fails on
    `random` / `advance` (`tau R² = −1.85 / −4.26`).
  - **Go2-scale frozen foundation encoder probe (`M5`, `eval.m5_go2_probe`, `train=570` / `test=500` frames incl. `223`
    unseen `transfer`):** every frozen patch foundation model (`DINOv2-S/L`, `DINOv3-S/L`, `V-JEPA 2.1 ViT-L`) linearly
    separates moving walkers at `0.984–0.994` AUROC even on unseen-appearance `transfer` (vs `0.581` raw pixels),
    confirming at Go2 scale that global/grid `LeWM` failure (`P4b`–`P4f`, response `R² = −0.24` to `−1.5`, retreat AUC
    `0.19–0.47`) is architectural pooling/erasure rather than missing backbone signal. `DINOv2-S` matches `DINOv2-L`
    AUROC (`0.987`) while beating both `DINOv2-L` (`41.1%` vs `28.7%`) and `V-JEPA 2.1 ViT-L` (`23.9%`) on unsupervised
    k-means grouping at `60×` lower latency (`4.2 s` vs `251.0 s`).
  - **Aligned online 500-Hz rigid-body Unitree Go2 Genesis closed-loop missions (`P120`, `2,240` missions, zero falls or
    crashes, 50-Hz continuous PPO walking controller):**
    - Complete `280`-mission 4-suite range-ring matrix (`polite12`, `reactive12`, `rude12`, `rude4`): `ring_velocity`
      `234/280` RT (`22` cw, `24` to); in-domain wall-map `M5` `226/280` RT (`2` cw, `1` wall, `2` stop, `49` to);
      `lifted_s1` (zero wall-map inputs, transferred without weight updates) **`226/280` RT** (`21` cw, `0` wall, `33`
      to — matching `M5` completions overall, beating `M5` on `polite12` `79` vs `75`, and beating `ring_velocity` on
      `reactive12` `76` vs `74` RT / `4` vs `6` cw); `lifted_s1_mean` `227/280` (`15` cw); `lifted_s1_off` `218/280`
      (`19` cw + `4` wall + `1` stop).
    - End-to-end live-RGB `P118` hybrid (`lifted_visual`, `62.2–76.3 ms` full-suite mean plan latency): on benchmark
      grey tiles, `reactive12` `38/40` (`95.0%` RT, `1` cw, `1` wall vs `visual_mean` `37/40`); `rude12` `31/40`
      (`77.5%` RT, `6` cw, `2` to vs `visual_mean` `30/40`, `1` cw, `9` to); `rude4` `2/20` (`8` cw, `10` to) vs
      `visual_mean` `4/20` (`2` cw, `14` to) — transparently showing the effect of partial observability when
      non-yielding `rude` crowds look visually identical to yielding walkers. Under a zero-shot closed-loop visual
      texture stress test (`--demo-textures`: red-brick `Bricks097` walls—unseen in training, used as the offline `transfer`
      texture—plus `WoodFloor043` wood parquet rendered live to the onboard camera, `reactive12`, `40` missions),
      `lifted_visual` completes `31/40` (`77.5%` RT, `8` cw, `1` wall, `0` to, `43 ms` plan latency; McNemar $p = 0.0156$ vs
      grey tiles), exposing residual closed-loop sensitivity of unsupervised VideoSAUR slot masks and visual passive
      latents to unseen wall textures. Note that Genesis steps synchronously during planning (so arms exceeding `400 ms`
      per plan, such as `lifted_s1` at `184–453 ms` or `M5` at `699–811 ms`, do not incur real-time control lag).
    - **Closed-loop "bolder planner" mechanism (`p120_stats_cis.json`, `p120_contact_audit.json`):** Over the `100` paired
      live-RGB missions, `lifted_visual` vs identical-weight `visual_mean` shows an exact equal-and-opposite shift:
      timeouts **`−12.0 pp [−20.0, −4.0]`** (`12` vs `24`, McNemar $p = 0.0075$), walker contacts **`+11.0 pp [+3.0, +19.0]`**
      (`15` vs `4`, McNemar $p = 0.0127$), round trips tied (`71` vs `71`). Replaying all `15` `lifted_visual` walker
      contacts confirms that among the `9` visually-matched contacts (all non-yielding `rude` walkers), **`8/9` (`88.9%`)**
      predicted `+2.3` to `+19.5 cm` of optimistic yielding clearance (median `+5.3 cm`) right before contact.
  - **Honest caveats retained:** on stationary `waiting` walkers `hold` matches or slightly edges seed 1 at `0.4/1.6 s`;
    `advance_vs_hold` reacts on only ~10% of moments; physical Go2 hardware deployment remains future work.

## 4. What must be shown before the paper can be written

In order. Each is set out in PLAN with its bars before it runs.

| Milestone | What | Bars or comparison |
|---|---|---|
| M1 | Learned slots pass P38's bars on continuously carried slots, or stop at a clear best with the gap explained | P38's item 6 (95% found, identity, held 8, agent and count; error at most 0.2 px) |
| M2 | P39: the JEPA's latent loss on the learned slots, trained together | P27's eight bars on the hard toy, against Q3 over P37's detector |
| M3 | Planning with the learned-slot JEPA | P34's task, paired, against constant velocity, Oracle-S, Q3 over P37's detector, and the simulator's truth. Since 25 November M3b: 48 steps, steps to the goal paired, clean success as the guard |
| M4 | Beyond the toy: the ring world or Genesis with the Go2, at least one scene at the robot's scale | **DONE (`P117b`, `P118`, `P119` 24-run 2-seed + clean-input controls, `P120` `2,240`-mission 500-Hz rigid-body Genesis + contact audit, `P121` strictly untouched `197`-unit `confirm` split, `P122` `2611.24778` Residual Reuse + residual correlations, 30 November).** Offline `confirm`: `hybrid` reaches `0.371 m` `3.2 s` forecast and `+0.667` `retreat 1.6 s` `R²`. Online 500-Hz Genesis (`2,240` missions, zero crashes/falls, synchronous stepping): `lifted_s1` completes `226/280` (vs `ring_velocity` `234/280`, `M5` `226/280`), and live-RGB `P118` hybrid (`lifted_visual`, `43–76 ms` plan latency) exposes a sharp bolder-planner trade-off vs identical-weight `visual_mean` (`−12.0 pp` timeouts, $p=0.0075$, vs `+11.0 pp` contacts, $p=0.0127$, with `8/9` visually-matched `rude` contacts predicting optimistic yielding right before collision) |
| M5 | Baselines from the gap table | **Done (`P98a` toy + `P4b`–`P4f` Go2 `LeWM` / patch-grid + `m5_go2_probe` Go2 frozen `DINOv2-S/L`, `DINOv3-S/L`, `V-JEPA 2.1 ViT-L`, 29 November).** Frozen patch encoders reach `0.984–0.994` AUROC on unseen-appearance Go2 `transfer` frames (`DINOv2-S` `41.1%` grouping at `4.2 s` vs `V-JEPA 2.1 ViT-L` `23.9%` at `251.0 s`), whereas trained global/patch-grid `LeWM` (`P4b`–`P4f`) remains at negative response `R²` (`−0.24` to `−1.5`) and retreat AUC `0.19–0.47` |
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
- **First-person and Go2 response now shown via ego-stabilised lifting (`P116`, `P117b`, `P118`), with clear scope to state:**
  the paper must state explicitly that training uses simulator counterfactual branches (no privileged obstacle states or
  behaviour labels at deployment—on Go2, deterministic kinematic walker replay supplies the training branch contrast)
  and that ego-motion is factorised via known camera intrinsics, range/depth, and odometry rather than learned
  end-to-end in pixels; it must report seed-1's −2.7 pp toy clean-success trade-off, Go2 `advance_vs_hold` sparsity
  (`~10%` reacting), and the environment-/seed-dependent closed-loop Go2 trade-offs transparently.

### 5.1 Critical review checklist & framing guardrails (logged 29 November)

Distilled from a critical external review (verified against our raw numbers and the 2026 literature) so these points
stay front of mind during remaining experiments and drafting:

1. **Paper structure — consolidate into three cohesive contributions + external validation:**
   - **Contribution I (Diagnosis):** Systematic empirical taxonomy of five failure mechanisms across the world-model
     pipeline (small-object erasure, track discontinuity, ego-motion swamping, observational policy confounding,
     multi-step rollout hedging) — framed as demonstrated in our evaluated architectures/environments rather than
     universal laws of every JEPA.
   - **Contribution II (Method):** Geometrically grounded, object-centric world model separating passive and interactive
     dynamics, trained with matched counterfactual branches, and **selectively routing visual appearance** (visual
     latents into passive/corridor dynamics; appearance-invariant geometry into the interaction head when metric range
     is accurate).
   - **Contribution III (Evaluation & attribution protocol):** Counterfactual response metrics plus the
     **candidate-averaged reaction ablation (`P89c`)** — an identical-weight controlled intervention isolating whether
     candidate-dependent reaction predictions drive planning utility.
   - **External validation (not an overclaimed standalone discovery):** transfer without weight updates from simulated
     front-camera Go2 Genesis slots to 360° bearing-aligned Go2 planning (`2,237`-moment Decision Bank + closed-loop
     kinematic suites + typical workstation `400 ms` cadence), honestly distinguishing simulated Genesis observations,
     kinematic closed-loop suites, and physical Go2 deployment (not yet run).
2. **Terminology & rigour guardrails (enforce strictly in prose and tables):**
   - **Simulated vs physical:** always write *"simulated onboard Go2 observations (Genesis)"*, never *"real Go2 video"*.
   - **Test-split custody:** the `150`-unit Go2 `test` split was untouched for `P117b`, then **reused as a fixed held-out
     split** for the `P118` hybrid follow-up motivated by `P117b`'s `novec` comparison — disclose this reuse explicitly.
   - **JEPA terminology clarity:** `LiftedWorldModel` (`P116`–`P118`) uses L1 trajectory + slot-vector prediction on
     frozen DINOv2/VideoSAUR slots (not SIGReg/pure-latent JEPA). State clearly that the paper diagnoses why standard
     global/patch/slot JEPAs fail and derives a geometrically lifted object-centric world model to resolve those
     bottlenecks.
   - **Causal wording:** replace *"unconfounded causal proof"* with *"controlled intervention on candidate-dependent
     reaction predictions"* (candidate-averaging `dp_react` also shrinks variance/magnitude, bracketed alongside `off`).
   - **Subset accuracy:** moving subsets (`all`, `polite`, `rude`, `reactive`, `transfer`) beat both `hold` and
     `lifted_cv_clamped` on both seeds; on stationary `waiting` walkers, `hold` (`0.096 / 0.112 / 0.124 m`) matches or
     slightly edges seed 1 (`p117b_s1` `0.100 / 0.134 / 0.137 m`, `p118_s1` `0.099 / 0.115 / 0.120 m`).
   - **Priority & transfer wording:** avoid absolute *"first in the field"* claims given `Social-WM` (Sept 2026) and
     `FactorWorld` (Nov 2026); use *"transfer without weight updates using bearing-aligned inference"*, *"meets the
     400 ms cadence under typical workstation GPU conditions"*, *"directionally improves both seeds; statistically
     significant on seed 1"* (vs `ring_velocity` on Decision Bank), and *"environment- and seed-dependent contact
     reductions"* (closed-loop).
   - **Reference framing:** present `M5` (P22 ring + wall-map neural model) explicitly as our in-domain learned
     interactive predictor reference alongside `dice:8` and `true`.
3. **High-leverage mechanistic follow-up experiment — COMPLETED (`P119`, 29 November):**
   - **Single-environment Go2 range-noise sweep (strengthening Contribution II):** `12` matched `4,000`-step runs at
     `σ ∈ {5%, 10%, 20%}` radial range noise directly verified the crossover inside Go2 alone (`novec − full` on
     `retreat 1.6 s` `R²`: `+0.126 → +0.051 → −0.003 → −0.006` on seed 0; short-horizon `0.4 s` visual denoising gain
     grows `5×`, `0.004 → 0.020 m`), while separating short-horizon denoising from cross-scene/OOD appearance overfitting.
4. **Additional framing guardrails & PhD trajectory from Nov 2026 AMI Labs / NYU / Texas A&M papers (logged 29 November):**
   - **Balestriero, LeCun & Varaku (`2611.24778`, *Counterfactual World Models*) — central theoretical reference:**
     - Do **not** claim broad priority on *"factual prediction does not guarantee counterfactual accuracy"*, *"JEPAs can
       reason about alternative actions"*, or *"identical-weight counterfactual vs factual planning evaluation"* in the
       abstract — they establish the minimax non-identifiability theorem for individual counterfactuals from unpaired
       factual data and run frozen-weight comparisons.
     - **Important statistical distinction (training coupling vs inference partial observability):** matched simulator
       branches supply the training-time potential-outcome coupling $\tau(s,a,a') = p(s,a') - p(s,a)$ missing from
       factual data. However, at inference the model estimates $\hat\tau(z,a,a') = f_\theta(z,a') - f_\theta(z,a)$ from
       observable state $z$; if two underlying simulator states $s$ share identical observable $z$ but hidden pedestrian
       intent differs, the model still recovers a conditional average response. Acknowledge this explicitly — it bridges
       naturally to future work on belief states, memory, and uncertainty.
     - **Avoid an absolute prospective-vs-retrospective dichotomy:** they also investigate subsequent replanning under
       persistent disturbances, though their $O(h^2)$ residual-reuse assumptions explicitly break down under contacts
       and strong action-dependent disturbances — making our coupled reactive-agent setting (`3.2–6.4 s` MPC) a clean
       complementary regime.
     - **Completed (`P122`, 30 November):** benchmarked their residual-reuse formula on both `test` and untouched `confirm`
       (`1,386` strong coupled pairs at `3.2 s`), confirming both their exogenous-motion gain (`+0.041 → +0.955`) and
       the coupled-interaction crossover where pre-action prospective `hybrid_s1` beats retrospective `RR` (`+0.699` vs
       `+0.623`, `0.157` vs `0.186 m`).
   - **FactorWorld (`2611.32228`) & Social-WM (`2609.40177`) — elevate to primary related work (not mere background):**
     - `FactorWorld` already uses paired counterfactual data to disentangle visual dynamics and routes representations
       by planning task (check full text when available); differentiate on our specific passive-vs-reactive object
       separation and experimentally measured sensing-accuracy dependence (`P119`).
     - `Social-WM` already demonstrates egocentric latent world-model planning without explicit pedestrian tracking;
       differentiate on explicit object-level counterfactual response modelling and controlled reaction ablations.
   - **Ren et al. (*Content–Geometry Tradeoff*, NYU/AMI Labs):** do not claim to be the first to show task-relevant
     information loss in JEPA representations; cite it alongside our `M5` probe (`0.984–0.994` AUROC in frozen backbones
     vs global/grid `LeWM` erasure) and distinguish their learned latent-manifold goal geometry from our calibrated
     metric ground-plane lifting for physical multi-agent interactions.
   - **Wang et al. (`2606.32026`, *AdaJEPA*) & Mete et al. (`2610.35636`, *OpTTA*):** cite OpTTA as independent support
     for the prediction-accuracy vs planning-utility gap, and flag **Safe AI Systems PhD next chapter**: online
     component-wise adaptation of our factorised interaction head (AdaJEPA-style) *without* inducing unsafe model
     optimism (where an OpTTA-like goal-cost objective could hallucinate pedestrian yielding to make fast paths look
     cheap).
5. **Final wording-precision guardrails & publication positioning (29 November):**
   - Prefer *"five empirically identified failure mechanisms in the evaluated architectures"* and *"mitigates the
     identified failure mechanisms"* (never *"prevents standard JEPAs"* / *"resolves all five"*).
   - For `P119`: write *"sensing-dependent convergence, with a numerical crossover in seed 0"*, *"hybrid provides a
     favourable forecasting–generalisation trade-off"*, and *"reduced sensitivity to unseen appearances and action
     contrasts"* (never *"crossover universally confirmed"* / *"dominates"* / *"eliminated"*).
   - For planning claims: write *"demonstrates the contribution of candidate-dependent predictions to planning utility"*
     (not *"proves downstream navigation gains"*); clarify explicitly that Decision Bank *"contact"* denotes a
     ground-truth simulated clearance breach in the paired rollout (state the exact threshold); and describe `49 ms` as
     *"reported mean smoke-test planning latency"* until full `P120` visual suites report full-suite means.
   - **Target venue & pre-submission checklist — ALL PRE-SUBMISSION EXPERIMENTS COMPLETE (30 November):** **ICML / NeurIPS / ICLR**
     (sim-only ML framing) or **CoRL** (if physical hardware added); `P120` (`2,240` 500-Hz Genesis missions including
     `M5`, live-RGB `lifted_visual`, textured stress test, and pre-contact optimism audit), `P119` (`24`-run 2-seed sweep
     + clean-input controls + paired CIs), `P121` (strictly untouched `197`-unit `confirm` split), `P122` (`2611.24778`
     Residual Reuse + residual correlations), Decision Bank baselines (`social_force`, `lifted_gt`), and all `8`
     JSON-driven PDF/PNG figures (`outputs/go2_lifted/figures/`) are complete. Preserve git history and dated records.

## 6. Working title

- *Prospective Counterfactual Fidelity in Egocentric World Models for Dynamic Navigation*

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
- Social-WM, Safety-Aware Latent World Models for Robot Social Navigation (Sept 2026): https://arxiv.org/abs/2609.40177
- FactorWorld, Disentangling Visual Dynamics for World Model Planning (Nov 2026): https://arxiv.org/abs/2611.32228
- Look Back, Reinforcement Learning with Counterfactual World Models (Nov 2026): https://arxiv.org/abs/2611.29259
- SICNav-Diffusion, Safe and Interactive Crowd Navigation with Diffusion Trajectory Predictions (IEEE RA-L 2025): https://arxiv.org/abs/2503.08858
- TrafficBots, World Models for Autonomous Driving Simulation and Motion Prediction (ICRA 2023): https://arxiv.org/abs/2303.04116
- Balestriero, LeCun & Varaku, Counterfactual World Models: JEPAs That Reason About "What If" (Nov 2026): https://arxiv.org/abs/2611.24778
- Ren, Wang, Hoang, Kuang & LeCun, The Content–Geometry Tradeoff in World Models: When JEPA Learns Latent Maps (NYU / AMI Labs, 2026): https://agenticlearning.ai/content-geometry-tradeoff/
- Wang, Bounou, LeCun & Ren, AdaJEPA: An Adaptive Latent World Model (June 2026): https://arxiv.org/abs/2606.32026
- Mete, Kalathil & Kumar, Adapt for Planning, Not Just Prediction: Optimistic Test-Time World Model Adaptation (Oct 2026): https://arxiv.org/abs/2610.35636
