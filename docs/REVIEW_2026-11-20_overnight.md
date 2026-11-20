# Reassessment, 20 November (overnight): the JEPA loss into the slot encoder

**Why now:** your rule for the overnight run. Three rounds on one path without meaningful progress (P42b, P42c,
P42d) mean stepping back, reassessing from first principles, revisiting the literature, and taking a new path.

## What works now

| Piece | Evidence | Status |
|---|---|---|
| Objects found from motion, no labels | P38h's slots with the bounded state: carried found 86.6%, identity 79%, held 82% (bars 95%) | Working, below the bars |
| A JEPA world model on the learned slots | P42a round 2: obstacles at 4.50 px over 8 steps (hold still 8.80); beats constant velocity at bounces (5.67 against 8.44) and with the agent near (4.91 against 5.97) | **Working**: the first object-level JEPA on learned slots that forecasts the obstacles |
| The JEPA's loss reshaping the slots | P42b (through everything): identity -13 points against the control. P42c (through positions only): ahead at step 500, -7 at step 1,000. P42d (the world model as the tracker's prior, inference only): identity +3.8, found -2.9 | **Not working**: three rounds without progress at the bar |
| The egocentric toy | Built and checked. Still-camera slots, unchanged: carried found 71.7%, identity 60% | The bridge to the Go2, started |

## First principles

1. **The two parts do different jobs.**
   - The slot model's objective (rebuild frame t by moving each slot's layer of frame s) already decides what an
     object is: what moves together. It is itself a predictive objective, in pixel space.
   - The JEPA world model's objective rewards states that are easy to predict. Fed back into the encoder, that pulls
     toward predictable states, not toward better-bound ones. This was P35's lesson too, and P40's, and now P42b's
     and P42c's.
2. **Where the JEPA can help the objects without that pull is as their motion model.** The tracker's Carry holds no
   velocity (correlation 0.2) and keeps objects by re-finding them. The world model forecasts them one step ahead to
   0.55 px.
   - P42d used it as the prior with no training: identity rose 3.8 points.
   - Found fell 2.9, because slot attention was trained around the Carry's forecasts, not the world model's.
   - That is the one mechanism of the three that improved identity without training. It is a design, not a weight
     to tune.
3. **The setting that matters is egocentric.** On the Go2 the whole view moves with the robot. A still-camera rebuild
   already loses 15 points of found and 19 of identity on the egocentric toy. That is the larger gap, and the one
   the paper needs closed.

## The literature, revisited

- **Two stages is the common working design:**
  - [Dyn-O](https://arxiv.org/html/2507.03298v1) learns a strong slot encoder first, then the world model on top. It
    sets itself against SlotSSM's joint training.
  - [C-JEPA](https://arxiv.org/abs/2602.11389) freezes its slot encoder (VideoSAUR or SAVi).
  - [LIBERO-JEPA](https://thomasdeng2027.github.io/pdfs/LIBEROJEPA.pdf) does the same.
- **Joint training needs an anti-collapse device:**
  - [Latent-Foresight](https://arxiv.org/pdf/2610.01942) reports collapse to trivial latents without constraints.
  - [LeWM](https://arxiv.org/abs/2603.19312) needs SIGReg. Ours damaged the binding (P40).
  - [OCEBO](https://arxiv.org/pdf/2503.15141) uses an EMA target encoder for object-centric models, to lift the
    frozen-target ceiling.
- **Predictors and slot consistency:** a 2026 study ([arXiv 2605.03650](https://arxiv.org/pdf/2605.03650)) finds that
  SlotContrast's learned predictor mostly approximates the identity. [CA-SA](https://arxiv.org/abs/2410.15728) uses an
  autoregressive slot predictor as the next frame's initial slots, our P42d idea, and reports better temporal
  consistency.
- **A latent predictive target for discovery:** [VideoSAUR](https://arxiv.org/abs/2306.04829) groups by motion by
  predicting where each patch's features go in the next frame. That is a JEPA-shaped objective for the objects
  themselves, but on frozen ViT patch features, which cannot see our 3 px discs.

## The new path

1. **Take the working two-stage design to the egocentric toy, as the Go2 bridge.**
   - First the slots: P43b (fine-tuning on it, running), then P43c (the rebuild's background moves by a shift matched
     between frames' own features; coded and tested).
   - Then the JEPA world model on egocentric slots, as P42a round 2 (raw states, L1, steps in px, carried). Its action
     conditioning must then predict how the whole view shifts: capability 1 as the Go2 has it.
2. **The JEPA shapes the objects as their motion prior, not through gradients into their vectors.** It is trained
   with the prior in place (CA-SA's idea, with a JEPA world model as the predictor), so slot attention learns around
   the world model's forecasts. Set out once the egocentric slots work.
3. **Deferred: a latent target for the slots themselves** (OCEBO's EMA target encoder, or VideoSAUR's motion target on
   our own full-resolution features). This is the route to a single objective, but it carries collapse risk; set out
   only after 1 and 2.

**What this means for "a self-supervised JEPA":**
- Everything stays self-supervised: labels only score.
- The JEPA is the world model, and it reaches the objects through its forecasts (2).
- The objects are learned by a predictive objective in pixel space (moving layers).
- This is the design the published object-level JEPAs use (frozen encoders), with two differences: our encoder
  learns small identical objects from motion, and the JEPA becomes their tracker's prior.
