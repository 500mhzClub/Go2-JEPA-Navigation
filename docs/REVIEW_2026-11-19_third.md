# Third review, 19 November 2026: the learned-slots line, reassessed from first principles

**Corrected the same day (STATUS, "The root cause of the carried ceiling").** The carried ceiling was not missing
re-detection but an unbounded slot state: carried slot vectors grew about twentyfold every 9 frames, and the
predictor's forecasts with them. With each vector rescaled to a fixed size at inference, P38k round 2 reads carried
found 80.6%, identity 82%, held 81%, flat to frame 99. Three passes then make it worse (40%). Sections 2-6 stand as
written that afternoon. The detect-associate-persist framing holds, but its diagnosis of carried slots does not.

You asked for a check against endless tweaking and tunnel vision. The progress ledger (STATUS) found it: on the bars'
reading, slots carried through whole episodes, no rung has passed P38f's since this morning. P38m keeps running
while this is written (your instruction). The paper's goal is docs/PAPER.md; this is its milestone M1.

## 1. Where we are, on the bars' own reading

| Rung | Found | Error | Identity | Held 8 | Count right | Fresh windows, found |
|---|---|---|---|---|---|---|
| P38f (before the morning review) | 31.5% | 0.27 px | 89% | **79%** | 26% | 18.5% |
| P38g (MESH) | 32.2% | 0.31 px | 61% | 30% | 28% | 48.2% |
| P38h (moving layers) | 11.3% | 0.44 px | 80% | 30% | 16% | 79.1% |
| P38k round 2 (bind, then carry) | 29.5% | 0.44 px | 76% | 53% | 18% | 81.4% |
| P38l round 2 (CMA, in frame; step 4,000) | 28.8% | 0.58 px | 84% | 64% | 45% | 72.8% |
| P37's detector, hand-written peaks, join and hold | 98.1% | 0.09 px | 98% | 97% | 97% | |
| Bars | 95% | 0.2 px | 95% | 95% | 95% | |

- Fresh windows went from 18.5% to 84% found: a real gain, and the core of the paper's claim.
- The carried reading has been flat at about 30% for eight rungs, and its error got worse.
- Each rung since P38i fixed one measured mechanism and exposed the next: drift, regions, the zero trap, the
  learning rate, a runaway, the scale loop. That is the loop you warned about.

## 2. First principles: what tracking needs

A tracker that works does three things, plus precision:

| Function | What it is | P37 (passed the bars) | Our slots, fresh windows | Our slots, carried |
|---|---|---|---|---|
| **Detect** | Find each object in each frame, one each | Learned mask, then hand-written peaks | Slot attention: 79-84% found, with duplicates (2.3 slots an object) | Only at frame 0 |
| **Associate** | The same identity in the next frame | Hand-written join (nearest within 5 px) | Within a window only | The carry plus one attention pass |
| **Persist** | Keep an object through gaps and long horizons | Hand-written hold | Not needed within 11 frames | Fails: found 1% after frame 50 |
| **Precision** | Position to 0.2 px | Local centre of mass of a sharp mask: 0.09 px | Attention centroid: 0.40-0.44 px | 0.44-0.58 px |

- **Fresh windows detect but do not associate** across windows.
- **Carried slots associate but never re-detect.** One attention pass corrects each frame, so any error, whatever
  its cause, only accumulates. No attention mechanism changes that, which is why eight rungs hit the same ceiling.
- **SAVi says the same.** Its corrector re-binds every frame, with 2 iterations when unsupervised. Its unsupervised
  carried slots are still weak without first-frame cues.

## 3. The test: re-detection at inference

Every carried frame was given the 3 attention passes a fresh window's first frame gets, in place of the 1 it was
trained with. No retraining; scored as the bars are read (`outputs/learned_slots/diagnosis/redetect.py`):

| Model, carried | Found | Error | Identity | Held 8 | Count right | Found, frames 0 / 1-9 / 10-19 / 20-49 / 50-99 |
|---|---|---|---|---|---|---|
| P38k round 2, 1 pass (as trained) | 29.5% | 0.44 px | 76% | 52% | 18% | 71 / 83 / 77 / 45 / **1%** |
| P38k round 2, **3 passes** | **46.3%** | 0.62 px | 38% | 35% | 27% | 71 / 51 / 45 / 45 / **46%** |
| P38l round 2 (step 4,000), 3 passes | 34.5% | 0.69 px | 52% | 34% | 37% | 42 / 49 / 55 / 56 / 13% |

- **Re-detection cures persistence.** Found stays near 46% to the end of the episode, not 1%. That is the highest
  carried found of any run (the ledger's best was 32%), and it took no new mechanism.
- **It breaks association.** Identity halves (76% to 38%): re-binding every frame lets slots jump between objects,
  and nothing trained them to keep identities while re-detecting.
- **Per frame it is below fresh windows** (45-51% against 77-83%), because the model was trained for one pass a
  carried frame, not three.

This confirms the structural diagnosis, and it splits the problem cleanly into detection and association.

## 4. Where each function belongs

- **Detection belongs to perception, the slots.**
  - The fresh-window ceiling is about 84% found and 0.4 px, against 95% and 0.2 px.
  - The causes are measured: duplicates (2.3 slots an object; CMA halves them), and positions as soft centroids.
  - P37 shows rebuilding can learn object evidence (98% found). What made its positions exact and exclusive was the
    hand-written peaks and the local centre of mass.
- **Association and persistence are prediction**, which is the world model's job.
  - Keeping an identity means predicting where each object goes and matching the next detection to it. Holding an
    occluded object means predicting it through the gap.
  - In SAVi, that is the predictor (the carry) and the corrector (re-detection) trained together.
  - Our carry is trained only by rebuilding within 9-frame windows, which asks nothing about identity. The JEPA's
    latent loss (P39) asks exactly that: predict each slot's next state.
- **The consequence for the line:** carried failures are not attention bugs to patch one by one. The recipe needs
  per-frame re-detection in training, so the carry learns to associate re-detected slots, and in time the
  world model's prediction loss.

## 5. Are the bars right?

- The bars ask the slot module alone for tracker quality over 100 carried frames. That is what a planner needs, and
  P37's pipeline meets it.
- In the paper's architecture, though, association and persistence would come from the world model, not the slot
  module trained by rebuilding alone.
- **Two readings of M1, your call:**
  - keep the bars on the slot module alone (perception must stand on its own); or
  - read the same bars on slots inside the world model, with the JEPA's loss (P39) part of the recipe.
- My view: keep the bars' values, and let the recipe that meets them include the world model's loss. P39 is where
  the paper's architecture is anyway.

## 6. Options, at the level of approach

| # | Approach | Supplies | Evidence | Cost |
|---|---|---|---|---|
| A | **Train with re-detection:** every carried frame gets 3 attention passes in training as well, SAVi's predictor-corrector | Persistence, with association learned through the re-detection | Measured at inference: found 46% flat to frame 99; identity is what training must recover | One setting (`iterations=3`) on P38k round 2 or P38m, whichever is best; about 1.5-2 times a step, about 2.5-3 h |
| B | **The world model's loss (P39):** the JEPA's latent prediction loss on the slots, trained together | Association and persistence by prediction: the paper's architecture | P35 (joint training on the hard toy) failed on keypoints that did not bind; these slots bind | Larger: P39 was always the next stage |
| C | **The frozen-encoder probe:** frozen DINOv3 and V-JEPA 2.1 tokens, how well they locate discs and steps | Whether a hybrid (frozen what, learned where) is better | None yet; offered several times, never run | About 1 hour |
| D | **Discover and propagate** (SCALOR-style): explicit new-object discovery beside the carried slots | Detection and persistence | SCALOR works on sprite scenes like ours | Large, and more machinery |
| E | **Detection precision and exclusivity,** on their own: the fresh-window gap (84% found, 0.4 px) | Detection | Even with perfect association, the bars need it | A separate first-principles look |

**My recommendation:**
1. **A**, gated by the ledger: it must clearly beat found 32% and held 8 79% carried. It supplies the function the
   ledger shows was missing, it has inference evidence, and it is one setting, not a new heuristic.
2. **If A recovers identity, B (P39) next,** since association by prediction is where the paper's architecture
   puts it.
3. **C in the next free GPU slot**, as the paper's baseline and the check on the hybrid route.
4. **E** is the next first-principles question once association is in hand: even fresh detection stops at 84%.

**P38m**, still running, tests whether the scale loop was the ceiling on one pass a frame. Its stage 1 binds faster
than P38h (fresh found 72.9% at step 500, against 11.1%). If it beats the ledger, A is applied on it; if not, A is
applied on P38k round 2.

The bars stand; nothing is merged until something works.
