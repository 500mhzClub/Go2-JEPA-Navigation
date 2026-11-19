# Second review, 19 November 2026: carried slots, from first principles

Three failures in a row, all on slots carried continuously (P38i, P38j round 1, P38j round 2). Corrected the
same day: a measurement (section 2) showed P38i failed differently from my first reading. Under your standing
rule for this line, iteration stops and this review comes before anything else is built. Results are in
docs/dynamic/STATUS.md, the plans in docs/dynamic/PLAN.md, and the paper's goal in docs/PAPER.md (this is milestone
M1).

## 1. Where we are

The bars are P38's (95% found, identity, held 8 steps, agent and count; error at most 0.2 px). Since 19 November they
are read on slots carried through whole episodes from fresh slots at frame 0.

| Run | The one change | Found, carried | Found, fresh windows | What it showed |
|---|---|---|---|---|
| P38g | MESH: exclusive assignment | 32% | 48% | Exclusive sharing, but slots merged whole objects |
| P38h | Moving layers: each slot moves its own part of frame s | 11% | **79%** | The best slots yet; duplicates on one disc; carried masks grow about 10% a frame past the 9-frame training window |
| P38i | Training carried through whole episodes | 0% (step 2,000) | 0.6% | The drift stopped (masks flat), but spare slots moved onto the objects and every disc spread under the in-use mark |
| P38j r1 | A cost on the number of slots in use, weight 5e-4 | 0% (step 1,000) | 0.4% | Every slot emptied: the cost's slope at an empty slot beat the gain of growing onto a disc |
| P38j r2 | The same at 1e-4 | 0% (step 1,000) | | The same collapse: slots live only in an episode's first window |

**What is established:** moving layers give the right grouping signal on fresh windows. The open problem is keeping a
fixed set of slots right while it is carried: spare slots must stay spare, duplicates must go, and new objects must
be found.

## 2. The mechanisms, measured

Measured on 100 validation episodes with the slots carried throughout
(`outputs/learned_slots/diagnosis/p38i_drift.py`). The table gives how many of the 8 slots sit within 3 px of an
object (2.9 objects a frame, the agent included):

| | Frame 0 | Frame 1 | Frame 10 | Frame 50 | Each slot's mask |
|---|---|---|---|---|---|
| P38h, trained on fresh windows | 6.6 (2.3 an object) | 7.2 | 7.0 | 0.9 | About 10 px near objects and 2-6 px elsewhere to frame 10, then 40-190 px |
| P38i, trained carried (step 2,000) | 3.8 | **1.0** | 0.5 | 1.0 | **About 11 px everywhere**, near objects or not |

1. **Spare slots are pulled onto objects: P38h's duplicates.**
   - Each slot's update uses its attention renormalised over the pixels. A slot holding almost nothing therefore
     still moves all the way to wherever its tiny attention is largest, which is on the objects.
   - In P38h, nearly every slot ends on an object, 2.3-2.6 to each, and each stays under the 14 px in-use mark.
   - Past the 9-frame window, the masses then grow without bound (the drift).
2. **Carried training from scratch falls into regions: P38i.**
   - Right after frame 0 the carried slots leave the objects (3.8 slots near them, then 1.0). All 8 then share the
     discs' pixels about evenly, about 11 px each.
   - That is the degenerate solution SAVi reports, with slots tiling the image into regions rather than tracking
     objects. The rebuilding stalled there (0.020-0.031).
   - Ten windows in eleven start from carried slots, so the model never had P38h's chance to bind on fresh starts.
     I first read P38i as mechanism 1; this measurement corrects that.
3. **A count cost on continuous masses traps at zero** (P38j).
   - Any concave cost on a slot's mass has its steepest slope at zero.
   - A carried slot that is not on an object gains nothing from its pixels, so the cost empties it whatever the
     weight. Round 2's quarter weight collapsed the same way.

## 3. What the literature says

- **SAVi** (Kipf et al., ICLR 2022; arXiv 2111.12594), the reference carried-slot model:
  - It trains on 6-frame clips and evaluates on 24, with 2 attention iterations a frame when unsupervised.
  - Unsupervised SAVi is weak on harder video: 47% foreground ARI on MOVi++ with optical-flow targets, 28% without,
    against 78-82% when the first frame gets a hint about each object, even only its centre.
  - On MOVi++ it, SCALOR and SIMONe "converged to a degenerate solution where slots primarily represent fixed regions
    of the image", not objects.
  - Lesson: carried unsupervised slots are a known hard case, the first frame's binding matters most, and motion
    targets help.
- **Dual-State Slot Attention** (arXiv 2606.12601, 2026) names our mechanism 1:
  - Renormalisation "can amplify weakly attending slots, allowing them to absorb tokens from other objects".
  - **Its fix, competition-modulated aggregation (CMA):** each slot's renormalised weight is multiplied by its raw
    share to the power α = 0.5, with no renormalisation again. "Weakly matching slots produce weak updates."
  - It also splits each slot into an appearance state and an identity state.
  - Gains over SlotContrast: +17.3 foreground ARI on MOVi-D, +20.7 on YouTube-VIS (my arithmetic from its Table 1).
- **AdaSlot** (CVPR 2024): the count cost sits on a discrete keep-or-drop decision per slot (Gumbel), not on the
  masses, which avoids mechanism 2. QASA (arXiv 2601.12936) reports that the rebuild objective keeps pulling
  towards more slots, against the count penalty.
- **Duplicates across time:** DTST merges slots by similarity across frames; MetaSlot merges duplicates against a
  learned codebook.
- **Object permanence:** iSEE (arXiv 2610.01201) holds a slot when its attention drops against its own past (an
  occlusion) until the object reappears. That is our bars' "held" problem.

## 4. First principles: what a carried slot set needs

| Need | Ours now | What answers it |
|---|---|---|
| A binding to start from | Carried training from scratch never binds (mechanism 2); fresh-window training binds (P38h, 79% found) | Learn to bind on short clips, then to carry (SAVi trains on 6-frame clips); here, carried training started from P38h |
| Spare slots stay spare | Renormalised updates pull them onto objects (mechanism 1) | CMA: an update's size follows the slot's raw share |
| No drift past the window | Fixed by carried training (P38i: masks flat across the episode) | Keep carried training |
| Duplicates go | Nothing charges them; count costs trap at zero (mechanism 3) | CMA first; then a discrete keep-or-drop decision (AdaSlot) |
| A strong first binding | The weakest frame (68% found at frame 0 in P38h) | More iterations on the first frame, or SlotCurri's backward pass |

## 5. Options

| # | Change (one each, bars unchanged) | Targets | Cost |
|---|---|---|---|
| A | **Fresh windows first, then carried:** P38i's carried training started from P38h's trained model rather than from scratch | Mechanism 2: carried training then starts from slots that bind, and keeps P38i's flat masks | No new code beyond loading a start; about 100 minutes |
| B | **CMA in the slot attention** (Dual-State's, α = 0.5): each slot's update to its vector and position scaled by its raw share | Mechanism 1, P38h's duplicates. A reference setting, not a new hand number | An hour or two of code, then about 100 minutes |
| C | **AdaSlot's keep-or-drop decision** with a cost per kept slot | Duplicates, without the zero trap | Half a day, then 100 minutes |
| D | **The frozen-encoder probe** (paper milestone M5) | Whether a hybrid (frozen features for what, slots for where) is the better route | About an hour |

**My recommendation: A, then B.**
- A answers the failure measured in P38i with no new mechanism. It is SAVi's own recipe (bind on short clips, carry
  on long ones), applied as two stages.
- If A keeps P38h's binding and P38i's flat masks, P38h's duplicates remain. B is the literature's direct fix for
  them.
- D is worth running in any case, since the paper needs it as a baseline.

The bars stand; nothing is merged until something works.

## Sources

- SAVi, Conditional Object-Centric Learning from Video: https://arxiv.org/abs/2111.12594
- Dual-State Slot Attention: https://arxiv.org/abs/2606.12601
- iSEE, Object Permanence Through Self-Supervision: https://arxiv.org/abs/2610.01201
- AdaSlot, Adaptive Slot Attention: https://arxiv.org/abs/2406.09196
- QASA, Quality-Guided K-Adaptive Slot Attention: https://arxiv.org/abs/2601.12936
- DIAS, Slot Attention with Re-Initialization and Self-Distillation: https://arxiv.org/abs/2507.23755
- SlotContrast: https://arxiv.org/abs/2412.14295
- MetaSlot: https://arxiv.org/abs/2505.20772
