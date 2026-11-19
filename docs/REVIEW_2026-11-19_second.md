# Second review, 19 November 2026: carried slots, from first principles

Three failures in a row, all on slots carried continuously (P38i, P38j round 1, P38j round 2). Under your standing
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

1. **Spare slots absorb objects when carried** (P38i).
   - Each slot's update uses its attention renormalised over the pixels, so its weights always sum to 1. A slot holding
     almost nothing still moves its position all the way to the centre of wherever its tiny attention is largest,
     which is the objects.
   - Over consecutive carried frames, every spare slot drifts onto a disc. The disc is then shared by several slots,
     none of which reaches the in-use mark.
2. **A count cost on continuous masses traps at zero** (P38j).
   - Any concave cost on a slot's mass has its steepest slope at zero.
   - A carried slot whose displacement is wrong gains nothing from its pixels, so the cost shrinks it whatever the
     weight. Round 2's quarter weight collapsed the same way.
3. **Fresh windows hide both** (P38h). Spare slots start at random places each window, so there is no time to
   drift, and the measures read 79% found.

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
| Spare slots stay spare | Renormalised updates pull them onto objects (mechanism 1) | CMA: an update's size follows the slot's raw share |
| Duplicates go | Nothing charges them; count costs trap at zero (mechanism 2) | A discrete keep-or-drop decision (AdaSlot), or merging by similarity |
| New objects are found | Only at an episode's frame 0 | Spare slots kept free (CMA), then discovery from them |
| A strong first binding | The weakest frame (68% found at frame 0 in P38h) | More iterations on the first frame, or SlotCurri's backward pass |

## 5. Options

| # | Change (one each, on P38i, bars unchanged) | Targets | Cost |
|---|---|---|---|
| A | **CMA in the slot attention** (Dual-State's, α = 0.5): each slot's update to its vector and its position is scaled by its raw share; weak slots barely move | Mechanism 1, the measured cause of P38i's failure. A reference setting, not a new hand number | Code in an hour or two, then about 100 minutes |
| B | **AdaSlot's keep-or-drop decision** with a cost per kept slot | Duplicates, without the zero trap | Half a day, then 100 minutes |
| C | **Merge slots** whose positions and steps agree (DTST or MetaSlot style) | Duplicates | Half a day; risks a hand rule unless the merge is learned |
| D | **The frozen-encoder probe** (paper milestone M5): how well frozen DINOv3 and V-JEPA 2.1 tokens locate the toy's discs and their steps | Whether a hybrid (frozen features for what, slots for where) is the better route | About an hour; can run beside any of A-C |

**My recommendation: A, then B if duplicates remain.**
- A is the literature's direct fix for the mechanism we measured. It changes how much a weak slot moves, and adds no
  cost that can trap at zero.
- It should keep spare slots where they are and empty, so they stay free for new objects. Duplicates from the first
  frame may remain, which is B's job.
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
