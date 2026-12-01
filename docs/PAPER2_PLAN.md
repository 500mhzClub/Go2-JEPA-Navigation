# Paper 2 Experimental Plan: IB-JEPA (Interaction-Belief Joint Embedding Predictive Architecture)

**Branch:** `feature/paper2-interactive-jepa` (branched cleanly off pushed Paper 1 `feature/learned-slots` `1e3642b`)
**Outputs root:** `outputs/paper2/` (Paper 1 `outputs/go2_lifted/` stays strictly read-only)
**Sealed split:** `confirm_slots.npz` / `confirm_branches.npz` stay strictly untouched during development; all iteration uses `train` / `val` / `test`.

---

## Core Scientific Questions

1. **P2-Q1 (Intent Identifiability Diagnostic — `P2-0`):** How much of Paper 1's counterfactual prediction error and closed-loop unsafe optimism comes from unobserved walker intent (`polite` / `reactive` / `rude`), and does unsupervised past robot–walker interaction history (`robot_poses` + `slot_positions`) carry recoverable intent signal?
2. **P2-Q2 (True Ego-Equivariant Object-JEPA — `P2-1`):** Can a true Joint Embedding Predictive Architecture—with a context encoder $E_\theta$, EMA target encoder $E_{\bar{\theta}}$, SIGReg anti-collapse, pushforward-detached multi-step latent prediction, selective visual routing, and a robot-aware **Interaction-Belief Encoder** $B_\theta \to b_{k,t}$—outperform Paper 1's coordinate predictor on counterfactual $R^2$, unseen-appearance transfer, and unsupervised linear intent separability (zero behaviour labels)?
3. **P2-Q3 (Uncertainty / Multi-Modal Intent & Residual TTA — `P2-2`):** Does predicting calibrated per-step uncertainty / multi-modal intent mixtures (plus online JEPA-residual belief updating à la AdaJEPA/OpTTA) cut Decision Bank regret below Paper 1's `Geom-only s1` (`40.88 s`, `11.3%` breaches, `AUC 0.829`) with zero wall-map inputs?
4. **P2-Q4 (Solving Unsafe Optimism in 500-Hz Physics — `P2-3`):** On full-physics 500-Hz Genesis missions, does risk-aware belief planning break Paper 1's timeout-vs-contact trade-off—retaining low timeouts (`<= 14`) while slashing live-RGB walker contacts (`15 -> <= 6`) and lifting round trips above Paper 1 (`71/100`) and Constant Velocity (`234/280`)?

## Pre-Registered Ablation Ladder
- `P2-0`: Diagnostic audit of Paper 1 `Hybrid` (`p118_s1`) error by behaviour + oracle behaviour ceiling + linear intent probe on Paper 1 latents vs. past robot-relative interaction features.
- `P2-1a`: Clean `IB-JEPA` base (`use_jepa_ema=False, use_belief=False, num_modes=1`) — verifies exact baseline parity.
- `P2-1b`: `+ Interaction-History Belief` (`use_belief=True`: feeds past robot trajectory + relative geometry into belief encoder $B_\theta$).
- `P2-1c`: `+ True JEPA EMA Target Encoder + SIGReg` (`use_jepa_ema=True`: stop-grad latent prediction loss in EMA embedding space).
- `P2-1d`: `+ Multi-Modal Intent Mixture / Heteroscedastic Uncertainty` (`num_modes=3` with belief-conditioned mixture weights $w_m(b_{k,t})$ + calibrated scale $\sigma$).
- `P2-2`: Decision Bank (`2,237` moments) with risk-aware clearance / mixture-weighted contact probability (`CVaR` / `LCB` / mixture expectation vs. worst-mode).
- `P2-3`: 500-Hz Genesis physics validation (`100`-mission live-RGB matrix + `280`-mission range-ring matrix).
