"""P98b's bench (docs/dynamic/PLAN.md P98; labels for scoring only): do P23-style slots on frozen features hold the
first-person toy's obstacles, one slot to one obstacle, and keep them?

    python -m go2nav.eval.feature_slot_bench score --model RUN/model.pt --features FEATURES --corpus CORPUS [--episodes 200]

Each validation episode's features run through the slot model in order, slots carried from frame to frame in chunks
(as on the robot). Each patch goes to the slot whose decoder mask is largest there. An obstacle's patches are those it
covers half or more of (`FEATURES/lewm_val_cover.npy`, from the renderer).
- **Bound:** an obstacle that exists, more than half visible and with at least one patch, is bound at a frame when one
  slot's patches have IoU 0.5 or more with its own (P23's binding, in two dimensions).
- **Held 8:** of those bound at t and bound again at t + 8, the share bound by the same slot.
- **Identity:** of those bound at t whose earlier two frames also have them bound, the share bound by the same slot
  at all three.
- **Pure:** of the slots holding an obstacle's patches, the share whose patches are at least half that obstacle's.
- Everything by the obstacle's distance: near under 15 px, middle 15-30, far 30 or more. Far obstacles cover one or
  two of the 16 x 16 patches (P98a), so the bars are read on near and middle.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as rb
from go2nav.models.slots import SlotConfig, SlotModel
from go2nav.training.slots import load_model

IOU, CHUNK, LAG = .5, 10, 8


def load_any(path, device):
    """A slot model from `training.slots`'s model.pt, or from a training checkpoint (its config is the training
    configuration, whose `model` part builds the model)."""
    state = torch.load(path, map_location=device, weights_only=False)
    if 'optimiser' not in state:
        return load_model(path, device)
    model = SlotModel(SlotConfig(**state['config']['model'])).to(device)
    model.load_state_dict(state['model'])
    return model.eval()


def bands(d):
    return dict(near=d < 15, middle=(d >= 15) & (d < 30), far=d >= 30, near_middle=d < 30)


@torch.no_grad()
def slot_patches(model, features, device):
    """An episode's features (T, N, 384) to each patch's slot (T, N), carried through the episode in chunks."""
    slots, out = None, []
    for s in range(0, len(features), CHUNK):
        x = torch.as_tensor(np.asarray(features[s:s+CHUNK]), device=device).float()[None]
        z, _ = model(x, slots=slots, generator=torch.Generator(device=device).manual_seed(0))
        _, _, masks = model.decode(z)
        out.append(masks[0].float().argmax(1).cpu().numpy())                                 # (chunk, N)
        slots = z[:, -1]
    return np.concatenate(out)


def score(model_path, features, corpus, episodes=200, device='cuda'):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.3)
    model = load_any(model_path, device)
    root = Path(features)
    index = json.loads((root/'index.json').read_text())
    units = index['units']['lewm_val'][:episodes]
    cover = np.load(root/'lewm_val_cover.npy', mmap_mode='r')
    _, labels, _ = rb.load(corpus, index.get('policy', 'interactive'), 'val', 't2')
    k = model.config.slots
    rows = []                                    # (episode, frame, obstacle, distance, bound slot or -1, purity of it)
    slots_on, slots_pure = 0, 0
    for e, unit in enumerate(units):
        assign = slot_patches(model, np.load(root/'lewm_val'/f'{unit}.npy', mmap_mode='r'), device)      # (T, N)
        c = cover[e].reshape(cover.shape[1], cover.shape[2], -1) >= .5                               # (T, O, N)
        for t in range(len(assign)):
            members = np.stack([assign[t] == j for j in range(k)])                                 # (K, N)
            for o in range(c.shape[1]):
                if not (labels['active'][e, o] and labels['visible'][e, t, o] > .5 and c[t, o].any()):
                    continue
                inter = (members & c[t, o]).sum(-1)
                union = (members | c[t, o]).sum(-1)
                iou = inter/np.maximum(union, 1)
                j = int(iou.argmax())
                rows.append((e, t, o, labels['distance'][e, t, o], j if iou[j] >= IOU else -1))
            for j in range(k):                                                                    # purity of slots on obstacles
                on = [(members[j] & c[t, o]).sum() for o in range(c.shape[1])]
                if max(on) > 0:
                    slots_on += 1
                    slots_pure += max(on) >= .5*members[j].sum()
    rows = np.array(rows, float)
    bound = rows[:, 4] >= 0
    key = {(int(e), int(t), int(o)): int(s) for e, t, o, _, s in rows}
    out = dict(model=str(model_path), episodes=len(units), counted=int(len(rows)),
               pure=float(slots_pure/max(1, slots_on)))
    for name, m in bands(rows[:, 3]).items():
        sel = rows[m]
        held, held_n, ident, ident_n = 0, 0, 0, 0
        for e, t, o, _, s in sel:
            if s < 0:
                continue
            later = key.get((int(e), int(t)+LAG, int(o)), -1)
            if later >= 0:
                held_n += 1
                held += later == s
            a, b = key.get((int(e), int(t)-1, int(o)), -1), key.get((int(e), int(t)-2, int(o)), -1)
            if a >= 0 and b >= 0:
                ident_n += 1
                ident += a == s and b == s
        out[name] = dict(share=float(m.mean()), bound=float(bound[m].mean()) if m.any() else None,
                         held_8=float(held/max(1, held_n)), identity=float(ident/max(1, ident_n)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score')
    s.add_argument('--model', required=True)
    s.add_argument('--features', required=True)
    s.add_argument('--corpus', required=True)
    s.add_argument('--episodes', type=int, default=200)
    s.add_argument('--out', default=None)
    args = parser.parse_args()
    out = score(args.model, args.features, args.corpus, args.episodes)
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
