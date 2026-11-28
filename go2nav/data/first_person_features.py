"""P98b's features (docs/dynamic/PLAN.md P98): frozen DINOv2 ViT-S/14 patch tokens of the first-person toy, in the
layout `data.dino_features` writes and `training.slots` reads, so P23's slot model trains on them unchanged.

    python -m go2nav.data.first_person_features build --corpus outputs/data/reactive_balls_fp --out OUT [--train 1000] [--val 200]

Each episode of the corpus (its own world states, headings and specks, from labels.npz) is rendered again at 224 x 224
(the same camera, `first_person.render(image=224)`, 2 x 2 supersampling, the corpus's stripes) and encoded: the last
layer's normalised patch tokens, 16 x 16 = 256 of 384 a frame, row-major from the top-left, float16 (as
`data.dino_features.encode`, under bf16 autocast). OUT/<role>/epNNNN.npy (100, 256, 384), the roles `lewm_train` and
`lewm_val` (`training.slots`'s names); OUT/index.json (the units, their frame counts, the encoder and the grid [16, 16]);
for scoring only, OUT/<role>_cover.npy (E, 100, K, 16, 16) float16: the
share of each patch each obstacle's visible part covers (`render(grid=16)`). Rerunning skips the episodes done.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as rb
from go2nav.sim import first_person as fp

HUB = Path(os.path.expanduser('~/.cache/torch/hub'))
ENCODER, IMAGE, GRID = 'dinov2_vits14', 224, 16
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
BATCH = 100


def load_encoder(device):
    model = torch.hub.load(str(HUB/'facebookresearch_dinov2_main'), ENCODER, source='local', pretrained=False)
    model.load_state_dict(torch.load(HUB/'checkpoints'/f'{ENCODER}_pretrain.pth', map_location='cpu'))
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode(model, frames, device):
    """Frames (N, 224, 224, 3) uint8 to patch tokens (N, 256, 384) float16."""
    x = torch.as_tensor(frames, device=device).permute(0, 3, 1, 2).float()/255.
    x = (x-torch.tensor(MEAN, device=device)[:, None, None])/torch.tensor(STD, device=device)[:, None, None]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        tokens = model.forward_features(x)['x_norm_patchtokens']
    return tokens.half().cpu().numpy()


def episode_frames(labels, e, stripes, device):
    """One episode's frames (T, 224, 224, 3) and patch covers (T, K, 16, 16)."""
    t = labels['heading'].shape[1]
    img, lab = fp.render(labels['agent_world'][e], labels['heading'][e], labels['obstacle_world'][e],
                         np.repeat(labels['active'][e:e+1], t, 0), np.repeat(labels['bars'][e:e+1], t, 0),
                         np.repeat(labels['specks'][e:e+1], t, 0), device, labels=True, stripes=stripes,
                         image=IMAGE, supersample=(2, 2), grid=GRID)
    return img, lab['cover']


def build(corpus, out, counts, device='cuda', policy='interactive', splits=('train', 'val')):
    out, device = Path(out), torch.device(device)
    model = load_encoder(device)
    idx_path = out/'index.json'
    index = json.loads(idx_path.read_text()) if idx_path.exists() else dict(
        encoder=ENCODER, image=IMAGE, grid=[GRID, GRID], corpus=str(corpus), policy=policy, units={}, frames={})
    for split in splits:
        role = f'lewm_{split}'
        meta = json.loads((Path(corpus)/policy/split/'meta.json').read_text())
        stripes = int(meta.get('stripes') or 0)
        _, labels, _ = rb.load(corpus, policy, split, 't2')
        n = min(counts[split], len(labels['heading']))
        (out/role).mkdir(parents=True, exist_ok=True)
        index['units'][role] = []
        covers = np.zeros((n, labels['heading'].shape[1], labels['obstacle_world'].shape[2], GRID, GRID), np.float16)
        for e in range(n):
            name = f'ep{e:04d}'
            path = out/role/f'{name}.npy'
            frames, cover = episode_frames(labels, e, stripes, 'cuda' if device.type == 'cuda' else 'cpu')
            covers[e] = cover
            if not path.exists():
                tokens = np.concatenate([encode(model, frames[i:i+BATCH], device) for i in range(0, len(frames), BATCH)])
                tmp = path.with_suffix('.tmp.npy')
                np.save(tmp, tokens)
                tmp.rename(path)
            index['units'][role].append(name)
            index['frames'][name] = len(frames)                       # 100 in both roles
            if e % 100 == 0:
                print(f'{role} {e}/{n}', flush=True)
        np.save(out/f'{role}_cover.npy', covers)
    idx_path.write_text(json.dumps(index, indent=1))
    print('done', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--corpus', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--train', type=int, default=1000)
    b.add_argument('--val', type=int, default=200)
    b.add_argument('--test', type=int, default=200)
    b.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    b.add_argument('--policy', default='interactive', help="the corpus's policy folder (P99: 'coverage')")
    b.add_argument('--memory-fraction', type=float, default=.25)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    build(args.corpus, args.out, dict(train=args.train, val=args.val, test=args.test), policy=args.policy,
          splits=tuple(args.splits))


if __name__ == '__main__':
    main()
