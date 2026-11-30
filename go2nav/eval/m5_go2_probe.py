"""M5 (docs/PAPER.md Section 4): Go2-scale frozen foundation encoder probe (robot-scale counterpart of P98a).

    python -m go2nav.eval.m5_go2_probe --corpus data/corpus/lewm_v2 --cache-dir outputs/go2_lifted/cache \
        --out outputs/go2_lifted/m5_go2_probe.json [--encoders pixels,dinov2_s,dinov2_l,dinov3_s,dinov3_l,vjepa21_l]

Evaluates frozen patch tokens on simulated onboard Go2 Genesis corridor frames (`lewm_train` fit, disjoint `test`
including unseen-appearance `transfer` units; labels strictly for scoring):
1. **Linear walker-patch AUROC & recall @ 5% FP** (does the encoder linearly separate walker patches from corridor
   walls/floor on seen and unseen-appearance `transfer` units?).
2. **Unsupervised k-means grouping (`k = 6`, cosine)** (share of visible walkers whose best cluster achieves IoU >= 0.5
   with the walker's projected cylinder patches).
3. **Next-frame temporal correspondence** (share of walker patches at `t` whose nearest cosine patch at `t+1` lands on
   the same walker — VideoSAUR's training target quality — against chance).
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from go2nav.data import lewm_corpus as v1
from go2nav.eval import mover_probe as mp
from go2nav.eval import slot_measures as sm
from go2nav.mazes.sets import MazeSet
from go2nav.sim import kinematic as kin
from go2nav.sim.obstacles import RADIUS_M

HUB = Path(os.path.expanduser('~/.cache/torch/hub'))
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
WALKER_H = .90
CAM_Z = .38


def _walker_patch_masks(pose_7, walkers_xy, geom, grid_h, grid_w):
    """Project visible 3-D walker cylinders (radius 0.175 m, height 0.90 m) onto a `(grid_h, grid_w)` patch grid
    using the exact Go2 primary camera intrinsics (`sm.FOCAL`, 78.323 deg HFOV). Returns list of `(wk, mask, dist)`."""
    out = []
    if not len(walkers_xy):
        return out
    seen = mp.in_view(pose_7, walkers_xy, geom.visible)
    if not seen:
        return out
    yaw = float(v1.planar_yaw(pose_7[3:7]))
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = grid_w/2., grid_h/2.
    fx = grid_w/(2.*math.tan(math.radians(78.323)/2.))
    fy = fx*(grid_h/grid_w)*(640./480.)
    xs = (np.arange(grid_w)+.5)[None]
    ys = (np.arange(grid_h)+.5)[:, None]
    for dist, wk in seen:
        d = walkers_xy[wk]-pose_7[:2]
        bx = c*d[0]+s*d[1]-mp.CAMERA_X_M
        by = -s*d[0]+c*d[1]
        if bx <= .25:
            continue
        u0 = cx-fx*(by/bx)
        du = fx*(RADIUS_M/bx)
        v_top = cy-fy*((WALKER_H-CAM_Z)/bx)
        v_bot = cy-fy*((0.-CAM_Z)/bx)
        m = (xs >= u0-du) & (xs <= u0+du) & (ys >= v_top) & (ys <= v_bot)
        if m.sum() >= 1:
            out.append((wk, m, float(dist)))
    return out


def sample_go2_frames(corpus, cache_dir, split, max_units=50, per_unit=12, seed=0):
    """Sample `(t, t+1)` frame pairs with visible walkers from `train` or `test` units."""
    corpus, cache_dir = Path(corpus), Path(cache_dir)
    sd = np.load(cache_dir/f'{split}_slots.npz', allow_pickle=False)
    units = sd['unit_names'].tolist()
    kinds = sd['unit_kinds'].tolist()
    rng = np.random.default_rng(seed)
    # Keep balanced transfer + non-transfer on test
    if split == 'test':
        tr_i = [i for i, k in enumerate(kinds) if k == 'transfer']
        ot_i = [i for i, k in enumerate(kinds) if k != 'transfer']
        pick = (rng.choice(tr_i, min(max_units//2, len(tr_i)), replace=False).tolist()
                +rng.choice(ot_i, min(max_units-min(max_units//2, len(tr_i)), len(ot_i)), replace=False).tolist())
    else:
        pick = rng.choice(len(units), min(max_units, len(units)), replace=False).tolist()

    samples = []
    for u_i in sorted(pick):
        u_path = corpus/units[u_i]
        meta = json.loads((u_path/'meta.json').read_text())
        frames_mm = np.load(u_path/'frames.npy', mmap_mode='r')
        with np.load(u_path/'steps.npz') as d:
            poses = d['pose']
        with np.load(u_path/'dynamic.npz') as d:
            wxy = d['obstacles_xy']
        geom = kin.Geometry(MazeSet(meta['set'], root=v1.mazes_root(u_path.parents[2])).maze(meta['maze']))
        t_len = min(len(frames_mm), len(poses), len(wxy))
        cand = []
        for t in range(0, t_len-1, 4):
            if np.isfinite(wxy[t]).all() and mp.in_view(poses[t], wxy[t], geom.visible):
                cand.append(t)
        if not cand:
            continue
        chosen = sorted(rng.choice(cand, min(per_unit, len(cand)), replace=False).tolist())
        for t in chosen:
            samples.append(dict(
                img0=np.array(frames_mm[t]), img1=np.array(frames_mm[t+1]),
                pose0=poses[t].copy(), pose1=poses[t+1].copy(),
                wxy0=wxy[t].copy(), wxy1=wxy[t+1].copy(),
                geom=geom, kind=kinds[u_i],
            ))
    return samples


def load_encoder(name, device):
    if name == 'pixels':
        def enc(imgs):
            x = torch.as_tensor(imgs, device=device).float()/255.
            n = len(x)
            return x.view(n, 16, 14, 16, 14, 3).permute(0, 1, 3, 2, 4, 5).reshape(n, 256, 14*14*3)
        return enc, (224, 224), (16, 16)
    if name in ('dinov2_s', 'dinov2_l'):
        arch = 'dinov2_vits14' if name == 'dinov2_s' else 'dinov2_vitl14'
        m = torch.hub.load(str(HUB/'facebookresearch_dinov2_main'), arch, source='local', pretrained=False)
        m.load_state_dict(torch.load(HUB/'checkpoints'/f'{arch}_pretrain.pth', map_location='cpu'))
        m = m.to(device).eval().requires_grad_(False)
        mean = torch.tensor(MEAN, device=device)[:, None, None]
        std = torch.tensor(STD, device=device)[:, None, None]
        def enc(imgs):
            x = torch.as_tensor(imgs, device=device).permute(0, 3, 1, 2).float()/255.
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                return m.forward_features((x-mean)/std)['x_norm_patchtokens'].float()
        return enc, (224, 224), (16, 16)
    if name in ('dinov3_s', 'dinov3_l'):
        tname = 'vit_small_patch16_dinov3.lvd1689m' if name == 'dinov3_s' else 'vit_large_patch16_dinov3.lvd1689m'
        sys.path.insert(0, str(Path.home()/'.cache/go2nav/pylib_timm'))
        import timm
        from safetensors.torch import load_file
        m = timm.create_model(tname.split('.')[0], pretrained=False, num_classes=0, dynamic_img_size=True)
        m.load_state_dict(load_file(str(Path.home()/'.cache/dinov3'/f'timm_{tname}.safetensors')))
        m = m.to(device).eval().requires_grad_(False)
        pfx = m.num_prefix_tokens
        mean = torch.tensor(MEAN, device=device)[:, None, None]
        std = torch.tensor(STD, device=device)[:, None, None]
        def enc(imgs):
            x = torch.as_tensor(imgs, device=device).permute(0, 3, 1, 2).float()/255.
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                return m.forward_features((x-mean)/std)[:, pfx:].float()
        return enc, (256, 256), (16, 16)
    if name == 'vjepa21_l':
        from go2nav.models import vjepa as vj
        e = vj.VJepaEncoder(device=str(device), weights=Path.home()/'.cache/vjepa2_1_vitl_dist_vitG_384.pt',
                            source=Path.home()/'.cache'/f'vjepa2-{vj.SOURCE_COMMIT}')
        mean = torch.tensor(MEAN, device=device)[:, None, None]
        std = torch.tensor(STD, device=device)[:, None, None]
        def enc(imgs):
            x = torch.as_tensor(imgs, device=device).permute(0, 3, 1, 2).float()/255.
            return vj.normalise(e.tokens((x-mean)/std).float())
        return enc, (384, 384), (24, 24)
    raise ValueError(name)


def _resize_batch(imgs, hw):
    h, w = hw
    return np.stack([np.asarray(Image.fromarray(im).resize((w, h), Image.Resampling.BICUBIC)) for im in imgs])


@torch.no_grad()
def _encode_list(enc, imgs, hw, batch=32):
    out = []
    for i in range(0, len(imgs), batch):
        arr = _resize_batch(imgs[i:i+batch], hw)
        out.append(enc(arr).cpu().numpy().astype(np.float32))
    return np.concatenate(out, 0)


def _auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not len(pos) or not len(neg):
        return float('nan'), float('nan')
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores)+1)
    auc = float((ranks[labels == 1].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))
    thr = float(np.quantile(neg, .95))
    rec5 = float((pos > thr).mean())
    return auc, rec5


def _kmeans_cosine(x, k=6, iters=15, seed=0):
    x = x/(np.linalg.norm(x, axis=-1, keepdims=True)+1e-8)
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lbl = (x @ c.T).argmax(1)
        for j in range(k):
            m = lbl == j
            if m.any():
                v = x[m].mean(0)
                c[j] = v/(np.linalg.norm(v)+1e-8)
    return (x @ c.T).argmax(1)


def probe_encoder(name, train_samples, test_samples, device):
    t0 = time.time()
    enc, hw, (gh, gw) = load_encoder(name, device)
    tr_f = _encode_list(enc, [s['img0'] for s in train_samples], hw)
    te_f0 = _encode_list(enc, [s['img0'] for s in test_samples], hw)
    te_f1 = _encode_list(enc, [s['img1'] for s in test_samples], hw)

    # 1. Fit standardised logistic regression on train walker vs background patches (GPU fast Adam)
    tr_x, tr_y = [], []
    for feat, s in zip(tr_f, train_samples):
        ms = _walker_patch_masks(s['pose0'], s['wxy0'], s['geom'], gh, gw)
        if not ms:
            continue
        union = np.zeros((gh, gw), bool)
        for _, m, _ in ms:
            union |= m
        y = union.ravel()
        tr_x.append(feat), tr_y.append(y)
    X_tr = np.concatenate(tr_x, 0)
    Y_tr = np.concatenate(tr_y, 0).astype(np.float32)
    mu, sd = X_tr.mean(0), X_tr.std(0)+1e-6
    Xt = torch.from_numpy((X_tr-mu)/sd).to(device)
    Yt = torch.from_numpy(Y_tr).to(device)
    w = torch.zeros(Xt.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1., max_iter=50)
    pos_w = float((len(Y_tr)-Y_tr.sum())/max(Y_tr.sum(), 1.))
    def closure():
        opt.zero_grad()
        logits = Xt@w+b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, Yt, pos_weight=torch.tensor(pos_w, device=device))+1e-3*(w*w).mean()
        loss.backward()
        return loss
    opt.step(closure)
    w_np, b_np = w.detach().cpu().numpy(), float(b.detach().cpu())

    # 2. Score linear AUROC, k-means grouping IoU >= 0.5, and next-frame correspondence on test (all + transfer)
    def score_subset(idxs):
        sc_all, y_all = [], []
        grp_hits, grp_tot = 0, 0
        corr_hits, corr_tot, chance_sum = 0, 0, 0.
        for i in idxs:
            s = test_samples[i]
            ms0 = _walker_patch_masks(s['pose0'], s['wxy0'], s['geom'], gh, gw)
            ms1 = {wk: m for wk, m, _ in _walker_patch_masks(s['pose1'], s['wxy1'], s['geom'], gh, gw)}
            if not ms0:
                continue
            f0, f1 = te_f0[i], te_f1[i]
            union = np.zeros((gh, gw), bool)
            for _, m, _ in ms0:
                union |= m
            sc_all.append(((f0-mu)/sd)@w_np+b_np)
            y_all.append(union.ravel().astype(np.int32))
            lbl = _kmeans_cosine(f0, k=6, seed=i)
            f0n = f0/(np.linalg.norm(f0, axis=-1, keepdims=True)+1e-8)
            f1n = f1/(np.linalg.norm(f1, axis=-1, keepdims=True)+1e-8)
            nn = (f0n@f1n.T).argmax(1)
            for wk, m0, _ in ms0:
                m0_r = m0.ravel()
                if m0_r.sum() < 2:
                    continue
                best_iou = max(float((m0_r & (lbl == c)).sum()/max((m0_r | (lbl == c)).sum(), 1)) for c in range(6))
                grp_hits += int(best_iou >= .5)
                grp_tot += 1
                if wk in ms1:
                    m1_r = ms1[wk].ravel()
                    idx0 = np.flatnonzero(m0_r)
                    corr_hits += int(m1_r[nn[idx0]].sum())
                    corr_tot += len(idx0)
                    chance_sum += len(idx0)*(m1_r.sum()/len(m1_r))
        auc, rec5 = _auroc(np.concatenate(sc_all), np.concatenate(y_all))
        return dict(
            linear_auroc=round(auc, 4),
            linear_rec_at_5fp=round(rec5, 4),
            grouped_iou50=round(grp_hits/max(grp_tot, 1), 4),
            grouped_n=grp_tot,
            next_frame_match=round(corr_hits/max(corr_tot, 1), 4),
            chance=round(chance_sum/max(corr_tot, 1), 4),
            corr_n=corr_tot,
        )

    all_i = list(range(len(test_samples)))
    tr_i = [i for i, s in enumerate(test_samples) if s['kind'] == 'transfer']
    res = dict(encoder=name, grid=[gh, gw], wall_s=round(time.time()-t0, 1),
               all=score_subset(all_i), transfer=score_subset(tr_i))
    print(f'{name:10s} ({gh}x{gw}, {res["wall_s"]:4.1f}s) | '
          f'all: auc={res["all"]["linear_auroc"]:.3f} rec5={res["all"]["linear_rec_at_5fp"]:.3f} '
          f'grp={100*res["all"]["grouped_iou50"]:4.1f}% corr={100*res["all"]["next_frame_match"]:4.1f}% | '
          f'tr: auc={res["transfer"]["linear_auroc"]:.3f} grp={100*res["transfer"]["grouped_iou50"]:4.1f}% '
          f'corr={100*res["transfer"]["next_frame_match"]:4.1f}%', flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', type=Path, default=Path('data/corpus/lewm_v2'))
    p.add_argument('--cache-dir', type=Path, default=Path('outputs/go2_lifted/cache'))
    p.add_argument('--out', type=Path, default=Path('outputs/go2_lifted/m5_go2_probe.json'))
    p.add_argument('--encoders', default='pixels,dinov2_s,dinov2_l,dinov3_s,dinov3_l,vjepa21_l')
    p.add_argument('--units', type=int, default=60)
    p.add_argument('--per-unit', type=int, default=12)
    a = p.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.80, device)
    train_s = sample_go2_frames(a.corpus, a.cache_dir, 'train', max_units=a.units, per_unit=a.per_unit, seed=1)
    test_s = sample_go2_frames(a.corpus, a.cache_dir, 'test', max_units=a.units, per_unit=a.per_unit, seed=2)
    print(f'Sampled Go2 probe frames: train={len(train_s)}, test={len(test_s)} '
          f'(transfer={sum(s["kind"]=="transfer" for s in test_s)})', flush=True)

    results = {}
    for name in [e.strip() for e in a.encoders.split(',') if e.strip()]:
        results[name] = probe_encoder(name, train_s, test_s, device)
        torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(train_frames=len(train_s), test_frames=len(test_s), encoders=results), indent=1)+'\n')


if __name__ == '__main__':
    main()
