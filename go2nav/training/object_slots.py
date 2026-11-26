"""P38's slots (docs/dynamic/PLAN.md P38): `models.object_slots.ObjectSlots` trained on windows of the hard toy.

    python -m go2nav.training.object_slots train --data ROOT --out DIR [--seed S] [--set k=v ...]

A step draws `batch` windows of `window` frames (and their actions) from the interactive training split, from (seed,
step). The slots run through each window, carried frame to frame; frames 1.. are each rebuilt from frame 0 (gaps 1 to
`window` - 1, as P37's pairs). The loss is the rebuilt frames' mean squared pixel error plus `mask_weight` times the
masks' mean over the window's frames (P37's weight), plus `boundary_weight` times the slots' boundary (`boundary`,
P38c round 2), plus `sharing_weight` times each pixel's sharing between slots (`sharing`, P38d), plus `slot_cost_weight` times a
smooth count of the slots in use (`slot_cost`, P38j), plus `latent_weight` times the world model's latent
prediction loss (`latent_loss`, P39): the predictor's forecast of each frame's slots against what slot attention then
settles on, the target without gradient. Adam with warm-up then cosine, gradients clipped at `clip`,
float32, on the GPU. DIR/checkpoint.pt every `checkpoint_every` steps (rerunning resumes); at the end DIR/slots.pt.
No labels are read: only the frames and the actions.

With `carried` (P38i), the slots are trained as they are run and measured, carried through whole episodes: each sweep
draws `batch` episodes and walks them from frame 0 in consecutive windows of `window` frames (`sweep`), each window's
slots continuing from the last window's (detached at the boundary: truncated backpropagation through time), fresh
slots only at an episode's frame 0. A step costs the same as a drawn window; on resuming, a new sweep starts.
`start_from` (P38k) begins from a trained run's slots.pt (the same model settings), the optimiser afresh.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from go2nav.data import reactive_balls as data
from go2nav.models.lewm import SIGReg
from go2nav.models.object_slots import ObjectSlots, SlotConfig
from go2nav.models.registration import register, view_shifts
from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, WorldPrior, raw_world_losses, world_losses
from go2nav.training.balls import schedule, to_pixels

DEFAULTS = dict(steps=10000, batch=16, window=9, lr=4e-4, warmup=1000, clip=1., mask_weight=.02, boundary_weight=0.,
                sharing_weight=0., both_ways=False,
                in_use_px=14.,
                carried=False, slot_cost_weight=0., start_from=None, start_allow=(), latent_weight=0.,
                world_weight=0., world={}, world_lr=3e-4, world_rollout=8, sigreg_weight=.09, sigreg_projections=128,
                position_weight=0., world_detach=False, position_by_spread=False, frozen_slots=False, world_from=None,
                world_through='all', world_prior=None, register_input=False, still_windows=False, min_visible=0,
                log_every=250, checkpoint_every=2000, keep_checkpoints=False, memory_fraction=.5, policy='interactive',
                zero_actions=False, keep_weight=0., keep_ramp=1000, model={})


def sweep(length, window):
    """P38i: the first frames of an episode's consecutive windows, from frame 0, while a whole window fits."""
    return list(range(0, length-window+1, window))


def start_from(model, path, allow=()):
    """P38k: a trained run's slots.pt as the starting point; the optimiser and schedule start afresh. Its model
    settings (missing ones at their defaults) must be this run's, except those named in `allow` (P38l: a setting that
    changes behaviour but adds no parameters, such as `cma_alpha`)."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    theirs, ours = SlotConfig(**state['config']).to_dict(), model.config.to_dict()
    differ = {k for k in ours if theirs[k] != ours[k]}-set(allow)
    if differ:
        raise ValueError(f'{path} was trained with other model settings: {sorted(differ)}')
    model.load_state_dict(state['model'])
    return state.get('step')


def windows(frames, actions, e, s, length):
    """Episodes e (B,) from frames s (B,): pixels (B, length, 3, H, W) and actions (B, length - 1, 2)."""
    t = s[:, None]+torch.arange(length, device=s.device)
    return to_pixels(frames[e[:, None], t]), actions[e[:, None], t[:, :-1]]


def boundary(masks, size):
    """P38c round 2: the slots' masks (B, T, 1 + K, N), the nothing's first, to their boundary: each slot's mask's
    absolute change between neighbouring pixels, sideways and up-down, summed over the slots and averaged over pixels
    and frames. A disc split between two slots adds a cut through it; two separate discs in one slot add nothing."""
    a = masks[:, :, 1:].unflatten(-1, (size, size)).float()
    edges = (a[..., 1:, :]-a[..., :-1, :]).abs().sum((-2, -1))+(a[..., :, 1:]-a[..., :, :-1]).abs().sum((-2, -1))
    return edges.sum(-1).mean()/(size*size)


def sharing(masks, eps=1e-8):
    """P38d: the slots' masks (B, T, 1 + K, N), the nothing's first, to each pixel's sharing between slots: the
    entropy of its slot mass's split among the slots (the nothing left out), weighted by that mass, averaged over pixels
    and frames. One slot holding a pixel costs nothing, two at a half each ln 2 times the mass; a slot holding two
    separate discs, or an empty slot, costs nothing."""
    a = masks[:, :, 1:].float()
    total = a.sum(2, keepdim=True)
    p = a/(total+eps)
    return (total[:, :, 0]*-(p*(p+eps).log()).sum(2)).mean()


def slot_cost(mass):
    """P38j: a smooth count of the slots in use, from each slot's mass (B, T, K) px: the sum over the slots of
    log(1 + mass), averaged over frames. Concave, so one slot holding a disc costs less than two holding half each
    (log 39 against 2 log 20); an empty slot costs nothing. In the spirit of AdaSlot's cost on the number of slots kept
    (Fan et al., CVPR 2024); merging objects that move differently is charged by the moving layers' rebuilding."""
    return torch.log1p(mass.float()).sum(-1).mean()


def latent_loss(forecast, slots, positions, mass):
    """P39: the world model's latent prediction loss. The predictor's forecast for each frame (slots (B, T, K, D),
    positions (B, T, K, 2), has (T,)) against the slots and positions slot attention then settles on in that frame,
    which get no gradient (the JEPA's target). Each part's squared error is divided by the target's own spread, so the
    vector and the position weigh alike, and each slot is weighted by the mass it holds (B, T, K), so empty slots do
    not count. Zero when every forecast is exact."""
    fs, fp, has = forecast
    if not bool(has.any()):
        return slots.new_zeros(())
    ts, tp, w = slots[:, has].detach(), positions[:, has].detach(), mass[:, has].detach()
    vector = (fs[:, has]-ts).square().mean(-1)/(ts.var()+1e-8)
    place = (fp[:, has]-tp).square().mean(-1)/(tp.var()+1e-8)
    return (w*(vector+place)).sum()/(w.sum()+1e-8)


def losses(model, pixels, actions, mask_weight, generator=None, initial=None, boundary_weight=0., sharing_weight=0.,
           both_ways=False, state=None, slot_cost_weight=0., latent_weight=0., world=None, world_weight=0.,
           sigreg=None, sigreg_weight=.09, world_rollout=8, position_weight=0., world_detach=False,
           position_by_spread=False, frozen_slots=False, world_through='all', register_input=False, keep_weight=0.):
    """`state` (P38i): the last window's slots, positions and scales, detached; `actions` (B, T, 2) then holds the one
    before each frame. The terms include `carry`, this window's last slots, positions and scales, detached."""
    grad = torch.is_grad_enabled()
    shifts = None
    if register_input:                               # P55: the window registered to its first frame (models.registration)
        shifts = view_shifts((actions if state is None else actions[:, 1:]).float())
        pixels, reg_valid = register(pixels, shifts)
        if state is not None:                        # the carried state, in its own frame's view, to the anchor's
            state = (state[0], state[1]-actions[:, 0].float()[:, None], *state[2:])
    torch.set_grad_enabled(grad and not frozen_slots)          # P42: the slots frozen, only the world model learns (fast)
    out = model(pixels, actions, generator, state=state, initial=initial, predictions=bool(latent_weight))
    slots, positions, attention, mass = out[:4]
    masks = model.masks(slots, positions, attention)
    mass = masks[:, :, 1:].sum(-1)
    rebuild_with = model.rebuild if model.config.rebuild == 'paste' else (            # P38h: moving layers
        lambda p, m, reverse=False: model.move(p, m, positions, reverse))
    if both_ways:                                   # P38f: t from s and s from t, the mean of the two
        rebuilt, m, back = rebuild_with(pixels, masks, reverse=True)
        if register_input:                           # P55: only where both frames are covered after registration
            both = reg_valid[:, 1:]*reg_valid[:, :1]
            def masked(a, b, v):
                return ((a-b).square()*v).sum()/(v.sum()*a.shape[2]).clamp(min=1)
            rebuild = (masked(rebuilt, pixels[:, 1:].float(), both)+masked(back, pixels[:, :1].float().expand_as(back), both))/2
        elif model.config.drop_entering and getattr(model, 'last_valid', None) is not None:   # P53: only where s reaches
            def masked(a, b, v):
                return ((a-b).square()*v).sum()/(v.sum()*a.shape[2]).clamp(min=1)
            rebuild = (masked(rebuilt, pixels[:, 1:].float(), model.last_valid)
                       + masked(back, pixels[:, :1].float().expand_as(back), model.last_valid_back))/2
        else:
            rebuild = (F.mse_loss(rebuilt, pixels[:, 1:].float())+F.mse_loss(back, pixels[:, :1].float().expand_as(back)))/2
    else:
        rebuilt, m = rebuild_with(pixels, masks)
        rebuild = F.mse_loss(rebuilt, pixels[:, 1:].float())
    cover = m.mean()
    if shifts is not None:                           # P55: positions in each frame's own view from here on
        positions = positions+shifts[:, :, None]
    terms = dict(rebuild=rebuild, cover=cover, mass=mass, positions=positions,
                 carry=(slots[:, -1].detach(), positions[:, -1].detach(), getattr(model, 'last_scales', None)))
    loss = rebuild+mask_weight*cover
    if boundary_weight:
        terms['boundary'] = boundary(masks, model.config.size)
        loss = loss+boundary_weight*terms['boundary']
    if sharing_weight:
        terms['sharing'] = sharing(masks)
        loss = loss+sharing_weight*terms['sharing']
    if slot_cost_weight:                             # P38j
        terms['slot_cost'] = slot_cost(mass)
        loss = loss+slot_cost_weight*terms['slot_cost']
    if getattr(model.config, 'keep_gate', False):    # P97e: AdaSlot's cost, the slots kept a frame
        terms['kept'] = model.last_keep.sum(-1).mean()
        terms['keep_probability'] = model.last_keep_probability.detach().mean()
        if keep_weight:
            loss = loss+keep_weight*terms['kept']
    if latent_weight:                                # P39: the world model's loss
        terms['latent'] = latent_loss(out[4], slots, positions, mass)
        loss = loss+latent_weight*terms['latent']
    torch.set_grad_enabled(grad)
    if world is not None and world_weight:           # P40: the JEPA world model on the slots, trained jointly
        between = actions if state is None else actions[:, 1:]        # the action between each pair of frames
        given = (slots.detach(), positions.detach(), mass.detach()) if world_detach else (slots, positions, mass)
        if world_through == 'positions':             # P42c: the JEPA loss reaches the slot model only through positions
            given = (slots.detach(), positions, mass.detach())
        if world.config.raw_slots:                   # SlotFormer's way: the raw slot states, no projector or SIGReg
            terms.update(raw_world_losses(world, *given, between, world_rollout))
            loss = loss+world_weight*terms['world']
        else:
            terms.update(world_losses(world, *given, between, sigreg, sigreg_weight, world_rollout, generator,
                                      position_weight, position_by_spread))    # P40b: detached, the slots are not reshaped
            loss = loss+world_weight*terms['world']+terms['head']
    return loss, terms


def train(root, out, seed=0, overrides=None):
    cfg = DEFAULTS | (overrides or {})
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run_seed = 2026111838+seed
    torch.manual_seed(run_seed)
    config = SlotConfig(**cfg['model'])
    model = ObjectSlots(config).to(device)
    frames, labels, _ = data.load(root, cfg['policy'], 'train', 't2', mmap=False)
    frames = torch.from_numpy(frames).to(device)
    actions = torch.from_numpy(labels['actions'].astype(np.float32)).to(device)
    if cfg['zero_actions']:                          # P97c: the first-person commands (3) do not fit the Carry's (2)
        actions = torch.zeros(*actions.shape[:-1], 2, device=device)
    episodes, length = frames.shape[:2]
    still_starts = None
    if cfg['still_windows']:                         # P56: the (episode, start) of every window with every action zero
        still = actions.norm(dim=-1) < 1e-6                                              # (E, T - 1)
        run = still.unfold(1, cfg['window']-1, 1).all(-1)                                # (E, T - window + 1)
        if cfg['min_visible']:                       # P57, a diagnosis: labels choose windows dense in obstacles
            seen = torch.from_numpy(((labels['visible'] > .5) & labels['active'][:, None]).sum(-1)).to(device)
            run &= seen.unfold(1, cfg['window'], 1).min(-1).values >= cfg['min_visible']
        still_starts = run.nonzero()
        print(f'still windows: {len(still_starts)} of {run.numel()} ({len(still_starts)/run.numel():.1%})', flush=True)
    if cfg['start_from'] and not (out/'checkpoint.pt').exists():     # P38k: bind first (a fresh-window run), then carry
        start_from(model, cfg['start_from'], cfg['start_allow'])
    if cfg['world_prior']:                           # P45: a frozen JEPA world model as the tracker's motion prior
        given = torch.load(cfg['world_prior'], map_location='cpu', weights_only=False)
        prior_world = SlotWorldModel(SlotWorldConfig(**given['config'])).to(device)
        prior_world.load_state_dict(given['model'])
        prior_world.eval()
        prior = WorldPrior(model.carry, prior_world)       # replaces the Carry's forward; names unchanged
    world, sigreg, world_config = None, None, None
    if cfg['world_weight']:                          # P40: its own learning rate (Q3's), the slots fine-tuned at `lr`
        world_config = SlotWorldConfig(**(dict(slot_dim=config.dim, slots=config.slots, size=config.size)|cfg['world']))
        world = SlotWorldModel(world_config).to(device)
        sigreg = SIGReg(num_proj=cfg['sigreg_projections']).to(device)
        if cfg['world_from'] and not (out/'checkpoint.pt').exists():   # P42b: begin from a trained world model
            given = torch.load(cfg['world_from'], map_location='cpu', weights_only=False)
            assert given['config'] == world_config.to_dict(), (given['config'], world_config.to_dict())
            world.load_state_dict(given['model'])
    groups = [dict(params=list(model.parameters()), lr=cfg['lr'])]
    if world is not None:
        groups.append(dict(params=[q for q in world.parameters() if q.requires_grad], lr=cfg['world_lr']))
    optimiser = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(cfg['warmup'], cfg['steps']))
    step, checkpoint, metrics = 0, out/'checkpoint.pt', out/'metrics.jsonl'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        if world is not None:
            world.load_state_dict(state['world'])
        optimiser.load_state_dict(state['optimiser'])
        scheduler.load_state_dict(state['scheduler'])
        step = state['step']
        if metrics.exists():
            rows = [r for r in metrics.read_text().splitlines() if json.loads(r).get('step', 0) <= step]
            metrics.write_text(''.join(r+'\n' for r in rows))
    (out/'config.json').write_text(json.dumps(dict(train=cfg, model=config.to_dict(), seed=seed, run_seed=run_seed,
                                                   world=world_config.to_dict() if world_config else None), indent=1))
    log, started = metrics.open('a'), time.time()
    model.train()
    if world is not None:
        world.train()
    starts, at, carried = sweep(length, cfg['window']), None, None      # P38i: the sweep's place and the slots carried
    while step < cfg['steps']:
        g = torch.Generator(device=device).manual_seed(run_seed*10_000_000+step)
        if not cfg['carried'] and cfg['still_windows']:   # P56: only windows in which the agent stands still
            pick = still_starts[torch.randint(0, len(still_starts), (cfg['batch'],), generator=g, device=device)]
            pixels, acts = windows(frames, actions, pick[:, 0], pick[:, 1], cfg['window'])
        elif not cfg['carried']:
            e = torch.randint(0, episodes, (cfg['batch'],), generator=g, device=device)
            s = torch.randint(0, length-cfg['window']+1, (cfg['batch'],), generator=g, device=device)
            pixels, acts = windows(frames, actions, e, s, cfg['window'])
        else:
            at = 0 if at is None or at+1 >= len(starts) else at+1
            if at == 0:                                    # a new sweep: new episodes, fresh slots at frame 0
                e, carried = torch.randint(0, episodes, (cfg['batch'],), generator=g, device=device), None
            s = torch.full_like(e, starts[at])
            pixels, acts = windows(frames, actions, e, s, cfg['window'])
            if carried is not None:                        # the action before each frame, the first from the last window
                acts = torch.cat((actions[e, s-1][:, None], acts), 1)
        loss, terms = losses(model, pixels, acts, cfg['mask_weight'], g, boundary_weight=cfg['boundary_weight'],
                             sharing_weight=cfg['sharing_weight'], both_ways=cfg['both_ways'],
                             state=carried if cfg['carried'] else None, slot_cost_weight=cfg['slot_cost_weight'],
                             latent_weight=cfg['latent_weight'], world=world, world_weight=cfg['world_weight'],
                             sigreg=sigreg, sigreg_weight=cfg['sigreg_weight'], world_rollout=cfg['world_rollout'],
                             position_weight=cfg['position_weight'], world_detach=cfg['world_detach'],
                             position_by_spread=cfg['position_by_spread'], frozen_slots=cfg['frozen_slots'],
                             world_through=cfg['world_through'], register_input=cfg['register_input'],
                             keep_weight=cfg['keep_weight']*min(1., step/max(1, cfg['keep_ramp'])))
        if cfg['carried']:
            carried = terms['carry']
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([q for g in optimiser.param_groups for q in g['params']], cfg['clip'])
        optimiser.step()
        scheduler.step()
        step += 1
        if step % cfg['log_every'] == 0:
            mass = terms['mass'].detach()
            log.write(json.dumps(dict(
                step=step, loss=round(float(loss.detach()), 6), rebuild=round(float(terms['rebuild'].detach()), 6),
                mask_mean=round(float(terms['cover'].detach()), 5), grad_norm=round(float(norm), 4),
                boundary=round(float(terms['boundary'].detach()), 5) if 'boundary' in terms else None,
                sharing=round(float(terms['sharing'].detach()), 6) if 'sharing' in terms else None,
                slot_cost=round(float(terms['slot_cost'].detach()), 4) if 'slot_cost' in terms else None,
                latent=round(float(terms['latent'].detach()), 5) if 'latent' in terms else None,
                **({k: round(float(terms[k].detach()), 5) for k in ('world', 'pred', 'rollout', 'sigreg', 'head', 'position')
                    if k in terms} if 'world' in terms else {}),
                **({k: round(float(terms[k].detach()), 4) for k in ('kept', 'keep_probability')} if 'kept' in terms else {}),
                in_use=round(float((mass >= cfg['in_use_px']).float().sum(-1).mean()), 3),
                largest_px=round(float(mass.max(-1).values.mean()), 2),
                profile=[round(float(v), 3) for v in model.attention.profile.detach()[::8]],
                lr=scheduler.get_last_lr()[0], steps_per_s=round(cfg['log_every']/(time.time()-started), 2)))+'\n')
            log.flush()
            started = time.time()
        if step % cfg['checkpoint_every'] == 0 and step < cfg['steps']:
            partial = checkpoint.with_suffix('.partial')
            torch.save(dict(model=model.state_dict(), optimiser=optimiser.state_dict(), scheduler=scheduler.state_dict(),
                            step=step, world=world.state_dict() if world is not None else None), partial)
            os.replace(partial, checkpoint)
            if cfg['keep_checkpoints']:                    # P38b: each kept under its step, for readings on the way
                torch.save(dict(config=config.to_dict(), model=model.state_dict(), step=step), out/f'slots_step{step}.pt')
                if world is not None:
                    torch.save(dict(config=world_config.to_dict(), model=world.state_dict(), step=step),
                               out/f'world_step{step}.pt')
    torch.save(dict(config=config.to_dict(), model=model.state_dict(), step=step), out/'slots.pt')
    if world is not None:
        torch.save(dict(config=world_config.to_dict(), model=world.state_dict(), step=step), out/'world.pt')
    print(f'done: {out}/slots.pt at step {step}', flush=True)


def load(path, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = ObjectSlots(SlotConfig(**state['config'])).to(device)
    model.load_state_dict(state['model'])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--set', action='append', default=[], help='key=value (a DEFAULTS key; the value parsed as JSON)')
    args = parser.parse_args()
    overrides = {k: json.loads(v) for k, v in (s.split('=', 1) for s in args.set)}
    train(args.data, args.out, args.seed, overrides)


if __name__ == '__main__':
    main()
