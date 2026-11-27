"""P100a (docs/dynamic/PLAN.md P100): the scene stream, a world model over frozen DINOv2 patch features.

The first-person view's shift under the robot's action is a field over the whole frame. P99's slot world models
learned it from region slots whose centroids do not follow the view, and predicted the obstacles' moves at a third of
their size. Here every token is a place in the view: the 16 x 16 DINOv2 ViT-S/14 grid pooled 2 x 2 to 8 x 8 (`pool`),
64 tokens a frame, each feature standardised over the training split.

- In: one linear layer (features -> latent) per token.
- The predictor is the slot world model's (`models.lewm.ARPredictor`): block-causal over the history's frames, an
  embedding for each grid place, every token conditioned on its frame's action by AdaLN-zero.
- Out: one linear layer back to the features, zero-initialised and added to the token's last value, so the model starts
  as holding still.
- `losses`: L1, teacher-forced over the history and rolled out, on the standardised features.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from go2nav.models.lewm import ARPredictor, Embedder


@dataclass
class PatchWorldConfig:
    feature_dim: int = 384
    grid: int = 8                 # tokens a side
    latent: int = 128
    history: int = 4
    depth: int = 4
    heads: int = 4
    head_dim: int = 16
    mlp: int = 256
    action_dim: int = 3

    def to_dict(self):
        return asdict(self)


def pool(features, grid=8):
    """Patch features on a square grid (..., G * G, D) to (..., grid * grid, D), each token the mean of a block of
    (G / grid)^2 patches. Works on numpy arrays and tensors; patches are row-major (row * G + column)."""
    *lead, n, d = features.shape
    side = int(round(n**.5))
    if side*side != n or side % grid:
        raise ValueError(f'{n} patches do not pool to a {grid} x {grid} grid')
    k = side//grid
    return features.reshape(*lead, grid, k, grid, k, d).mean((-4, -2)).reshape(*lead, grid*grid, d)


class PatchWorldModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.inp = nn.Linear(c.feature_dim, c.latent)
        self.action_encoder = Embedder(c.action_dim, 10, c.latent, 4)
        self.predictor = ARPredictor(num_frames=c.history, depth=c.depth, heads=c.heads, dim_head=c.head_dim,
                                     mlp_dim=c.mlp, dim=c.latent, tokens=c.grid**2)
        self.out = nn.Linear(c.latent, c.feature_dim)
        nn.init.zeros_(self.out.weight)                    # residual: starts as a copy of the last frame
        nn.init.zeros_(self.out.bias)

    def predict(self, z, actions):
        """Standardised features (B, T, N, D) and actions (B, T, A), frame t's action leading to t + 1, to the predicted
        next features at every frame (B, T, N, D)."""
        return z+self.out(self.predictor(self.inp(z), self.action_encoder(actions)))

    def rollout(self, z, actions, steps):
        """The history's features (B, n, N, D) and n - 1 + steps actions to the next `steps` frames, each fed back."""
        n = self.config.history
        if z.size(1) != n or actions.size(1) < n-1+steps:
            raise ValueError(f'{n} history frames and {n-1+steps} actions required')
        sequence, predicted = z, []
        for k in range(steps):
            nxt = self.predict(sequence[:, -n:], actions[:, k:k+n])[:, -1:]
            predicted.append(nxt)
            sequence = torch.cat((sequence, nxt), 1)
        return torch.cat(predicted, 1)


def losses(world, z, actions, rollout_steps):
    """A window of standardised features (B, n + rollout_steps, N, D) and its actions (B, n + rollout_steps - 1, A) to
    the teacher-forced (`pred`, frames 1..n from 0..n-1) and rolled-out (`rollout`, frames n.. from the history) L1
    errors; `world` = their sum. The targets carry no gradient."""
    n = world.config.history
    target = z.detach()
    pred = world.predict(z[:, :n], actions[:, :n])
    rolled = world.rollout(z[:, :n], actions, rollout_steps)
    terms = dict(pred=(pred-target[:, 1:n+1]).abs().mean(), rollout=(rolled-target[:, n:n+rollout_steps]).abs().mean())
    terms['world'] = terms['pred']+terms['rollout']
    return terms
