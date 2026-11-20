"""P55: registered egocentric frames, the classical moving-camera route (docs/dynamic/PLAN.md P55).

A moving camera makes every slot's attention, locality, forecast and mask work in coordinates that shift each frame;
with a still camera the slot recipe trains well (P52a). So each window of egocentric frames is registered to its first
frame (the anchor) before the slot model sees it, using the view's motion from the robot's own actions (in the toy the
view moves by minus the robot's step; no labels): static content then stays put, and only what moves on its own moves.
The slot model is unchanged; its positions are converted back to each frame's own view for everything downstream.

- `view_shifts(between)`: the anchor's view to each frame's, (B, T, 2) px: 0 at the anchor, minus the summed actions.
- `register(pixels, shifts)`: each frame sampled at x + its shift, so it lines up with the anchor; what the frame does
  not cover is black ([-1]) and marked invalid.
- `Registered(model)`: the slot model behind registration, with the slot model's call; positions come out in each
  frame's view. A carried state's positions are in its own frame's view, as the outputs are.
"""
import torch
from torch.nn import functional as F

from go2nav.models.object_slots import grid


def view_shifts(between):
    """Actions between consecutive frames (B, T - 1, 2) to the view shift from the first frame to each, (B, T, 2)."""
    b = between.shape[0]
    return torch.cat((torch.zeros(b, 1, 2, device=between.device, dtype=between.dtype), -between.cumsum(1)), 1)


def register(pixels, shifts):
    """Frames (B, T, C, H, W) in [-1, 1] and view shifts (B, T, 2) px to registered frames and their validity
    (B, T, 1, H, W): frame t sampled at x + shift_t, black and invalid where frame t does not reach."""
    b, t, c, h, w = pixels.shape
    at = ((grid(h, pixels.device)[None, None]+shifts[:, :, None])/h*2-1).view(b*t, h, w, 2)
    moved = F.grid_sample(pixels.flatten(0, 1).float()+1, at, mode='bilinear', padding_mode='zeros', align_corners=False)-1
    valid = F.grid_sample(torch.ones_like(pixels[:, :, :1]).flatten(0, 1).float(), at, mode='bilinear',
                          padding_mode='zeros', align_corners=False)
    return moved.unflatten(0, (b, t)), (valid > .999).float().unflatten(0, (b, t))


class Registered(torch.nn.Module):
    """The slot model `inner` behind registration: called as the slot model is, positions out in each frame's view."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.config = inner, inner.config

    def forward(self, pixels, actions, generator=None, state=None, initial=None, predictions=False):
        between = actions if state is None else actions[:, 1:]
        shifts = view_shifts(between.float())
        registered, valid = register(pixels, shifts)
        if state is not None:                     # the state's positions, in its own frame's view, to the anchor's
            slots, positions, *rest = state
            state = (slots, positions-actions[:, 0].float()[:, None], *rest)
        out = self.inner(registered, actions, generator, state, initial, predictions)
        slots, positions, attention, mass = out[:4]
        self.last_scales = getattr(self.inner, 'last_scales', None)
        self.last_registered = (registered, valid, shifts, positions)
        return (slots, positions+shifts[:, :, None], attention, mass)+tuple(out[4:])

    def masks(self, slots, positions, attention):
        return self.inner.masks(slots, positions, attention)          # attention masks: in the anchor's frame
