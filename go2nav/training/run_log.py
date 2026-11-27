"""Run bookkeeping for the world-model trainers (your rule, 27 November: log and checkpoint as a run goes, so no run is
repeated just to see it at another length).

- `RunLog`: a metrics.jsonl row every few steps with the step, the windows seen, the epochs (windows seen over the
  distinct windows in the training cache: windows are drawn at random, so an epoch is a count, not a pass), the
  learning rate, the seconds since this process started (a resumed run restarts the clock and logs `resumed`), and
  every loss term; at validation steps also each term on a fixed set of validation windows (prefix `val_`).
- `snapshot`: the model's weights at a step under snapshots/stepNNNNNN.pt, in world.pt's form, so every bench can
  load a run at any of its snapshot lengths.
- `val_path`: the validation cache beside a training cache (`x_train.npz` to `x_val.npz`), if there is one.
"""
import json
import time
from pathlib import Path

import torch


def val_path(train_path):
    if not train_path:
        return None
    p = Path(str(train_path))
    if '_train' not in p.name:
        return None
    q = p.with_name(p.name.replace('_train', '_val'))
    return q if q.exists() else None


def fixed_windows(episodes, length, window, count=256, seed=0):
    """`count` fixed (episode, start) pairs, the same for every run on a cache: (count,) and (count, window) indices."""
    g = torch.Generator().manual_seed(seed)
    e = torch.randint(0, episodes, (count,), generator=g)
    s = torch.randint(0, length-window+1, (count,), generator=g)
    return e, s[:, None]+torch.arange(window)


class RunLog:
    def __init__(self, path, distinct, batch, first_step):
        self.file = open(path, 'a')
        self.distinct, self.batch, self.start = distinct, batch, time.time()
        self.resumed = first_step > 1

    def write(self, step, terms, lr, extra=None):
        windows = step*self.batch
        row = dict(step=step, windows=windows, epoch=round(windows/self.distinct, 4), lr=float(lr),
                   seconds=round(time.time()-self.start, 1), **({'resumed': True} if self.resumed else {}),
                   **{k: round(float(v.detach() if torch.is_tensor(v) else v), 5) for k, v in terms.items()}, **(extra or {}))
        self.file.write(json.dumps(row)+'\n')
        self.file.flush()
        self.resumed = False

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def snapshot(out, step, config, model):
    folder = Path(out)/'snapshots'
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder/f'step{step:06d}.tmp'
    torch.save(dict(config=config, model=model.state_dict(), step=step), tmp)
    tmp.replace(folder/f'step{step:06d}.pt')
