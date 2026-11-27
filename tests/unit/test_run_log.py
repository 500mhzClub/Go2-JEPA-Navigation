"""run_log: the metrics rows (epochs, windows, validation terms), the snapshots in world.pt's form, the validation
cache beside a training cache, and the fixed validation windows."""
import json

import torch

from go2nav.training.run_log import RunLog, fixed_windows, snapshot, val_path


def test_rows_count_windows_and_epochs(tmp_path):
    with RunLog(tmp_path/'m.jsonl', distinct=1000, batch=16, first_step=1) as log:
        log.write(250, dict(pred=torch.tensor(.5), rollout=torch.tensor(1.25)), 3e-4)
        log.write(500, dict(pred=torch.tensor(.4)), 2e-4, dict(val_pred=.45))
    rows = [json.loads(x) for x in (tmp_path/'m.jsonl').read_text().splitlines()]
    assert rows[0]['windows'] == 4000 and rows[0]['epoch'] == 4.0 and rows[0]['pred'] == .5 and rows[0]['lr'] == 3e-4
    assert 'resumed' not in rows[0] and rows[1]['val_pred'] == .45 and 'seconds' in rows[1]


def test_a_resumed_run_says_so_once(tmp_path):
    with RunLog(tmp_path/'m.jsonl', 10, 1, first_step=501) as log:
        log.write(750, {}, 1e-4)
        log.write(1000, {}, 1e-4)
    rows = [json.loads(x) for x in (tmp_path/'m.jsonl').read_text().splitlines()]
    assert rows[0]['resumed'] is True and 'resumed' not in rows[1]


def test_snapshot_loads_as_a_world(tmp_path):
    model = torch.nn.Linear(3, 2)
    snapshot(tmp_path, 2500, dict(a=1), model)
    st = torch.load(tmp_path/'snapshots'/'step002500.pt', weights_only=False)
    assert st['step'] == 2500 and st['config'] == dict(a=1)
    fresh = torch.nn.Linear(3, 2)
    fresh.load_state_dict(st['model'])
    assert torch.equal(fresh.weight, model.weight)
    assert not list((tmp_path/'snapshots').glob('*.tmp'))


def test_val_path(tmp_path):
    (tmp_path/'x_train.npz').write_bytes(b'')
    assert val_path(tmp_path/'x_train.npz') is None
    (tmp_path/'x_val.npz').write_bytes(b'')
    assert val_path(tmp_path/'x_train.npz') == tmp_path/'x_val.npz'
    assert val_path(None) is None and val_path(tmp_path/'x_val.npz') is None


def test_fixed_windows_are_fixed_and_in_range():
    e1, t1 = fixed_windows(5, 100, 20, 64)
    e2, t2 = fixed_windows(5, 100, 20, 64)
    assert torch.equal(e1, e2) and torch.equal(t1, t2)
    assert t1.shape == (64, 20) and t1.min() >= 0 and t1.max() <= 99 and e1.max() < 5
    assert torch.equal(t1[:, 1:]-t1[:, :-1], torch.ones(64, 19, dtype=t1.dtype))
