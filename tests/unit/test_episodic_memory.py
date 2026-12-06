"""Unit tests for the Zero-Grid Episodic Latent-Memory Value Transformer (`ELM-V`)."""
import math
import torch

from go2nav.models.episodic_memory import (
    EpisodicLatentMemoryValue,
    EpisodicMemoryConfig,
    rotate_ring_tokens,
    sample_ray_tokens,
)


def test_rotate_ring_tokens_exact_so2_alignment():
    # 36 sectors covering [-pi, +pi) in steps of +10 deg: idx 18 = 0 deg (ahead), idx 27 = +90 deg (left/north)
    z = torch.zeros((1, 1, 36, 4))
    z[0, 0, 18, :] = 1.0                                               # feature dead-ahead in keyframe body frame
    # Keyframe faced +90 deg relative to current reference frame -> feature must appear at +90 deg (idx 27)
    delta_yaw = torch.tensor([[math.pi / 2.0]])
    z_al = rotate_ring_tokens(z, delta_yaw)
    assert torch.allclose(z_al[0, 0, 27], torch.ones(4), atol=1e-5)
    assert float(z_al[0, 0, 18].abs().max()) < 1e-5

    # Fractional 5-deg rotation splits weight 50/50 across adjacent sectors
    z_half = rotate_ring_tokens(z, torch.tensor([[math.radians(5.0)]]))
    assert torch.allclose(z_half[0, 0, 18], torch.full((4,), 0.5), atol=1e-4)
    assert torch.allclose(z_half[0, 0, 19], torch.full((4,), 0.5), atol=1e-4)


def test_elm_v_bounds_mask_isolation_and_grad():
    torch.manual_seed(0)
    cfg = EpisodicMemoryConfig(d_model=96, n_heads=4, n_enc_layers=2, n_dec_layers=1)
    model = EpisodicLatentMemoryValue(cfg).eval()

    bsz, n_mem, n_q = 2, 10, 16
    mem_z = torch.randn(bsz, n_mem, 36, 128)
    mem_xy = torch.randn(bsz, n_mem, 2) * 2.0
    mem_yaw = torch.randn(bsz, n_mem)
    mem_mask = torch.ones(bsz, n_mem, dtype=torch.bool)
    mem_mask[:, 6:] = False
    goal_xy = torch.randn(bsz, 2) * 3.0
    query_xy = torch.randn(bsz, n_q, 2) * 2.5

    out1 = model(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, query_xy)
    # 1. Exact Euclidean lower bound: V_hat >= ||q - g||_2
    euclid = torch.linalg.norm(query_xy - goal_xy[:, None, :], dim=-1)
    assert (out1['value_m'] >= euclid - 1e-5).all()

    # 2. Zero leakage from padded memory slots
    mem_z_mut = mem_z.clone()
    mem_xy_mut = mem_xy.clone()
    mem_z_mut[:, 6:] = torch.randn_like(mem_z_mut[:, 6:]) * 50.0
    mem_xy_mut[:, 6:] = 999.0
    out2 = model(mem_z_mut, mem_xy_mut, mem_yaw, mem_mask, goal_xy, query_xy)
    assert torch.allclose(out1['value_m'], out2['value_m'], atol=1e-5)
    assert torch.allclose(out1['wall_logit'], out2['wall_logit'], atol=1e-5)

    # 3. Clean gradient flow through all parameters
    model.train()
    out3 = model(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, query_xy)
    loss = out3['value_m'].mean() + out3['wall_logit'].mean() + out3['free_logit'].mean()
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) == sum(1 for _ in model.parameters())
    assert min(grads) > 0.0


def test_ray_indexed_elm_v_so2_invariance_and_mask_isolation():
    torch.manual_seed(1)
    # Verify sample_ray_tokens picks exact body-frame sector regardless of global rotation!
    rf = torch.zeros((1, 1, 36, 4))
    rf[0, 0, 18, :] = 3.0                                              # dead-ahead (body az=0)
    rf[0, 0, 27, :] = 7.0                                              # body left (+90 deg)
    src_xy = torch.tensor([[[0.0, 0.0]]])
    src_yaw = torch.tensor([[math.pi / 2.0]])                          # robot facing +Y (north)
    # Target straight north (0, 1.3) -> body az=0 -> idx 18 -> feature 3.0!
    # Target west (-1.0, 0.3) -> body left (+90 deg from mount (0, 0.3)) -> idx 27 -> feature 7.0!
    dst_xy = torch.tensor([[[0.0, 1.3], [-1.0, 0.3]]])
    out = sample_ray_tokens(rf, src_xy, src_yaw, dst_xy, ring_mount_m=0.30)
    assert torch.allclose(out[0, 0, 0, :4], torch.full((4,), 3.0), atol=1e-4)
    assert torch.allclose(out[0, 1, 0, :4], torch.full((4,), 7.0), atol=1e-4)

    # Full ray-indexed ELM-V mask isolation + gradient flow
    cfg = EpisodicMemoryConfig(d_model=96, n_heads=4, n_enc_layers=2, n_dec_layers=1, use_ray_index=True)
    model = EpisodicLatentMemoryValue(cfg).eval()
    bsz, n_mem, n_q = 2, 8, 12
    mem_z = torch.randn(bsz, n_mem, 36, 128)
    mem_xy = torch.randn(bsz, n_mem, 2) * 2.0
    mem_yaw = torch.randn(bsz, n_mem)
    mem_mask = torch.ones(bsz, n_mem, dtype=torch.bool)
    mem_mask[:, 5:] = False
    goal_xy = torch.randn(bsz, 2) * 3.0
    query_xy = torch.randn(bsz, n_q, 2) * 2.5

    o1 = model(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, query_xy)
    mem_z2, mem_xy2 = mem_z.clone(), mem_xy.clone()
    mem_z2[:, 5:] = 99.0
    mem_xy2[:, 5:] = -99.0
    o2 = model(mem_z2, mem_xy2, mem_yaw, mem_mask, goal_xy, query_xy)
    assert torch.allclose(o1['value_m'], o2['value_m'], atol=1e-5)
    assert torch.allclose(o1['wall_logit'], o2['wall_logit'], atol=1e-5)

    model.train()
    o3 = model(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, query_xy)
    (o3['value_m'].mean() + o3['wall_logit'].mean() + o3['free_logit'].mean()).backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) == sum(1 for _ in model.parameters())
    assert min(grads) > 0.0


def test_elm_hjepa_planner_is_zero_map_zero_grid_zero_heuristics():
    import numpy as np
    from go2nav.planning.elm_hjepa import ELMHJEPAPlanner

    class _StubELM:
        def total_risk(self, xy, yaw, start_xy=None, start_yaw=None):
            pb = (xy[..., 0] > 0.6).astype(np.float64)
            ps = (xy[..., 0] > 0.4).astype(np.float64)
            gp = np.clip(0.6 - xy[..., 0], 0.0, 2.5)
            return pb, ps, gp, (xy[..., 0] > 0.6)

        def belief_value(self, cur_xy, cur_yaw, target_xy, query_xy):
            v = np.linalg.norm(query_xy - target_xy[None], axis=-1)
            return v, np.zeros(len(query_xy), dtype=np.float32)

    planner = ELMHJEPAPlanner(horizon_s=6.4, seed=0, model=_StubELM())
    assert not hasattr(planner, 'fields')
    assert not hasattr(planner, 'geometry')
    assert not hasattr(planner, 'topo')

    snap = dict(xy=np.array([0.0, 0.0]), yaw=0.0, executed=np.zeros(3))
    tape, info = planner.plan(snap, np.array([3.0, 0.0]))
    assert tape.shape == (4, 3)
    assert not info['breached']
    assert info['proposals'] >= 70


def test_elm_hjepa_planner_rejects_wall_tunneling_and_preserves_spatial_memory():
    import numpy as np
    from go2nav.planning.elm_hjepa import ELMHJEPAModel, ELMHJEPAPlanner

    class _WallTunnelStub:
        def total_risk(self, xy, yaw, start_xy=None, start_yaw=None):
            # Simulate L2 breach blind spot (zero H-JEPA breach everywhere)
            z = np.zeros(xy.shape[:2], dtype=np.float64)
            return z, z, np.full_like(z, 1.5), np.zeros(xy.shape[:2], dtype=bool)

        def belief_value(self, cur_xy, cur_yaw, target_xy, query_xy):
            # Vertical wall at x in [0.9, 1.2]: endpoint at x=2.0 has p_wall=0 & low value,
            # while mid-trajectory waypoints at x in [0.9, 1.2] have p_wall=0.95!
            v = np.linalg.norm(query_xy - target_xy[None], axis=-1)
            pw = np.where((query_xy[:, 0] >= 0.9) & (query_xy[:, 0] <= 1.2), 0.95, 0.0)
            return v.astype(np.float32), pw.astype(np.float32)

    planner = ELMHJEPAPlanner(horizon_s=6.4, seed=0, model=_WallTunnelStub())
    snap = dict(xy=np.array([0.0, 0.0]), yaw=0.0, executed=np.zeros(3))
    # Proposal 0 drives straight through the wall (x: 0 -> 2.4); Proposal 1 holds at x=0
    req = np.zeros((2, 64, 3), dtype=np.float32)
    req[0, :, 0] = 0.40
    total, terms = planner.costs(snap, np.array([2.5, 0.0]), req)
    assert terms['p_wall'][0] == 0.0                                   # endpoint is past the wall
    assert terms['p_wall_max'][0] > 0.9                                # caught along mid-trajectory
    assert terms['breached'][0] and not terms['breached'][1]
    assert total[1] < total[0]                                         # refuses to tunnel through wall

    # Farthest-point spatial selection keeps spatially distinct poses in chronological order
    poses = np.zeros((120, 3), dtype=np.float32)
    poses[:10, 0] = np.linspace(0.0, 5.0, 10)                          # early exploration corridor
    poses[10:, 0] = 5.0                                                # 110 stationary frames at end
    pick = ELMHJEPAModel._select_spatial_indices(poses, 12)
    assert len(pick) == 12
    assert np.all(np.diff(pick) > 0)                                   # strictly chronological
    assert set(range(10)).issubset(set(pick.tolist()))                 # retains all early spatial points


def test_elm_v3_dynamic_heads_mask_isolation_and_grad():
    torch.manual_seed(7)
    cfg = EpisodicMemoryConfig(
        d_model=96, n_heads=4, n_enc_layers=2, n_dec_layers=1,
        use_ray_index=True, use_time_age=True, use_dynamic_heads=True,
    )
    model = EpisodicLatentMemoryValue(cfg).eval()
    bsz, n_mem, n_q, n_cf = 2, 8, 12, 6
    mem_z = torch.randn(bsz, n_mem, 36, 128)
    mem_xy = torch.randn(bsz, n_mem, 2) * 2.0
    mem_yaw = torch.randn(bsz, n_mem)
    mem_age = torch.linspace(20.0, 0.0, n_mem)[None].expand(bsz, -1)
    mem_mask = torch.ones(bsz, n_mem, dtype=torch.bool)
    mem_mask[:, 5:] = False
    goal_xy = torch.randn(bsz, 2) * 3.0
    query_xy = torch.randn(bsz, n_q, 2) * 2.5
    cf_xy = torch.randn(bsz, n_cf, 2) * 2.0
    cf_yaw = torch.randn(bsz, n_cf)
    cf_z2 = torch.randn(bsz, n_cf, 36, 128)

    ms1 = model.encode_memory(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, mem_age_s=mem_age)
    out_st = model.decode_queries(ms1, query_xy, goal_xy)
    out_cf = model.decode_queries(ms1, cf_xy, goal_xy, query_yaw=cf_yaw, query_z2=cf_z2)
    assert 'dyn_excess_m' not in out_st
    assert out_cf['dyn_excess_m'].shape == (bsz, n_cf)
    assert (out_cf['dyn_excess_m'] >= 0.0).all()
    assert out_cf['sealed_logit'].shape == (bsz, n_cf)

    # Zero leakage from padded memory slots into both static and dynamic heads
    mem_z2, mem_xy2 = mem_z.clone(), mem_xy.clone()
    mem_z2[:, 5:] = 77.0
    mem_xy2[:, 5:] = -77.0
    ms2 = model.encode_memory(mem_z2, mem_xy2, mem_yaw, mem_mask, goal_xy, mem_age_s=mem_age)
    out_cf2 = model.decode_queries(ms2, cf_xy, goal_xy, query_yaw=cf_yaw, query_z2=cf_z2)
    assert torch.allclose(out_cf['dyn_excess_m'], out_cf2['dyn_excess_m'], atol=1e-5)
    assert torch.allclose(out_cf['sealed_logit'], out_cf2['sealed_logit'], atol=1e-5)

    # Full gradient flow across every parameter (both static and dynamic heads)
    model.train()
    ms_tr = model.encode_memory(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, mem_age_s=mem_age)
    o_st = model.decode_queries(ms_tr, query_xy, goal_xy)
    o_cf = model.decode_queries(ms_tr, cf_xy, goal_xy, query_yaw=cf_yaw, query_z2=cf_z2)
    loss = (o_st['value_m'].mean() + o_st['wall_logit'].mean() + o_st['free_logit'].mean()
            + o_cf['dyn_excess_m'].mean() + o_cf['sealed_logit'].mean())
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) == sum(1 for _ in model.parameters())
    assert min(grads) > 0.0


def test_neural_belief_field_proposals_curve_around_walls_without_map():
    import numpy as np
    from go2nav.planning.elm_hjepa import ELMHJEPAPlanner
    from go2nav.planning.sampling import integrate

    class _CorridorBeliefStub:
        frames_buf = [{}]

        def total_risk(self, xy, yaw, start_xy=None, start_yaw=None):
            z = np.zeros(xy.shape[:2], dtype=np.float64)
            return z, z, np.full_like(z, 1.5), np.zeros(xy.shape[:2], dtype=bool)

        def belief_value(self, cur_xy, cur_yaw, target_xy, query_xy):
            # L-shaped corridor: free for (x in [-0.5, 1.5], y in [-0.4, 0.4]) OR (x in [0.7, 1.5], y in [-0.4, 2.0])
            in_h = (query_xy[:, 0] >= -0.5) & (query_xy[:, 0] <= 1.5) & (np.abs(query_xy[:, 1]) <= 0.4)
            in_v = (query_xy[:, 0] >= 0.7) & (query_xy[:, 0] <= 1.5) & (query_xy[:, 1] >= -0.4) & (query_xy[:, 1] <= 2.0)
            pw = np.where(in_h | in_v, 0.02, 0.98).astype(np.float32)
            # Monotone geodesic value along the L-corridor toward (1.1, 1.8)
            v = np.where(query_xy[:, 1] > 0.4, np.abs(query_xy[:, 1] - 1.8), (1.1 - query_xy[:, 0]) + 1.8)
            return np.clip(v, 0.0, 20.0).astype(np.float32), pw

    planner = ELMHJEPAPlanner(horizon_s=6.4, seed=0, model=_CorridorBeliefStub())
    snap = dict(xy=np.array([0.0, 0.0]), yaw=0.0, executed=np.zeros(3))
    req, names = planner.proposals(snap, np.array([1.1, 1.8]))
    assert any(n.startswith('nbf_goal') for n in names)
    assert any(n.startswith('nbf_bay') for n in names)
    xy, _ = integrate(snap, req)
    k_goal = names.index('nbf_goal@0.4')
    # Neural belief-field goal rollout turns the 90-deg corner into y > 0.7 without cutting through the wall!
    assert float(xy[k_goal, -1, 1]) > 0.7
    _, pw_path = _CorridorBeliefStub().belief_value(snap['xy'], 0.0, np.array([1.1, 1.8]), xy[k_goal])
    assert float(pw_path.max()) < 0.50
