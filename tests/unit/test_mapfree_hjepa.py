"""Unit tests for the Zero-Map, Zero-Grid Pure-Latent Spatial H-JEPA Planner & Online Topological Memory."""
import math
import numpy as np

from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, LIDAR_RAYS, lidar_sector_azimuths, sectorize_lidar
from go2nav.planning.mapfree_hjepa import (
    MapFreeHJEPAPlanner,
    OnlineTopologicalMemory,
    lidar_total_clearance_from_norm,
    lidar_total_clearance_from_raw,
)


def test_self_supervised_lidar_total_clearance():
    az = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
    ranges = np.full(LIDAR_RAYS, LIDAR_MAX_M, dtype=np.float32)
    valid = np.ones(LIDAR_RAYS, dtype=bool)
    front = int(np.argmin(np.abs(az)))
    ranges[front] = 0.20                                               # hit at x=0.50 -> gap = 0.50 - 0.35 = 0.15m
    g_raw = float(lidar_total_clearance_from_raw(ranges, valid))
    assert abs(g_raw - 0.15) < 0.01

    sec = sectorize_lidar(ranges, valid, n_sectors=36)[None]
    g_norm = float(lidar_total_clearance_from_norm(sec, np.zeros((36, 44), np.float32), np.ones((36, 44), np.float32))[0])
    assert abs(g_norm - 0.15) < 0.01


def test_online_topological_memory_exploration_and_return():
    topo = OnlineTopologicalMemory(node_spacing_m=0.70, frontier_clear_m=0.65)
    # Traverse an L-shaped corridor: (0, 0) -> (1, 0) -> (2, 0) -> (2, 1) -> (2, 2)
    pts = [(0.0, 0.0), (0.8, 0.0), (1.6, 0.0), (2.0, 0.7), (2.0, 1.5), (2.0, 2.2)]
    for p in pts:
        topo.update(np.array(p), 0.0, open_rays=[(0.0, 2.0), (math.pi / 2.0, 2.0)])
    assert len(topo.nodes) >= 5
    # On return leg toward home (0, 0) from (2.0, 2.2), subgoal should route back along traversed L-chain, not cut through wall!
    sg, is_final = topo.choose_subgoal(np.array([2.0, 2.2]), np.array([0.0, 0.0]), direct_los=False)
    assert not is_final
    assert sg[0] > 1.0                                                 # stays on the x~2 corridor first before turning west!


def test_online_topological_memory_no_frontier_parent_ping_pong():
    topo = OnlineTopologicalMemory(node_spacing_m=0.60, frontier_clear_m=0.45)
    # At node 0=(0,0), register frontier F0 at (1.2, 0) with parent=0
    topo.update(np.array([0.0, 0.0]), 0.0, open_rays=[(0.0, 2.0)], ray_clear_fn=lambda pt: True)
    assert len(topo.frontiers) == 1
    assert topo.frontiers[0]['parent'] == 0
    # Advance to (0.65, 0.0) -> creates node 1, closer to F0 (0.55m) than node 0 (1.2m), still unvisited (>0.45m)!
    topo.update(np.array([0.65, 0.0]), 0.0, open_rays=[(0.0, 1.35)], ray_clear_fn=lambda pt: True)
    assert len(topo.nodes) == 2
    assert not topo.frontiers[0]['visited']
    assert topo.frontiers[0]['parent'] == 1                            # re-parented forward, never stuck on node 0!
    sg, is_final = topo.choose_subgoal(np.array([0.65, 0.0]), np.array([4.0, 0.0]),
                                       direct_los=False, ray_clear_fn=lambda pt: True)
    assert not is_final
    assert sg[0] > 1.0                                                 # keeps moving forward toward F0, never back to (0,0)!


def test_mapfree_planner_has_zero_map_and_safe_recovery():
    class _StubModel:
        def __init__(self):
            self.n_sectors = 36
            self.sec_az = lidar_sector_azimuths(36)
            self.last_sec_med = np.full(36, 3.0, dtype=np.float32)
            self.last_sec_min = np.full(36, 3.0, dtype=np.float32)
            self.last_scan_pts_world = np.zeros((0, 2), dtype=np.float32)
            self.last_gap_now = 2.5

        def total_risk(self, xy, yaw, start_xy=None, start_yaw=None):
            pb = (xy[..., 0] > 0.5).astype(np.float64)
            ps = (xy[..., 0] > 0.35).astype(np.float64)
            gp = np.clip(0.5 - xy[..., 0], 0.0, 2.5)
            return pb, ps, gp, (xy[..., 0] > 0.5)

    stub = _StubModel()
    planner = MapFreeHJEPAPlanner(horizon_s=6.4, seed=0, model=stub)
    assert not hasattr(planner, 'fields')
    assert not hasattr(planner, 'geometry')

    snap = dict(xy=np.array([0.0, 0.0]), yaw=0.0, executed=np.zeros(3))
    target = np.array([4.0, 0.0])
    tape, info = planner.plan(snap, target)
    assert tape.shape == (4, 3)
    assert not info['breached']
    assert info['proposals'] >= 40
    assert len(planner.topo.nodes) == 1
