"""Unit tests for the pure Pose-Aligned 72-Token Spatial JEPA and its frozen-latent readouts."""
import torch

from go2nav.models.mm_spatial_jepa import LIDAR_RAYS
from go2nav.models.pose_aligned_jepa import (
    FrozenDynamicReadoutConfig,
    FrozenJEPADynamicReadout,
    FrozenJEPAReachabilityReadout,
    FrozenJEPAStaticReadout,
    FrozenReachabilityReadoutConfig,
    FrozenStaticReadoutConfig,
    PoseAlignedJEPA,
    PoseAlignedJEPAConfig,
)


def test_pose_aligned_jepa_forward_loss_and_ema():
    cfg = PoseAlignedJEPAConfig(d_model=64, n_heads=4, n_scan_layers=1, n_ctx_layers=1, n_pred_layers=1, n_hist=4)
    m = PoseAlignedJEPA(cfg)
    B, H, K = 2, 4, 3
    hr = torch.rand(B, H, LIDAR_RAYS) * 4.0 + 0.3
    hv = torch.ones(B, H, LIDAR_RAYS, dtype=torch.bool)
    hxy = torch.randn(B, H, 2) * 0.4
    hyaw = torch.randn(B, H) * 0.4
    hage = torch.linspace(0.9, 0.0, H)[None].expand(B, -1)
    hmask = torch.tensor([[False, True, True, True], [True, True, True, True]])

    fr = torch.rand(B, K, LIDAR_RAYS) * 4.0 + 0.3
    fv = torch.ones(B, K, LIDAR_RAYS, dtype=torch.bool)
    fxy = torch.randn(B, K, 2) * 0.8
    fyaw = torch.randn(B, K) * 0.8
    fdt = torch.tensor([[0.3, 1.5, 4.8], [0.6, 2.4, 6.3]])

    terms = m.jepa_loss(hr, hv, hxy, hyaw, hage, fr, fv, fxy, fyaw, fdt, hist_mask=hmask)
    assert torch.isfinite(terms['total'])
    terms['total'].backward()
    for name, p in m.named_parameters():
        if name.startswith('target_encoder.'):
            assert p.grad is None
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'bad grad in {name}'
    m.update_ema(0.99)


def test_frozen_jepa_static_and_dynamic_readouts():
    B, M, S, D = 2, 4, 72, 64
    scfg = FrozenStaticReadoutConfig(z_dim=D, n_tokens=S, n_mem=M, d_model=D, n_heads=4, n_dec_layers=1)
    sro = FrozenJEPAStaticReadout(scfg)
    mz = torch.randn(B, M, S, D)
    mxy = torch.randn(B, M, 2) * 0.5
    myaw = torch.randn(B, M) * 0.5
    mm = torch.tensor([[True, True, False, False], [True, True, True, True]])
    qxy = torch.randn(B, 16, 2)
    o1 = sro(mz, mxy, myaw, qxy, mem_mask=mm)
    assert o1['clear_m'].shape == (B, 16) and o1['wall_logit'].shape == (B, 16)
    # Masked-out keyframes must not leak
    mz2 = mz.clone()
    mz2[0, 2:] = 99.0
    o2 = sro(mz2, mxy, myaw, qxy, mem_mask=mm)
    assert torch.allclose(o1['clear_m'][0], o2['clear_m'][0], atol=1e-5)

    dcfg = FrozenDynamicReadoutConfig(z_dim=D, n_tokens=S, d_model=D, n_heads=4, n_dec_layers=1)
    dro = FrozenJEPADynamicReadout(dcfg)
    z_now = torch.randn(B, S, D)
    z_fut = torch.randn(B, S, D)
    dt_s = torch.tensor([0.6, 4.8])
    od = dro(z_now, z_fut, dt_s, qxy)
    assert od['occ_logit'].shape == (B, 16) and od['soft_logit'].shape == (B, 16)
    assert float(od['clear_m'].detach().min()) >= 0.0
    (od['occ_logit'].mean() + od['soft_logit'].mean() + od['clear_m'].mean()).backward()
    for p in dro.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    rcfg = FrozenReachabilityReadoutConfig(z_dim=D, n_tokens=S, n_mem=M, mem_pool=4, d_model=D, n_heads=4, n_enc_layers=1, n_dec_layers=1, dropout=0.0)
    rro = FrozenJEPAReachabilityReadout(rcfg)
    gxy = torch.randn(B, 2) * 2.0
    or1 = rro(mz, mxy, myaw, z_now, z_fut, gxy, qxy, mem_mask=mm)
    assert or1['sealed_logit'].shape == (B, 16) and or1['excess_m'].shape == (B, 16)
    or2 = rro(mz2, mxy, myaw, z_now, z_fut, gxy, qxy, mem_mask=mm)
    assert torch.allclose(or1['sealed_logit'][0], or2['sealed_logit'][0], atol=1e-5)
    (or1['sealed_logit'].mean() + or1['excess_m'].mean()).backward()
    for p in rro.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
