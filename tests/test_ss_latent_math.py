"""Standalone CPU-level deterministic tests; does not load 5.36GB Pixal3D weights."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1] / 'orbit3d_ext' / 'experimental_ss_latent_refinement_nodes.py'
spec = importlib.util.spec_from_file_location('ss_latent_experimental_test', SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_stock_schedule_equivalence():
    for rescale in (1.0, 3.0, 4.0, 5.0):
        actual = m._warped_schedule(1.0, 12, rescale)
        u = np.linspace(1, 0, 13)
        expected = rescale * u / (1 + (rescale - 1) * u)
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_inverse_warp_and_corruption():
    for rescale in (1.0, 4.0, 8.0):
        for start in (0.3, 0.5, 0.7, 1.0):
            seq = m._warped_schedule(start, 12, rescale)
            assert abs(seq[0] - start) < 1e-8
            assert seq[-1] == 0
            assert all(a > b for a,b in zip(seq, seq[1:]))
    x0 = torch.ones((1, 8, 16, 16, 16))
    eps = torch.zeros_like(x0)
    assert torch.allclose(m._corrupt(x0, eps, .3, 1e-5), torch.full_like(x0, .7))
    assert torch.allclose(m._corrupt(x0, eps, 1, 1e-5), eps)


def test_coords_axis():
    c = torch.tensor([[0, 3, 5, 7], [0, 4, 8, 16]], dtype=torch.int32)
    v = m._coords_to_64(c)
    assert tuple(v.shape) == (1, 1, 64, 64, 64)
    assert int(v.sum()) == 16
    assert bool(v[0,0,6:8,10:12,14:16].all())


def test_flow_step_reuses_stock_sampler():
    class FakeSampler:
        def sample_once(self, model, x, t, t_next, **kwargs):
            assert kwargs['cond'] == 'yes' and kwargs['neg_cond'] == 'no'
            return SimpleNamespace(pred_x_prev=x - (t - t_next) * torch.ones_like(x))
    x = torch.ones((1,8,16,16,16))
    out = m._integrate(None,FakeSampler(),x,{'cond':'yes','neg_cond':'no'},12,.7,4.0,6.5,.05,(.1,1.0))
    assert torch.allclose(out, torch.full_like(out,.3),atol=1e-6)


def test_nan_guard():
    try:
        m._finite(torch.tensor([float('nan')]), 'guard')
    except FloatingPointError:
        pass
    else:
        raise AssertionError('NaN was not rejected')


def test_mocked_full_node_roundtrip(monkeypatch, tmp_path):
    """Exercise ComfyUI node wiring and cleanup without loading Pixal3D weights."""
    import sys
    import types

    class FakeFlow(torch.nn.Module):
        in_channels = 8
        resolution = 16
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
        def forward(self, x, t, cond):
            return torch.zeros_like(x)

    class FakeDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
        def forward(self, x):
            return torch.nn.functional.interpolate(x[:, :1], size=(64, 64, 64), mode='nearest')

    class FakeEncoder(torch.nn.Module):
        in_channels = 1
        latent_channels = 8
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
        def forward(self, x, sample_posterior=False):
            return torch.nn.functional.avg_pool3d(x, 4).expand(1, 8, 16, 16, 16).contiguous()

    class FakeSampler:
        def __init__(self, sigma_min):
            self.sigma_min = sigma_min
        def sample_once(self, model, x, t, t_next, **kwargs):
            return SimpleNamespace(pred_x_prev=x - (t - t_next) * model(x, t, kwargs['cond']))

    fake_samplers = types.ModuleType('fakepkg.trellis2.pipelines.samplers')
    fake_samplers.FlowEulerGuidanceIntervalSampler = FakeSampler
    fake_pipelines = types.ModuleType('fakepkg.trellis2.pipelines')
    fake_pipelines.samplers = fake_samplers
    for name in ['fakepkg','fakepkg.orbit3d_ext','fakepkg.trellis2']:
        p = types.ModuleType(name)
        p.__path__ = []
        monkeypatch.setitem(sys.modules, name, p)
    monkeypatch.setitem(sys.modules, 'fakepkg.trellis2.pipelines', fake_pipelines)
    monkeypatch.setitem(sys.modules, 'fakepkg.trellis2.pipelines.samplers', fake_samplers)

    spec = importlib.util.spec_from_file_location('fakepkg.orbit3d_ext.experimental_ss_latent_refinement_nodes', SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, '_get_encoder', lambda p, path: (FakeEncoder(), 'mocked'))

    class FakePipeline:
        isPixal3DMV = True
        keep_models_loaded = False
        low_vram = True
        device = 'cpu'
        _pretrained_args = {'sparse_structure_sampler': {'args': {'sigma_min': 1e-5}}}
        def __init__(self):
            self.models = {'sparse_structure_flow_model': None, 'sparse_structure_decoder': None}
            self.unloaded = False
        def load_pixal3d_mv_image_cond_ss(self):
            return object()
        def unload_pixal3d_mv_image_cond_ss(self):
            pass
        def get_proj_cond_ss_mv(self, views, image_cond_model=None):
            return {'cond': {'global': 'some'}, 'neg_cond': {'global':'zero'}}
        def _cond_to(self, c, d):
            return c
        def _cond_cpu(self, c):
            return c
        def _cleanup_cuda(self):
            pass
        def load_sparse_structure_model(self):
            self.models['sparse_structure_flow_model'] = FakeFlow()
            self.models['sparse_structure_decoder'] = FakeDecoder()
        def unload_sparse_structure_model(self):
            self.unloaded = True
            self.models['sparse_structure_flow_model'] = None
            self.models['sparse_structure_decoder'] = None

    pipe = FakePipeline()
    common = dict(
        pipeline=pipe, pixal3d_mv_views={}, steps=2, base_steps=2, seed=1234,
        guidance_strength=6.5, guidance_rescale=0.05,
        guidance_interval_start=0.1, guidance_interval_end=1.0,
        rescale_t=4.0, encoder_checkpoint='', source_latent_path='',
        min_encoder_roundtrip_iou=0.0, save_checkpoints=False,
        checkpoint_dir=str(tmp_path), ss_visibility_mode='all_views',
        ss_occlusion_floor=.35, ss_occlusion_margin_voxels=1.5,
        ss_occlusion_tau_voxels=1.5, ss_anchor_band_voxels=1.5,
        ss_anchored_floor=.5, verbose=False,
    )
    node = module.Orbit3DSS32SS64LatentRefinementExperimental()
    a = node.process(source_mode='gaussian_baseline', start_t=1.0, **common)
    assert a[1] == 64 and pipe.unloaded and a[0].ndim == 2
    coarse = torch.tensor([[0, 3, 5, 7], [0, 4, 8, 16]], dtype=torch.int32)
    b = node.process(source_mode='reencode_ss32', start_t=.5,
                     ss32_coords=coarse, ss32_resolution=32, **common)
    assert b[1] == 64 and b[4] > 0
    assert __import__('json').loads(b[5])['encoder_decoder_roundtrip_iou'] >= 0
