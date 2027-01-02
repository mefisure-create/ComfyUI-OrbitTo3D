"""Exercise real Unified JSON, safetensors, reopening and Pixal camera fitting on CPU."""
import json
from pathlib import Path

import pytest
import torch
from orbit3d_ext import production_cache_nodes as cache
from orbit3d_ext.axis_canvas_nodes import Orbit3DAxisBBoxCanvas


def write_cache(tmp_path, distance):
    session, root = cache.Orbit3DProductionCacheSession().run(str(tmp_path))
    context, = cache.Orbit3DLoopContextPack().run(
        None, None, 0, 0, None, None, 32, 32, None, None, 30.,
        None, None, None, None, session, camera_distance=distance)
    saved = cache.Orbit3DLoopContextUnpack().run(context)[-1]
    refs = []
    for i in range(2):
        image = torch.ones(1, 32, 32, 3)
        mask = torch.zeros(1, 32, 32)
        mask[:, 4:28, 8:24] = 1.
        moge = dict(points=image.clone(), normal=image.clone(), depth=mask.clone(),
                    mask=mask.bool(), intrinsics=torch.eye(3)[None])
        ref, _ = cache.Orbit3DUnifiedViewSpill().run(
            session, i, moge, image.clone(), image.clone(), image, mask, saved)
        refs.append(ref)
    _, manifest, release = cache.Orbit3DUnifiedCacheFinalize().run(refs)
    assert cache.Orbit3DMultiViewCacheOpen().run(manifest, release)[6] == distance
    return Path(root)


def reopen(root):
    manifest, report = cache.Orbit3DUnifiedCacheManifestLoad().run(str(root))
    return cache.Orbit3DMultiViewCacheOpen().run(manifest, report)


@pytest.mark.parametrize("distance", [0., 1.930699])
def test_roundtrip(tmp_path, distance):
    root = write_cache(tmp_path, distance)
    assert reopen(root)[6] == distance


def test_auto_signal():
    rgba = torch.zeros(4, 32, 32, 4)
    rgba[:, 4:28, 8:24, 3] = 1
    result = Orbit3DAxisBBoxCanvas().run(rgba, "0,90,180,270", 30, distance_mode="bbox_auto")
    assert result[7] == 0.0


def test_recover_item_distance(tmp_path):
    root = write_cache(tmp_path, 1.930699)
    path = root / "loop_static_context.json"
    meta = json.loads(path.read_text())
    del meta["camera_distance"]
    path.write_text(json.dumps(meta))
    assert reopen(root)[6] == 1.930699
    assert "camera_distance" not in json.loads(path.read_text())


def test_manifest_distance_and_conflict(tmp_path):
    root = write_cache(tmp_path, 0.)
    path = root / "spill_Unified_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["camera_distance"] = 2.25
    path.write_text(json.dumps(manifest))
    assert reopen(root)[6] == 2.25
    manifest["items"][0]["camera_distance"] = 2.75
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="mismatch"):
        reopen(root)


@pytest.mark.parametrize("distance", [0., 1.930699])
def test_effective_distance(tmp_path, monkeypatch, distance):
    """Execute the real camera path without importing ComfyUI or CUDA extensions."""
    import importlib
    import sys
    from types import ModuleType, SimpleNamespace
    base = Path(__file__).resolve().parents[1]
    for name in ("orbit_cpu", "orbit_cpu.trellis2", "orbit_cpu.trellis2.utils"):
        package = ModuleType(name)
        package.__path__ = [str(base.joinpath(*name.split(".")[1:]))]
        monkeypatch.setitem(sys.modules, name, package)
    for name in ("folder_paths", "comfy", "comfy.model_management",
                 "orbit_cpu.trellis2.pipelines", "orbit_cpu.trellis2.modules.attention",
                 "orbit_cpu.trellis2.modules.sparse", "orbit_cpu.orbit3d_ext.moge_nodes"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(
            model_management=None, config=None, samplers=None, SparseTensor=None,
            Trellis2ImageTo3DPipeline=None, Orbit3DMoGeInference=object))
    mv = importlib.import_module("orbit_cpu.trellis2.utils.mv_camera")
    monkeypatch.setattr(mv, "check_main_view", lambda views: None)
    node = importlib.import_module("orbit_cpu.orbit_nodes").Orbit3DMultiViewConfig()
    view, moge, marigold, _, fov, _, cached = reopen(write_cache(tmp_path, distance))
    packet, _, radius = getattr(node, node.FUNCTION)(
        azimuths="0,180", elevations="0,0", fov=fov, fov_unit="deg", mesh_scale=1.,
        distance=cached, remove_background=False, invert_mask=False, framing="auto",
        view_cache=view, moge_cache=moge, marigold_cache=marigold, cleanup_before_pixal3d=False)
    assert radius == float(packet["camera_distance"][0, 0])
    assert radius == pytest.approx(distance or 2.48803387)


@pytest.mark.parametrize("mode,allow,candidate,accepted,expected", [
    ("silhouette_hull", False, 3.270231545312638, False, 0.),
    ("silhouette_hull", True, 3.270231545312638, False, 3.270231545312638),
    ("silhouette_hull", False, 3., True, 3.),
    ("silhouette_hull", True, None, False, 0.),
    ("silhouette_hull", True, float("nan"), False, 0.),
    ("silhouette_hull", True, float("inf"), False, 0.),
    ("silhouette_hull", True, -1., False, 0.),
    ("audit_only", True, 3., False, 0.),
    ("bbox_auto", True, 3., False, 0.),
])
def test_distance_override(monkeypatch, mode, allow, candidate, accepted, expected):
    from orbit3d_ext import axis_canvas_nodes as axis
    warnings = [] if accepted else ["foreground touches source image boundary; extent may be clipped"]
    monkeypatch.setattr(axis, "estimate_distance", lambda *args, **kwargs: dict(
        candidate_distance=candidate, accepted=accepted, warnings=warnings))
    rgba = torch.zeros(4, 32, 32, 4)
    rgba[:, :28, 8:24, 3] = 1
    options = {"allow_distance_with_warnings": True} if allow else {}
    result = Orbit3DAxisBBoxCanvas().run(rgba, "0,90,180,270", 30, distance_mode=mode, **options)
    report = json.loads(result[8])
    assert result[7] == report["output_distance"] == expected
    assert report["override_applied"] == (expected > 0 and not accepted)
    assert report["accepted"] == accepted
    if mode != "bbox_auto":
        assert report["warnings"] == warnings
