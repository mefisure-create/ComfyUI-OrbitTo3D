"""Exercise both export paths and the graph without ComfyUI or GPU weights."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "orbit3d_ext" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_graph():
    graph = json.loads((ROOT / "example_workflows/OrbitTo3D_0.1.2.json").read_text())
    for g in [graph] + graph["definitions"]["subgraphs"]:
        nodes = {n["id"]: n for n in g["nodes"]}
        assert len(nodes) == len(g["nodes"])
        edges = {}
        for link in g["links"]:
            i, a, b, c, d, kind = link if isinstance(link, list) else (
                link[k] for k in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type"))
            assert i not in edges
            edges[i] = (a, b, c, d)
            if a in nodes:
                assert i in nodes[a]["outputs"][b]["links"]
            else:
                assert a == g["inputNode"]["id"]
            if c in nodes:
                assert i == nodes[c]["inputs"][d]["link"]
            else:
                assert c == g["outputNode"]["id"]
        for n in nodes.values():
            assert not n["type"].startswith("Pixal3DDebug")
            for j, port in enumerate(n.get("inputs", [])):
                if port.get("link") is not None:
                    assert edges[port["link"]][2:] == (n["id"], j)
            for j, port in enumerate(n.get("outputs", [])):
                for i in port.get("links") or []:
                    assert edges[i][:2] == (n["id"], j)
    # Both cascades use the 512 model resolution. Only raw decoding uses 1024 on PGT64.
    links = {tuple(l[1:5]) for l in graph["links"]}
    assert {(35, 1, 879, 3), (879, 1, 37, 3), (879, 4, 37, 4),
            (906, 0, 898, 2), (898, 0, 902, 1), (898, 1, 902, 3),
            (902, 1, 903, 3), (902, 4, 903, 4), (902, 3, 908, 2),
            (896, 0, 897, 1)} <= links


@pytest.fixture
def mesh():
    return SimpleNamespace(vertices=torch.tensor([[-.25, -.25, -.25], [.25, 0., 0.], [0., .25, .25]]),
                           faces=torch.tensor([[0, 1, 2]]))


@pytest.mark.parametrize("fmt", ["ply", "obj", "glb"])
def test_exports(tmp_path, monkeypatch, mesh, fmt):
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_output_directory=lambda: str(tmp_path),
        get_save_image_path=lambda p, root: (root, p, 1, "", p)))
    mod = load_module("export_nodes")
    original = mesh.vertices.clone()
    result = mod.Orbit3DExportMesh().export(mesh, "mesh", fmt, "90 degrees")
    assert result[1:] == (3, 1)
    torch.testing.assert_close(mesh.vertices, original)
    pipeline = SimpleNamespace(decode_shape_slat=lambda s, r, use_tiled: ([mesh], None)
                               if r == 1024 and use_tiled else ([], None))
    raw = mod.Orbit3DExportRawShape().export(pipeline, None, 1024, "shape", fmt, True, "None")
    sparse = mod.Orbit3DExportSparseVoxels().export(torch.tensor([[0, 0, 1, 2], [1, 2, 3, 4]]),
                                                   64, "voxels", fmt, "None")
    assert sparse[1] == 1
    for path, count in [(result[0], 1), (raw[0], 1), (sparse[0], 12)]:
        assert len(trimesh.load_mesh(path).faces) == count


def test_pgt(tmp_path, monkeypatch, mesh):
    mod = load_module("mesh_to_pgt64")
    mm = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(model_management=mm))
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_output_directory=lambda: str(tmp_path)))

    def fdg(v, f, **kw):
        assert kw["grid_size"] == 1024 and kw["aabb"] == [[-.5]*3, [.5]*3]
        return torch.tensor([[0, 0, 0], [15, 15, 15], [1023, 16, 32]]), None, None

    monkeypatch.setitem(sys.modules, "o_voxel.convert", SimpleNamespace(mesh_to_flexible_dual_grid=fdg))
    pipeline = SimpleNamespace(device="cpu")
    out, grid, returned, report = mod.Orbit3DPixalMeshToPGT64().build(mesh, pipeline, "first.ply")
    assert returned is pipeline and grid == 64 and out.dtype == torch.int32
    assert out.tolist() == [[0, 0, 0, 0], [0, 63, 1, 2]]
    info = json.loads(report)
    assert info["input_path"] == "first.ply"
    with np.load(info["support"]) as data:
        np.testing.assert_array_equal(data["mesh_fdg1024"], out.numpy())
    with pytest.raises(ValueError):
        mod.parents(np.array([[1024, 0, 0]]))


@pytest.mark.parametrize("grid", [32, 64])
def test_shape_dispatch(monkeypatch, grid):
    tree = ast.parse((ROOT / "orbit_nodes.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Orbit3DShapeGenerator")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    env = {"__package__": "orbit_test"}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "orbit_nodes.py", "exec"), env)
    pipeline = object()

    def process(**kwargs):
        assert kwargs["detail_tile_grid"] == 3
        if grid == 64:
            assert kwargs["sparse_structure_resolution"] == 64
            return "slat", 1024, pipeline, 1
        assert kwargs["resolution"] == 512
        return "slat", 512, pipeline

    stub = SimpleNamespace(process=process)
    monkeypatch.setitem(sys.modules, "orbit_test.orbit3d_ext.experimental_resolution_nodes",
                        SimpleNamespace(Orbit3DSS64Shape512Experimental=lambda: stub))
    result = env["generate"](stub, pipeline, torch.tensor([[0, grid-1, 0, 0]]), 512, grid, detail_tile_grid=3)
    assert result == ("slat", 512, pipeline, grid*16, grid, 1)
