"""CPU checks without downloading weights or importing ComfyUI."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

ROOT = Path(__file__).resolve().parents[1]


def test_dino_features():
    path = ROOT / "trellis2/trainers/flow_matching/mixins/image_conditioned_proj.py"
    spec = importlib.util.spec_from_file_location("orbit_projection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = DINOv3ViTModel(DINOv3ViTConfig(
        hidden_size=32, num_attention_heads=4, num_hidden_layers=1,
        intermediate_size=64, image_size=32, patch_size=16,
    )).eval()
    extract = module.DinoV3ProjFeatureExtractor.extract_features
    image = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        reference = model(image).last_hidden_state
        features = extract(SimpleNamespace(model=model), image)
        torch.testing.assert_close(features, reference, atol=1e-4, rtol=1e-4)
        # Exercise both module layouts with identical weights.
        layers = model.layer if hasattr(model, "layer") else model.model.layer
        rope = model.rotary_emb if hasattr(model, "rotary_emb") else model.rope_embeddings
        legacy = SimpleNamespace(layer=layers, embeddings=model.embeddings, rope_embeddings=rope)
        torch.testing.assert_close(extract(SimpleNamespace(model=legacy), image), features)


def test_refiner_runtime():
    from orbit3d_ext.refiner_runtime import core
    assert callable(core.evidence)


def test_model_loader(tmp_path, monkeypatch):
    """Run the actual loader method while replacing CUDA, network and weights."""
    import ast
    import os
    from unittest.mock import Mock
    import huggingface_hub as hub

    source = ast.parse((ROOT / "nodes.py").read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "Trellis2LoadModel")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "process")
    pipeline = Mock()
    env = dict(os=os, torch=torch, config=Mock(), sparseconfig=Mock(), reset_cuda=Mock(),
               folder_paths=SimpleNamespace(models_dir=tmp_path), Trellis2ImageTo3DPipeline=pipeline)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "nodes.py", "exec"), env)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    snapshot = Mock()
    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    monkeypatch.setattr(hub, "hf_hub_download", Mock())
    for filename in ("facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors",
                     "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors"):
        path = tmp_path / filename
        path.parent.mkdir(parents=True)
        path.touch()
    for name, mv, config_name in [
        ("TencentARC/Pixal3D", True, "pipeline_mv.json"),
        ("visualbruno/TRELLIS.2-4B-FP8", False, "pipeline_fp8.json"),
        ("microsoft/TRELLIS.2-4B", False, "pipeline.json"),
    ]:
        folder = tmp_path / name
        folder.mkdir(parents=True)
        if mv:
            (folder / "pipeline.json").touch()
        args = (None, name, "sdpa", "cpu", False, False, "conv", "sdpa", mv)
        env["process"](*args)
        snapshot.assert_called_once_with(repo_id=name, local_dir=str(folder))
        snapshot.reset_mock()
        (folder / config_name).touch()
        env["process"](*args)
        snapshot.assert_not_called()
        assert pipeline.from_pretrained.call_args.kwargs["isPixal3DMV"] == mv
