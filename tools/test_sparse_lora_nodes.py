#!/usr/bin/env python3
"""CPU self-tests. Does not import ComfyUI or load Pixal3D checkpoints."""
from __future__ import annotations
import importlib.util
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("orbit3d_test_sparse_lora", HERE.parent / "orbit3d_ext" / "sparse_lora_nodes.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FLOW = "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv"

class SmallBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.to_q = nn.Linear(4, 5, bias=False)
        self.cross_attn = nn.Module()
        self.cross_attn.to_k = nn.Linear(4, 3, bias=False)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(4, 6, bias=False)

class ToyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(123)
        self.blocks = nn.ModuleList([SmallBlock(), SmallBlock()])
        self.other = nn.Linear(4, 4)

class ToyPipeline:
    def __init__(self):
        self.models = {"sparse_structure_flow_model": None, "sparse_structure_decoder": None, "shape_slat_flow_model_512": None}
        self._pretrained_args = {"models": {"sparse_structure_flow_model": FLOW}}
        self.isPixal3D = True
        self.isPixal3DMV = True
        self.keep_models_loaded = False
        self.count_loads = 0
    def load_sparse_structure_model(self):
        self.count_loads += 1
        if self.models["sparse_structure_flow_model"] is None:
            self.models["sparse_structure_flow_model"] = ToyFlow().eval()
    def unload_sparse_structure_model(self):
        self.models["sparse_structure_flow_model"] = None
    def load_shape_slat_flow_model_512(self):
        pass

def mkadapter(path, alpha=2.0, rank=2, mismatch=False):
    base = ToyFlow()
    state = {}
    for name, layer in mod._target_linears(base).items():
        state[name + ".A"] = torch.ones((rank, layer.in_features), dtype=torch.float32) * .2
        state[name + ".B"] = torch.ones((layer.out_features + (1 if mismatch and name.endswith("fc1") else 0),rank), dtype=torch.float32) * .3
    save_file(state, str(path), metadata={"rank":str(rank),"alpha":str(alpha),"flow_checkpoint":FLOW})
    return state

def main():
    with tempfile.TemporaryDirectory() as td:
        file = Path(td) / "adapter.safetensors"
        state = mkadapter(file)
        p = ToyPipeline()
        node = mod.Orbit3DLoadSparseLoRA()
        original = p.load_sparse_structure_model
        result, = node.process(p, True, "None", 0.75, str(file))
        assert result is not p
        assert result.models is not p.models
        assert p.models["sparse_structure_flow_model"] is None
        assert result.models["sparse_structure_flow_model"] is None, "Must be lazy"
        result.load_sparse_structure_model()
        assert result.count_loads == 1
        flow = result.models["sparse_structure_flow_model"]
        targets = mod._target_linears(ToyFlow())
        assert len([n for n,m in flow.named_modules() if isinstance(m, mod._SparseLoRALinear)]) == len(targets)
        x = torch.randn(2, 4)
        for name, base in targets.items():
            orig_y = base(x)
            got = flow.get_submodule(name)(x)
            A = state[name+".A"]
            B = state[name+".B"]
            desired = orig_y + nn.functional.linear(nn.functional.linear(x,A),B)*0.75*(2/2)
            assert torch.allclose(got,desired,atol=1e-6),name
        assert p.models["sparse_structure_flow_model"] is None, "Upstream base must not mutate"
        assert result.models["shape_slat_flow_model_512"] is None, "Shape untouched"
        first_y = flow.blocks[0].mlp.fc1(x).detach()
        result.load_sparse_structure_model()
        assert torch.allclose(result.models["sparse_structure_flow_model"].blocks[0].mlp.fc1(x),first_y),"No double inject"
        result.unload_sparse_structure_model()
        result.load_sparse_structure_model()
        assert torch.allclose(result.models["sparse_structure_flow_model"].blocks[0].mlp.fc1(x),first_y),"Must reinject on lazy reload"
        assert result.count_loads == 3
        assert p.load_sparse_structure_model == original,"Base method unchanged"
        off, = node.process(p, False, "None", 1.0, "")
        assert off is p, "OFF must preserve exact upstream identity"
        zero, = node.process(p, True, "None", 0.0, str(file))
        assert zero is p
        assert mod.Orbit3DLoadSparseLoRA.IS_CHANGED(p,True,"None",1.0,str(file)) != mod.Orbit3DLoadSparseLoRA.IS_CHANGED(p,False,"None",1.0,str(file))
        badmeta = Path(td) / "badmeta.safetensors"
        save_file(state,str(badmeta),metadata={"rank":"2","alpha":"2","flow_checkpoint":"ckpts/other_model"})
        try:
            node.process(p, True, "None", 1.0, str(badmeta))
        except ValueError as exc: assert "another" in str(exc)
        else: raise AssertionError("Wrong model must fail closed")
        badshape = Path(td) / "badshape.safetensors"
        mkadapter(badshape,mismatch=True)
        wrong, = node.process(p,True,"None",1.0,str(badshape))
        try: wrong.load_sparse_structure_model()
        except ValueError as exc: assert "wrong shape" in str(exc)
        else: raise AssertionError("Wrong matrix shape must fail closed")
        assert not any(isinstance(x,mod._SparseLoRALinear) for x in wrong.models["sparse_structure_flow_model"].modules())
        print("PASS: lazy application, math parity, reload, isolation, OFF, 0-strength, metadata/shape guards")

if __name__ == "__main__":
    main()
