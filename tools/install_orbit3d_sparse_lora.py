#!/usr/bin/env python3
"""Idempotent registry installer for Orbit3D - Load Sparse LoRA.

Run from within ComfyUI-OrbitTo3D after extracting this package:
 python tools/install_orbit3d_sparse_lora.py --dry-run
 python tools/install_orbit3d_sparse_lora.py

Does not alter core nodes.py, orbit_nodes.py, trellis2 or model weights.
"""
from __future__ import annotations

import argparse
import ast
import shutil
import tempfile
from pathlib import Path


def make_patch(content: str) -> str:
    if '"Orbit3DLoadSparseLoRA"' in content:
        if "from .orbit3d_ext.sparse_lora_nodes import Orbit3DLoadSparseLoRA" not in content:
            raise RuntimeError("Partial/conflicting installation: node is registered without its import")
        return content

    additions = (
        (
            "from .orbit3d_ext.camera_checkpoint_nodes import Orbit3DExportPixal3DMVCameras\n",
            "from .orbit3d_ext.sparse_lora_nodes import Orbit3DLoadSparseLoRA\n",
        ),
        (
            '    "Orbit3DLoadModel": Orbit3DLoadModel,\n',
            '    "Orbit3DLoadSparseLoRA": Orbit3DLoadSparseLoRA,\n',
        ),
        (
            '    "Orbit3DLoadModel": "Orbit3D - Load Model",\n',
            '    "Orbit3DLoadSparseLoRA": "Orbit3D - Load Sparse LoRA",\n',
        ),
    )
    for anchor, extra in additions:
        if content.count(anchor) != 1:
            raise RuntimeError(
                "Orbit3D __init__.py differs from expected registry structure; "
                f"expected one occurrence of {anchor.rstrip()!r}, got {content.count(anchor)}. "
                "No files have been modified."
            )
        content = content.replace(anchor, anchor + extra, 1)
    ast.parse(content)
    return content


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    registry = root / "__init__.py"
    impl = root / "orbit3d_ext" / "sparse_lora_nodes.py"
    if not registry.is_file() or not impl.is_file():
        raise FileNotFoundError(f"Expected {registry} and {impl}; unpack archive in repository root")
    ast.parse(impl.read_text(encoding="utf-8"))
    old = registry.read_text(encoding="utf-8")
    new = make_patch(old)
    if new == old:
        print("ALREADY_INSTALLED: registry has Sparse LoRA node")
        return
    if args.dry_run:
        print("DRY_RUN_OK: verified 3 exact registry insertion sites; no changes written")
        return
    backup = root / "__init__.py.before_sparse_lora"
    if not backup.exists():
        shutil.copy2(registry, backup)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=root, prefix="._orbit_ss_lora_", suffix=".py", delete=False) as f:
        f.write(new)
        temp = Path(f.name)
    try:
        shutil.copymode(registry, temp)
        temp.replace(registry)
    finally:
        temp.unlink(missing_ok=True)
    print(f"INSTALLED: Orbit3D - Load Sparse LoRA; backup={backup}")
    print("Restart ComfyUI before opening the node in workflows.")

if __name__ == "__main__":
    main()
