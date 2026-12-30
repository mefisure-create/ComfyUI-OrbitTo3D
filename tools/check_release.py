#!/usr/bin/env python3
from __future__ import annotations

import ast
import hashlib
import json
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
errors = []
warnings = []

# Compile every shipped Python source.
for p in ROOT.rglob("*.py"):
    if set(p.parts) & {"__pycache__", ".upstream", ".git", ".venv"}:
        continue
    try:
        py_compile.compile(str(p), doraise=True)
    except Exception as e:
        errors.append(f"py_compile {p.relative_to(ROOT)}: {e}")

# Public API contract. The WTiVo mappings are expanded through ** in the
# package registry, so AST literal_eval on every key is not valid here.
def mapping_keys(path: Path, name: str) -> tuple[set[str], int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            if not isinstance(node.value, ast.Dict):
                break
            keys = set()
            spreads = 0
            for key in node.value.keys:
                if key is None:
                    spreads += 1
                elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                    if key.value in keys:
                        errors.append(f"duplicate {name} key: {key.value}")
                    keys.add(key.value)
                else:
                    errors.append(f"nonliteral {name} key in {path.relative_to(ROOT)}")
            return keys, spreads
    errors.append(f"{name} not found in {path.relative_to(ROOT)}")
    return set(), 0

core_expected = {
    "Orbit3DLoadModel", "Orbit3DMultiViewConfig", "Orbit3DSparseGenerator",
    "Orbit3DShapeGenerator", "Orbit3DShapeCascadeGenerator",
    "Orbit3DVGGTViewSelector", "Orbit3DRealBasicVSR",
    "Orbit3DMoGeGeometryListToBatch", "Orbit3DMoGeGeometryBatchToList",
    "Orbit3DAngleGrid", "Orbit3DMoGeInference",
}
cache_expected = {
    "Orbit3DCacheSession", "Orbit3DVSRBatchCache", "Orbit3DVSRViewAtIndex",
    "Orbit3DLoopContextPack", "Orbit3DLoopContextUnpack",
    "Orbit3DUnifiedViewSpill", "Orbit3DUnifiedCacheFinalize",
    "Orbit3DUnifiedCacheManifestLoad", "Orbit3DMultiViewCacheOpen",
    "Orbit3DCleanupCacheSession", "Orbit3DDecodeUnifiedCacheFrame",
}
wtivo_expected = {
    "Orbit3DImportMeshPLY", "Orbit3DComponentCleanerPLY",
    "Orbit3DWTiVoExternalRunner",
}
registered, class_spreads = mapping_keys(ROOT / "__init__.py", "NODE_CLASS_MAPPINGS")
display, display_spreads = mapping_keys(ROOT / "__init__.py", "NODE_DISPLAY_NAME_MAPPINGS")
wtivo_classes, wtivo_class_spreads = mapping_keys(ROOT / "orbit3d_ext" / "wtivo_integration_nodes.py", "NODE_CLASS_MAPPINGS")
wtivo_display, wtivo_display_spreads = mapping_keys(ROOT / "orbit3d_ext" / "wtivo_integration_nodes.py", "NODE_DISPLAY_NAME_MAPPINGS")
if class_spreads != 1 or display_spreads != 1 or wtivo_class_spreads or wtivo_display_spreads:
    errors.append("Unexpected registry spread structure; review public node assembly")
if wtivo_classes != wtivo_display:
    errors.append(f"WTiVo class/display mapping mismatch: {sorted(wtivo_classes ^ wtivo_display)}")
if not wtivo_expected <= wtivo_classes:
    errors.append(f"Required WTiVo IDs missing: {sorted(wtivo_expected - wtivo_classes)}")
# Include late registrations without importing ComfyUI, CUDA or model weights.
def extend_registry(name, keys, refiner_alias):
    for node in ast.parse((ROOT / "__init__.py").read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            if ast.unparse(target.value) != name:
                continue
            extra = [ast.literal_eval(target.slice)]
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and ast.unparse(node.value.func) == name + ".update"):
            arg = node.value.args[0]
            if isinstance(arg, ast.Dict):
                extra = [ast.literal_eval(k) for k in arg.keys]
            elif ast.unparse(arg) == refiner_alias:
                extra, _ = mapping_keys(ROOT / "orbit3d_ext/ss64_hybrid_refiner_nodes.py", name)
            else:
                errors.append(f"Unsupported registry update: {ast.unparse(arg)}")
                continue
        else:
            continue
        for key in extra:
            if key in keys or key in wtivo_classes:
                errors.append(f"Duplicate registration in {name}: {key}")
            keys.add(key)


extend_registry("NODE_CLASS_MAPPINGS", registered, "_orbit_refiner_classes")
extend_registry("NODE_DISPLAY_NAME_MAPPINGS", display, "_orbit_refiner_names")
core_expected.update({"Orbit3DSS64SurfaceAll", "Orbit3DExportSS64TrainingConditioning",
                      "Orbit3DSS64RefinerCapture", "Orbit3DSS64MGEEvidence",
                      "Orbit3DSS64HybridRefiner", "Orbit3DLoadSS64HybridRefiner",
                      "Orbit3DSS64HybridApply"})
if registered != display:
    errors.append(f"Core class/display mapping mismatch: {sorted(registered ^ display)}")
all_public = registered | wtivo_classes
if not core_expected <= all_public:
    errors.append(f"Original public IDs missing: {sorted(core_expected - all_public)}")
if not cache_expected <= all_public:
    errors.append(f"Production cache node IDs missing: {sorted(cache_expected - all_public)}")

# The shipped example must use nodes registered by this distribution; nodes
# from third-party packages are not treated as Orbit's responsibility.
workflow_path = ROOT / "example_workflows" / "OrbitTo3D_0.1.2.json"
workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
workflow_node_types = set()
def collect_workflow_nodes(items):
    for node in items:
        workflow_node_types.add(node["type"])
collect_workflow_nodes(workflow.get("nodes", []))
for subgraph in workflow.get("definitions", {}).get("subgraphs", []):
    collect_workflow_nodes(subgraph.get("nodes", []))
missing_orbit_nodes = sorted(
    x for x in workflow_node_types if x.startswith("Orbit3D") and x not in all_public
)
if missing_orbit_nodes:
    errors.append(f"Bundled example refers to unregistered Orbit nodes: {missing_orbit_nodes}")
for required_type in ("Orbit3DExportSparseVoxels", "Orbit3DExportRawShape", "Orbit3DExportMesh",
                      "Orbit3DPixalMeshToPGT64", "Orbit3DComponentCleanerPLY", "Orbit3DUnifiedViewSpill", "Orbit3DWTiVoExternalRunner", "Orbit3DCleanupCacheSession"):
    if required_type not in workflow_node_types:
        errors.append(f"Bundled example missing 0.1.2 stage: {required_type}")
for debug_type in ("Pixal3DDebugExportMesh", "Pixal3DDebugExportSparse", "Pixal3DDebugExportShape"):
    if debug_type in workflow_node_types:
        errors.append(f"Example depends on a non-shipped debug node: {debug_type}")

for example in workflow_path.parent.glob("*.json"):
    if example == workflow_path:
        continue
    workflow_node_types.clear()
    graph = json.loads(example.read_text(encoding="utf-8"))
    collect_workflow_nodes(graph.get("nodes", []))
    for subgraph in graph.get("definitions", {}).get("subgraphs", []):
        collect_workflow_nodes(subgraph.get("nodes", []))
    for kind in sorted(workflow_node_types - all_public):
        if kind.startswith("Orbit3D"):
            errors.append(f"{example.name}: unknown node {kind}")

# Extended MoGe node must inherit native execution rather than copy it.
moge_path = ROOT / "orbit3d_ext" / "moge_nodes.py"
moge_tree = ast.parse(moge_path.read_text())
moge_classes = [
    n for n in moge_tree.body if isinstance(n, ast.ClassDef) and n.name == "Orbit3DMoGeInference"
]
if len(moge_classes) != 1:
    errors.append("Orbit3DMoGeInference class missing or duplicated")
else:
    moge_cls = moge_classes[0]
    if not any(isinstance(b, ast.Name) and b.id == "_ComfyMoGeInference" for b in moge_cls.bases):
        errors.append("Orbit3DMoGeInference no longer inherits native MoGeInference")
    if any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "execute"
        for n in moge_cls.body
    ):
        errors.append("Orbit3DMoGeInference must not override native execute()")

# Public Orbit wrapper must not reintroduce removed legacy sockets.
public = (ROOT / "orbit_nodes.py").read_text()
for banned in ("IMAGE_COND", "MOGE_CAM_CONFIG"):
    if banned in public:
        errors.append(f"legacy socket token present in orbit_nodes.py: {banned}")

# Requirements and pyproject direct dependency lists must remain aligned.
req = [
    x.strip()
    for x in (ROOT / "requirements.txt").read_text().splitlines()
    if x.strip() and not x.lstrip().startswith("#")
]
pyproject = (ROOT / "pyproject.toml").read_text()
for dep in req:
    if f'"{dep}"' not in pyproject:
        errors.append(f"{dep} in requirements.txt but not pyproject dependencies")
if "opencv-python" in req or '"opencv-python"' in pyproject:
    errors.append("opencv-python should not be a retained direct dependency")

# Required documentation layout.
required_docs = [
    ROOT / "README.md",
    ROOT / "docs" / "INSTALLATION.md",
    ROOT / "docs" / "FEATURES.md",
    ROOT / "docs" / "REGRESSION.md",
    ROOT / "UPSTREAM.md",
    ROOT / "RELEASE_CHECKLIST.md",
    ROOT / "THIRD_PARTY_NOTICES.md",
    ROOT / "ORBIT_BASELINE.md",
]
for p in required_docs:
    if not p.exists():
        errors.append(f"required release documentation missing: {p.relative_to(ROOT)}")

readme = (ROOT / "README.md").read_text()
if len(readme.splitlines()) > 120:
    errors.append("README front page is no longer concise (>120 lines)")
for link in ("docs/INSTALLATION.md", "docs/FEATURES.md", "docs/REGRESSION.md", "UPSTREAM.md"):
    if link not in readme:
        errors.append(f"README missing documentation link: {link}")
if "No patch to `comfy_extras/nodes_moge.py` is required" not in readme:
    errors.append("README lost stock-ComfyUI MoGe/no-core-patch guidance")

install_doc = (ROOT / "docs" / "INSTALLATION.md").read_text()
for token in ("--cache-none", "flash_attn", "natten", "Orbit3DMoGeInference"):
    if token not in install_doc:
        errors.append(f"docs/INSTALLATION.md missing required runtime guidance: {token}")

upstream_doc = (ROOT / "UPSTREAM.md").read_text()
for token in ("tools/check_upstream.py", "tools/update_upstream_manifest.py", "upstream_symbols.json"):
    if token not in upstream_doc:
        errors.append(f"UPSTREAM.md missing synchronization mechanism: {token}")
if not (ROOT / "tools" / "update_upstream_manifest.py").exists():
    errors.append("upstream rebaseline tool missing")
if not (ROOT / ".github" / "workflows" / "upstream-contract.yml").exists():
    errors.append("scheduled upstream contract workflow missing")

# Upstream local hash contract.
data = json.loads((ROOT / "upstream_symbols.json").read_text())

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

for item in data["files"]:
    p = ROOT / item["path"]
    if not p.exists():
        errors.append(f'manifest path missing: {item["path"]}')
    elif item["path"] != "upstream_symbols.json" and sha(p) != item["local_sha256"]:
        errors.append(f'local file drift: {item["path"]}')

# Every shipped release file (except the manifest itself) must be represented.
# In a Git working tree, the release payload is the set of tracked files. This
# deliberately excludes local repository state and build/test artefacts such as
# .git/, .ruff_cache/, node.zip, etc. In an unpacked source archive (no .git),
# fall back to the actual files present so archive contamination is still caught.
manifest_paths = {item["path"] for item in data["files"]}

def release_payload_paths() -> set[str]:
    if (ROOT / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "-C", str(ROOT), "ls-files", "-z"],
                check=True,
                capture_output=True,
            )
            return {
                path
                for path in result.stdout.decode("utf-8").split("\0")
                if path and path != "upstream_symbols.json"
            }
        except (OSError, subprocess.CalledProcessError, UnicodeDecodeError) as e:
            warnings.append(f"git ls-files unavailable; falling back to filesystem scan: {e}")

    return {
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*")
        if p.is_file()
        and ".git" not in p.parts
        and "__pycache__" not in p.parts
        and p.suffix != ".pyc"
        and p.name != "upstream_symbols.json"
    }

actual_paths = release_payload_paths()
missing_from_manifest = sorted(actual_paths - manifest_paths)
stale_manifest = sorted(manifest_paths - actual_paths)
if missing_from_manifest:
    errors.append(f"release files missing from manifest: {missing_from_manifest}")
if stale_manifest:
    errors.append(f"manifest references non-shipped files: {stale_manifest}")

# Ensure the intended version bump is part of the release payload.
if 'version = "0.1.2"' not in pyproject:
    errors.append("Expected release version 0.1.2 in pyproject.toml")

# Registry metadata may remain placeholder for an RC, but must be resolved before publication.
if 'PublisherId = "local-orbit-to-3d"' in pyproject:
    errors.append("Comfy Registry PublisherId is still the RC placeholder")
if 'PublisherId = "fadj"' not in pyproject:
    errors.append("Comfy Registry PublisherId does not match the release publisher: fadj")
if 'name = "orbit-to-3d"' not in pyproject:
    errors.append("Comfy Registry package ID does not match the release package: orbit-to-3d")
for required_url in (
    'Repository = "https://github.com/mefisure-create/ComfyUI-OrbitTo3D"',
    'Documentation = "https://github.com/mefisure-create/ComfyUI-OrbitTo3D/tree/main/docs"',
    '"Bug Tracker" = "https://github.com/mefisure-create/ComfyUI-OrbitTo3D/issues"',
):
    if required_url not in pyproject:
        errors.append(f"pyproject.toml missing release URL: {required_url}")

if errors:
    print("RELEASE CHECK FAILED")
    for e in errors:
        print(" -", e)
    sys.exit(1)

print("Release checks passed.")
print(f"Public Orbit nodes: {len(all_public)} (core {len(registered)}, WTiVo {len(wtivo_classes)})")
print(f'Manifest files: {len(data["files"])}; tracked symbols: {len(data["tracked_symbols"])}')
for w in warnings:
    print("WARNING:", w)
