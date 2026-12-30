# ComfyUI-OrbitTo3D

**Version:** `0.1.2` · **Repository:** https://github.com/mefisure-create/ComfyUI-OrbitTo3D
**Comfy Registry:** `orbit-to-3d` (publisher `@fadj`)

`ComfyUI-OrbitTo3D` is a **mesh-only, high-precision multiview reconstruction extension for ComfyUI**. It takes a turntable video, estimates the frame-to-yaw correspondence with VGGT-Omega, enhances selected views with cyclic RealBasicVSR, prepares Marigold V2/MoGe-3 geometric evidence, and reconstructs a Pixal3D mesh using consistent multiview observations.

The project is derived from, and coexists with, [`visualbruno/ComfyUI-Trellis2`](https://github.com/visualbruno/ComfyUI-Trellis2). Its compatible `TRELLIS2PIPELINE` / `MESHWITHVOXEL` sockets enable downstream Trellis2 decoding and mesh operations. The reviewed reference baseline is `b0e84c0f29857a444e8bcb5b9be2ea218e96efd0`; see [UPSTREAM.md](UPSTREAM.md) for provenance and the update contract.

## Two-pass workflow · 0.1.2

[Open the example](example_workflows/OrbitTo3D_0.1.2.json) · [Русская инструкция](README_RU.md)

1. Prepare 120 views at 3° intervals in the persistent Unified Cache. Run SS32 → Shape512 → Cascade 1024, decode, repair and simplify.
2. **Pixal3D → Mesh to PGT64** converts the first native mesh to 64³ support via FDG1024. Universal Shape512 consumes these coordinates. Cascade 1536 uses the same multiview conditioning and detail tiles.
3. **Repair** contains Component Cleaner [WTiVo] and WTiVo External Runner. **Export** contains Export Sparse Voxels, Export Mesh and Export Raw Shape. The graph exports both passes to PLY and keeps automatic cache deletion off.

Select the input video and adjust cache, VGGT and WTiVo paths on your host. External Trellis2 decode/simplify nodes, WTiVo tools, weights and the preprocessing dependencies listed below are still required. The separate StageDebug and MeshToPGT64 packs are optional for old graphs. GPU regression of the combined graph remains pending.

## SS64 completion

The opt-in **Sparse64 Generator T5 + SurfaceAll** adds conservative one-pass occupancy completion to native SS64. See [SS64 completion notes](docs/SS64_COMPLETION.md) for the exact rule, node sockets, checkpoint compatibility, observed results and limitations.

## Documentation

- [Installation & dependencies](docs/INSTALLATION.md) — ComfyUI/Trellis2 environment, node packs, external binaries and workflow adaptation.
- [Features & node API](docs/FEATURES.md) — multiview conditioning and public nodes.
- [Disk cache and execution lifecycle](docs/CACHE.md) — session storage, manifests, persistence and cleanup.
- [WTiVo integration](docs/WTIVO.md) — external worker requirements, parameters, topology checks and limitations.
- [Regression & release checks](docs/REGRESSION.md), [changelog](CHANGELOG.md), [release checklist](RELEASE_CHECKLIST.md).
- [Upstream compatibility](UPSTREAM.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Scope and compatibility

Orbit remains **mesh-only**: it does not implement Pixal3D texture/PBR generation. WTiVo integration extends the post-reconstruction mesh stage; it does **not** replace or modify the Pixal3D sparse/shape denoising algorithms. External WTiVo output is **geometry-only** and loses voxel-specific metadata.

`Orbit3DMoGeInference` inherits the stock ComfyUI `MoGeInference.execute()` and changes only the `resolution_level` input bound. **No patch to `comfy_extras/nodes_moge.py` is required.**

See [LICENSE](LICENSE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [UPSTREAM.md](UPSTREAM.md) for licensing and upstream-derived code attribution.
