#!/usr/bin/env python3
"""A3.1: controlled HT shell prior sign ablation on cached A3 evidence.
No projection, inference, GT, or sparse edits. Uses adjacent A3/A1 scripts.
"""
import argparse
import hashlib
import tempfile
from pathlib import Path
import numpy as np
from orbit_gs64_volume_reconstruction import cut, metrics, load_anchors, save_hull
from orbit_gs64_alignment_audit import require, read_json, write_json, stats


def recut(hs, ht, thin, ids, score, smooth):
    require(hs.shape == ht.shape == thin.shape and np.all(~hs | ht) and np.all(~thin | ht), 'Invalid hull masks')
    domain = np.zeros(hs.size, bool)
    domain[ids] = True
    domain = domain.reshape(hs.shape)
    shell = ht.ravel()[ids] & ~hs.ravel()[ids] & ~thin.ravel()[ids]
    # Original +0.45 -> -0.45 only for ordinary HT-only material.
    # Preserve original thin, HS, outside-HT, anchor, and depth terms.
    changed = score.copy()
    changed[shell] -= np.float32(.9)
    grid, energy = cut(domain, changed, smooth)
    return grid, energy, shell, changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a3', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    src = a.a3.resolve(); out = a.output.resolve()
    report = read_json(src/'summary.json')
    require(report['stage']=='GS64-A3', 'Expected original GS64-A3 report')
    require(not out.exists() and not out.is_relative_to(src), 'Output must be fresh and outside source')
    require(not out.is_relative_to(Path(report['dataset']).resolve()), 'Output inside dataset')
    a1path=Path(report['config']['a1']).resolve(); a1=read_json(a1path/'summary.json')
    require(a1['stage']=='GS64-A1' and a1['camera_sha256']==report['camera_sha256'] and a1['manifest_sha256']==report['manifest_sha256'], 'A1 provenance mismatch')
    with np.load(a1path/'hull_occupancy.npz', allow_pickle=False) as f:
        hs=f['strict'].astype(bool); ht=f['tolerant'].astype(bool)
    with np.load(src/'volume_evidence.npz', allow_pickle=False) as f:
        r=int(f['resolution']); ids=f['ids']; prior=f['prior']; score=f['score']; old=f['occupancy'].astype(bool); thin=f['thin'].astype(bool)
        inside=f['inside']; free=f['free']; bg=f['bg']
    require(r==256 and hs.shape==ht.shape==old.shape==thin.shape==(r,)*3, 'Invalid grid shape')
    require(ids.ndim==1 and ids.dtype.kind in 'iu' and len(ids)==report['domain_cells'] and len(ids)>0 and ids[0]>=0 and ids[-1]<hs.size and np.all(np.diff(ids)>0), 'Invalid domain ids')
    require(all(x.shape==ids.shape and np.isfinite(x).all() for x in (prior,score,inside,free,bg)), 'Invalid evidence')
    expected=prior+inside-1.25*np.maximum(free-1.,0)-1.5*np.maximum(bg-1.,0)
    require(np.allclose(score,expected,atol=2e-6,rtol=1e-6), 'Original score formula mismatch')
    require(int(old.sum())==report['comparisons']['A3']['voxels'], 'Original occupancy mismatch')
    smooth=float(report['config']['smooth']); require(0<smooth<=5,'Invalid smooth')
    grid,energy,shell,changed=recut(hs,ht,thin,ids,score,smooth)
    require(grid.any(), 'Empty reconstruction')
    anchors=load_anchors(Path(a1['a02'])/'track_observations.csv')
    def evidence_group(mask):
        return dict(cells=int(mask.sum()), occupied_before=int(old.ravel()[ids[mask]].sum()), occupied_after=int(grid.ravel()[ids[mask]].sum()), prior=stats(prior[mask]), inside=stats(inside[mask]), free=stats(free[mask]), bg=stats(bg[mask]), score_before=stats(score[mask]), score_after=stats(changed[mask]))
    result=dict(stage='GS64-A3.1',source_A3=str(src),source_A1=str(a1path),method=report['method'],smooth=smooth,ordinary_HT_only_prior_before=.45,ordinary_HT_only_prior_after=-.45,score_shift=-.9,graph_cut_flow_units=energy,comparisons={name:metrics(g,hs,ht,anchors) for name,g in [('HS',hs),('HT',ht),('A3',old),('A31',grid)]},change_from_A3=dict(added=int((grid&~old).sum()),removed=int((old&~grid).sum())),groups={name:evidence_group(mask) for name,mask in [('ordinary_HT_only',shell),('thin_HT_only',ht.ravel()[ids]&~hs.ravel()[ids]&thin.ravel()[ids]),('HS',hs.ravel()[ids]),('outside_HT',~ht.ravel()[ids])]},notes=['Only ordinary HT-only prior changed sign; same cached depth/anchor evidence and graph smoothness. Thin proxy is not anatomical recognition and does not guarantee preservation.','No GT or generated support used. Graph cut can change labels outside modified unary cells via pairwise edges.','This ablation does not correct local depth errors or the original behind-surface positive band.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gs64_recut_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir()
        result['mesh']=save_hull(work/'reconstructed.ply',grid)
        np.savez_compressed(work/'occupancy.npz',occupancy=grid,resolution=r)
        write_json(work/'summary.json',result); work.rename(out)
    print(f'Original {old.sum():,}; new {grid.sum():,}; removed {result["change_from_A3"]["removed"]:,}; added {result["change_from_A3"]["added"]:,}; wrote {out}',flush=True)

if __name__=='__main__': main()
