#!/usr/bin/env python3
"""A4: read-only Item_03 comparison of A3-derived R64 support with G/T/HS/HT.
Uses the existing orbit_gs64_hull64 helpers; CPU only, no geometry modifications.
"""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import label, generate_binary_structure
from orbit_gs64_hull64 import (R, BASE, CORE, require, dump, sha, load_sparse,
                                bounds, grid, pair, ply, region)


def component_details(x, connectivity):
    labels, n = label(grid(x), structure=generate_binary_structure(3, connectivity))
    counts = np.bincount(labels.ravel())[1:]
    order = np.argsort(-counts, kind='stable')
    records = []
    for i in order:
        q = np.argwhere(labels == i+1)
        records.append(dict(tokens=int(counts[i]), bbox_cells=bounds(q)))
    return dict(count=int(n), largest=int(counts.max()) if n else 0,
                top10=records[:10])


def change_counts(old, new, reference):
    added = new & ~old
    removed = old & ~new
    return dict(added_gt=int(np.count_nonzero(added & reference)),
                added_non_gt=int(np.count_nonzero(added & ~reference)),
                removed_gt=int(np.count_nonzero(removed & reference)),
                removed_non_gt=int(np.count_nonzero(removed & ~reference)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = BASE/'Item_03_GS64'
    p.add_argument('--candidate', type=Path, required=True, help='A3S64/sparse checkpoint directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--baseline-report', type=Path, default=root/'A2/Comparison/summary.json',
                   help='Original A2 summary: used to verify exact baseline checkpoint fingerprints')
    p.add_argument('--generated', type=Path, default=BASE/'Item_03_SS64_T5_run01/T5_SurfaceAll')
    p.add_argument('--gt', type=Path, default=BASE/'Item_03_GT64_ScaleMatched')
    p.add_argument('--strict', type=Path, default=root/'A2/H64_Strict/sparse')
    p.add_argument('--tolerant', type=Path, default=root/'A2/H64_Tolerant/sparse')
    p.add_argument('--roi', type=int, nargs=6, help='Optional half-open R64 ROI: LOX LOY LOZ HIX HIY HIZ')
    a = p.parse_args()
    paths = dict(G=a.generated, T=a.gt, HS=a.strict, HT=a.tolerant, A3=a.candidate)
    old = json.loads(a.baseline_report.read_text())
    require(old.get('stage') == 'GS64-A2' and old.get('resolution') == R, 'Invalid A2 baseline report')
    hashes = {k:sha(v/'tensors.safetensors') for k,v in paths.items()}
    for k in ('G','T','HS','HT'):
        require(hashes[k] == old['inputs'][k]['tensor_sha256'], f'{k}: checkpoint fingerprint differs from A2')
    xyz = {k:load_sparse(v)[:,1:].astype(np.int64) for k,v in paths.items()}
    require(tuple(len(xyz[k]) for k in ('G','T','HS','HT')) == (5199,4967,4638,5020), 'Item_03 historical counts mismatch')
    require(pair(xyz['G'],xyz['T'])[0]['common'] == 4209, 'G/T intersection mismatch')
    grids = {k:grid(x) for k,x in xyz.items()}
    out = a.output.resolve()
    require(not out.exists(), f'Output exists: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(stage='GS64-A4', resolution=R, baseline_report=str(a.baseline_report.resolve()),
                  inputs={k:dict(path=str(v.resolve()), tensor_sha256=hashes[k]) for k,v in paths.items()},
                  structures={}, pairs={}, regions={}, changes_vs_T={}, height_bands=[],
                  notes=['No input checkpoint is modified. GT is evaluation only.',
                         'Exact support membership is not proof of correct final geometry.',
                         'ROI nearest distances are measured against the full reference support; ROI overlap uses half-open bounds.',
                         'Y bands are height intervals, not anatomical labels.',
                         'Extra/missing relative to T are descriptive, not automatic deletion/addition instructions.'])
    with tempfile.TemporaryDirectory(prefix='.gs64_a4_', dir=out.parent) as td:
        work = Path(td)/'result'; work.mkdir()
        for k,x in xyz.items():
            report['structures'][k] = dict(tokens=len(x), bbox_cells=bounds(x),
                components={'6':component_details(x,1),'26':component_details(x,3)},
                core_parents_present=[list(q) for q in CORE if grids[k][q]])
            ply(work/f'{k}_support.ply', [(x,(190,190,190))])
        print(f'{"pair":14s} {"N":>6s} {"common":>7s} {"extra":>6s} {"missing":>7s} {"IoU":>8s} {"recall":>8s}', flush=True)
        for k,j in [('G','T'),('HS','T'),('HT','T'),('A3','T'),('A3','G'),('A3','HS'),('A3','HT')]:
            rec, common, extra, missing = pair(xyz[k],xyz[j]); name=f'{k}_vs_{j}'
            report['pairs'][name]=rec
            if k=='A3':
                ply(work/f'{name}.ply',[(common,(80,190,125)),(extra,(235,75,60)),(missing,(65,125,240))])
                ply(work/f'{name}_extra.ply',[(extra,(235,75,60))])
                ply(work/f'{name}_missing.ply',[(missing,(65,125,240))])
            print(f'{name:14s} {rec["candidate_tokens"]:6d} {rec["common"]:7d} {rec["extra"]:6d} {rec["missing"]:7d} {rec["iou"]:8.4f} {rec["recall"]:8.4f}',flush=True)
        for k in ('G','HS','HT'):
            report['changes_vs_T'][f'{k}_to_A3'] = change_counts(grids[k],grids['A3'],grids['T'])
        # Highlight the actual changes since HS, not just a net token count.
        add=grids['A3']&~grids['HS']; rem=grids['HS']&~grids['A3']; t=grids['T']
        for name, mask, color in [('added_gt',add&t,(80,190,125)),('added_non_gt',add&~t,(235,75,60)),
                                  ('removed_gt',rem&t,(65,125,240)),('removed_non_gt',rem&~t,(225,175,60))]:
            ply(work/f'HS_to_A3_{name}.ply',[(np.argwhere(mask),color)])
        rois={'historical_hole':([18,42,26],[26,50,33])}
        if a.roi: rois['user_roi']=(a.roi[:3],a.roi[3:])
        for name,(lo,hi) in rois.items():
            require(all(0<=l<h<=R for l,h in zip(lo,hi)),f'Invalid ROI: {name}')
            local={k:region(x,np.array(lo),np.array(hi)) for k,x in xyz.items()}
            # Exact overlap within ROI, distances to full support to avoid boundary artifacts.
            from orbit_gs64_hull64 import distance
            rs={}
            for k in ('G','HS','HT','A3'):
                rec,common,extra,missing=pair(local[k],local['T'])
                for key, x, y in [('candidate_to_reference',local[k],xyz['T']),('reference_to_candidate',local['T'],xyz[k]),
                                  ('extra_to_reference',extra,xyz['T']),('missing_to_candidate',missing,xyz[k])]:
                    rec[key]=distance(x,y)
                rs[f'{k}_vs_T']=rec
            report['regions'][name]=dict(lo=lo,hi=hi,pairs=rs)
        for lo,hi in ((0,16),(16,32),(32,42),(42,51),(51,64)):
            sel=np.zeros((R,R,R),bool); sel[:,lo:hi,:]=True
            tg=t&sel; n=int(tg.sum())
            report['height_bands'].append(dict(y_min=lo,y_max_exclusive=hi,gt_tokens=n,
                recall={k:float((grids[k]&tg).sum()/n) if n else None for k in ('G','HS','HT','A3')},
                extra={k:int((grids[k]&sel&~t).sum()) for k in ('G','HS','HT','A3')}))
        with (work/'support_cells.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['x','y','z',*paths])
            for x,y,z in np.argwhere(np.logical_or.reduce(list(grids.values()))):
                w.writerow([x,y,z,*[int(grids[k][x,y,z]) for k in paths]])
        dump(work/'summary.json',report)
        print('HS -> A3:', json.dumps(report['changes_vs_T']['HS_to_A3']),flush=True)
        print('A3 components (6/26):',report['structures']['A3']['components']['6']['count'],report['structures']['A3']['components']['26']['count'],flush=True)
        require(not out.exists(),'Output appeared during comparison'); work.rename(out)
    print(f'Wrote {out}',flush=True)


if __name__=='__main__': main()
