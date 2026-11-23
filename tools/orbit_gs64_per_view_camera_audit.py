#!/usr/bin/env python3
"""GS64 A0.3: verify per-view MoGe FOV, compare reference identity, build camera rigs.
Read-only inputs. Requires adjacent orbit_gs64_alignment_audit.py, numpy, torch,
safetensors. Old A0/A0.2 reports and camera checkpoints remain unchanged.
"""
import argparse, copy, csv, hashlib, json, math, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from orbit_gs64_alignment_audit import (require, read_json, write_json, encoded_dict,
    load_manifest, camera_bundle, stats, B, D)


def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def audit_sha(j):
    v=j['views']; C=np.asarray([x['camera_to_world'] for x in v]); f=np.asarray([x['camera_angle_x_rad'] for x in v]); d=np.asarray([x['camera_distance'] for x in v])
    h=hashlib.sha256()
    for k,a in [('transform_matrix',C[None]),('camera_angle_x',f[None]),('camera_distance',d[None]),('mesh_scale',j['mesh_scale'])]:
        a=np.asarray(a,dtype='<f4'); h.update(k.encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.tobytes(order='C'))
    return h.hexdigest()


def array1(v,n,name):
    if isinstance(v,str): v=json.loads(v)
    require(isinstance(v,list) and len(v)==n and all(isinstance(x,(float,int)) and not isinstance(x,bool) for x in v),f'{name}: expected {n} numeric values')
    a=np.asarray(v,dtype=np.float64); require(np.isfinite(a).all(),f'{name}: nonfinite values'); return a


def vsr(dataset,n,session):
    p=dataset/'vsr_mmap'/'manifest.json'; j=read_json(p)
    require(j.get('orbit3d_cache_type')=='orbit3d_vsr_mmap_batch' and j['view_count']==n and j['dtype']=='torch.float32',f'{p}: invalid VSR manifest')
    require(j.get('session_id')==session,f'{p}: VSR session mismatch')
    shape=tuple(j['shape']); require(len(shape)==4 and shape[0]==n and all(int(x)>0 for x in shape),f'{p}: invalid shape')
    raw=p.parent/'views_float32.raw'; require(raw.stat().st_size==math.prod(shape)*4==j['file_size'],f'{p}: raw file size mismatch')
    return j,raw


def read_fields(path):
    j=read_json(path/'item.json'); t=j['tree']; require(t['kind']=='bundle' and len(t['values'])==1,f'{path}: invalid bundle')
    return j,encoded_dict(t['values'][0])


def tensor(f,node):
    require(node['kind']=='torch','expected tensor')
    t=f.get_tensor(node['key']); require(list(t.shape)==node['shape'],'tensor schema mismatch'); return t


def equal_field(fa,fb,a,b):
    if a['shape']!=b['shape'] or a['dtype']!=b['dtype']: return False
    return bool(torch.equal(tensor(fa,a),tensor(fb,b)))


def make_rig(base,yaw,fov,name,source):
    j=copy.deepcopy(base); j['source']='GS64 experimental derived rig; NOT native PIXAL3D_MV_VIEWS export'; j['gs64_variant']=name; j['gs64_provenance']=source
    j.pop('shape_input_audit_sha256',None)
    for i,v in enumerate(j['views']):
        c=np.asarray(base['views'][i]['camera_to_world'],dtype=np.float64)
        nominal=math.atan2(c[0,3],-c[1,3]); d=math.radians(float(yaw[i]))-nominal
        Q=np.array([[math.cos(d),-math.sin(d),0,0],[math.sin(d),math.cos(d),0,0],[0,0,1,0],[0,0,0,1]])
        c=Q@c if name in ('yaw','yaw_fov') else c; w2c=np.linalg.inv(c); f=math.radians(float(fov[i]))
        v.update(camera_to_world=c.tolist(),world_to_camera=w2c.tolist(),camera_angle_x_rad=f,camera_angle_x_deg=float(fov[i]),gs64_yaw_deg=float(yaw[i]))
        # Recompute every convenience K; native and 512/1024 keys are WxH.
        for key in list(v.get('derived_centered_K_pixels',{})):
            w,h=map(int,key.split('x')); focal=w/2/math.tan(f/2)
            v['derived_centered_K_pixels'][key]=[[focal,0,w/2],[0,focal,h/2],[0,0,1]]
    j['camera_bundle_sha256']=hashlib.sha256(b''.join(np.asarray(a,dtype='<f4').tobytes(order='C') for a in ([v['camera_to_world'] for v in j['views']],[v['camera_angle_x_rad'] for v in j['views']],[v['camera_distance'] for v in j['views']]))).hexdigest()
    return j


def evaluate_rigs(rigs, tracks_path, size):
    # Camera-only; no MoGe depth. Exactly the same held-out observations and
    # same two anchor views per track in every variant; no rig-specific pruning.
    groups=defaultdict(list)
    with tracks_path.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['split']=='holdout': groups[int(r['track'])].append((int(r['view']),float(r['u']),float(r['v'])))
    models={}
    for name,j in rigs.items():
        v=j['views']; c=np.asarray([x['camera_to_world'] for x in v]); dist=v[0]['camera_distance']; m=j['mesh_scale']
        F=np.array([[1.,0,0,0],[0,0,-1.,-dist],[0,1.,0,0],[0,0,0,1.]])
        A=F@np.linalg.inv(c[0])@c
        C=m*(A[:,:3,3]@B); R=np.array([B.T@a[:3,:3]@D for a in A]); focal=np.array([size/2/math.tan(x['camera_angle_x_rad']/2) for x in v]); models[name]=(C,R,focal)
    C0=models['baseline'][0]; errs={k:[] for k in models}; bad={k:0 for k in models}; invalid={k:0 for k in models}; total=0; used=0
    for tr in groups.values():
        if len(tr)<3: continue
        v=np.asarray([x[0] for x in tr]); uv=np.asarray([x[1:] for x in tr]); require(len(set(v))==len(v) and np.all((v>=0)&(v<len(C0))) and np.isfinite(uv).all(),'invalid track observations')
        pair=np.unravel_index(np.argmax(np.linalg.norm(C0[v,None,:]-C0[v][None,:,:],axis=-1)),(len(v),len(v)))
        test=np.array([k for k in range(len(v)) if k not in pair]); total+=len(test); used+=1
        for name,(C,R,focal) in models.items():
            r=np.column_stack(((uv-(size-1)/2)/focal[v,None],np.ones(len(v))))
            rays=np.einsum('nij,nj->ni',R[v],r); rays/=np.linalg.norm(rays,axis=1,keepdims=True)
            rr=rays[list(pair)]; cc=C[v[list(pair)]]; M=np.eye(3)[None]-rr[:,:,None]*rr[:,None,:]
            q=np.linalg.lstsq(M.sum(0),np.einsum('nij,nj->i',M,cc),rcond=None)[0]
            pc=np.einsum('ni,nij->nj',q-C[v],R[v]); good=np.isfinite(pc).all(1)&(pc[:,2]>1e-9)
            # A bad anchor pair is not a valid triangulation; count all test observations as failures.
            if not good[list(pair)].all(): bad[name]+=1; invalid[name]+=len(test); continue
            ok=test[good[test]]; invalid[name]+=len(test)-len(ok)
            if len(ok):
                pred=pc[ok,:2]/pc[ok,2,None]*focal[v[ok],None]+(size-1)/2
                errs[name].extend(np.linalg.norm(pred-uv[ok],axis=1).tolist())
    return dict(track_count=used,test_observations=total,variants={k:dict(reprojection_px=stats(v),invalid_test_observations=invalid[k],bad_anchor_tracks=bad[k],fraction_over_2p5_px_or_invalid=(sum(x>2.5 for x in v)+invalid[k])/max(total,1)) for k,v in errs.items()},notes=['Same accepted historical holdout tracks; baseline selection bias remains.','Two maximally separated baseline camera centers fix the anchor pair across variants. All other observations are evaluated without rejecting high errors.','No depth or pose optimization; focal changes at fixed historical orbit distance.'])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--yaws',type=Path,required=True); p.add_argument('--old-a0',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--fov-tolerance-deg',type=float,default=.01); p.add_argument('--old-tracks',type=Path); p.add_argument('--feature-resolution',type=int,default=1024); p.add_argument('--skip-vsr-hash',action='store_true',help='Skip expensive full raw file comparison; does not establish identical VSR frames'); a=p.parse_args()
    dataset=a.dataset.resolve(); out=a.output.resolve(); require(not out.exists() and not out.is_relative_to(dataset),'Output must be new and outside dataset')
    require(a.fov_tolerance_deg>0 and a.feature_resolution>0,'invalid options')
    old=read_json(a.old_a0/'geometry_report.json'); s=old['summary']; n=int(s['views']); old_ds=Path(s['dataset']).resolve(); require(dataset!=old_ds and not out.is_relative_to(old_ds),'Need separate new dataset and output')
    require(len(old['per_view'])==n,'Old A0 rows mismatch'); base_path=Path(s['cameras']); base,_,_,_=camera_bundle(base_path,n,s['shape_input_audit_sha256']); require(base['camera_bundle_sha256']==s['camera_sha256'],'old camera changed')
    old_manifest,om,odirs=load_manifest(old_ds,n); require(sha_file(old_manifest)==s['manifest_sha256'],'old Unified manifest changed'); new_manifest,nm,ndirs=load_manifest(dataset,n)
    vm,raw=vsr(dataset,n,nm['session_id']); ovm,oraw=vsr(old_ds,n,om['session_id']); requested=array1(vm.get('per_view_fov_deg'),n,'VSR per_view_fov_deg'); require(np.all((requested>0)&(requested<=170)),'invalid requested FOV')
    yaw=array1(read_json(a.yaws),n,'estimated yaw'); require(np.all((yaw>=0)&(yaw<360)) and abs(yaw[0])<1e-6,'expected clockwise-positive [0,360) yaw and first view 0')
    centers=np.asarray([v['camera_to_world'] for v in base['views']]); nominal=np.degrees(np.arctan2(centers[:,0,3],-centers[:,1,3]))%360; nominal[0]=0
    require(np.allclose(centers[:,2,3],0,atol=1e-5),'baseline not horizontal orbit')
    require(np.allclose((nominal-np.arange(n)*360/n+180)%360-180,0,atol=1e-3),'baseline not nominal uniform yaw order')
    delta=(yaw-nominal+180)%360-180; old_fov=np.array([v['camera_angle_x_deg'] for v in base['views']]); rows=[]; actual=[]
    # Read only K and compare same-index conditioning and mask, one field at a time.
    for i,(npth,opth) in enumerate(zip(ndirs,odirs)):
        nj,nf=read_fields(npth); oj,of=read_fields(opth)
        require(nj['iteration_index']==i and oj['iteration_index']==i and nj['session_id']==nm['session_id'] and oj['session_id']==om['session_id'],f'view {i}: session or order mismatch')
        mg=encoded_dict(nf['moge_geometry']); shape=mg['points']['shape']; h,w=shape[1:3]; mask_shape=nf['mask']['shape']; old_shape=of['mask']['shape']
        require(shape==[1,h,w,3] and h==w and mask_shape==[1,h,w] and [w,h]==base['native_image_size_wh'],f'view {i}: new canvas differs from historical camera grid; export fresh nominal cameras instead of reusing old radius')
        with safe_open(str(npth/'tensors.safetensors'),framework='pt',device='cpu') as fn, safe_open(str(opth/'tensors.safetensors'),framework='pt',device='cpu') as fo:
            K=tensor(fn,mg['intrinsics'])[0].double().numpy(); require(K.shape==(3,3) and np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0 and np.allclose(K[2],[0,0,1],atol=1e-5),f'view {i}: invalid K')
            require(np.allclose([K[0,2],K[1,2]],[.5,.5],atol=1e-5) and abs(K[0,1])<1e-5 and abs(K[1,0])<1e-5 and abs(K[0,0]-K[1,1])/K[0,0]<1e-5,f'view {i}: non-centered or anisotropic normalized K, not representable by scalar FOV')
            fov=math.degrees(2*math.atan(.5/K[0,0])); actual.append(fov)
            image_same=equal_field(fn,fo,nf['image'],of['image']); mask_exact=equal_field(fn,fo,nf['mask'],of['mask'])
            mask_same=bool(torch.equal(tensor(fn,nf['mask'])>.5,tensor(fo,of['mask'])>.5)) if mask_shape==old_shape else False
        rows.append(dict(view=i,nominal_yaw_deg=float(nominal[i]),estimated_yaw_deg=float(yaw[i]),yaw_delta_deg=float(delta[i]),old_fov_deg=float(old_fov[i]),requested_fov_deg=float(requested[i]),actual_fov_deg=fov,abs_fov_error_deg=abs(fov-requested[i]),conditioning_image_equal=image_same,foreground_mask_equal=mask_same,foreground_mask_float_equal=mask_exact))
        if (i+1)%10==0 or i==0: print(f'[{i+1}/{n}] requested={requested[i]:.6f} actual={fov:.6f} yaw={yaw[i]:.6f} image_equal={image_same} mask_equal={mask_same}',flush=True)
    actual=np.array(actual); errors=np.abs(actual-requested); fov_ok=bool(np.all(errors<=a.fov_tolerance_deg)); image_equal=sum(r['conditioning_image_equal'] for r in rows); mask_equal=sum(r['foreground_mask_equal'] for r in rows)
    raw_equal=None
    if not a.skip_vsr_hash:
        print('Comparing complete old/new VSR mmap files (streamed SHA256)...',flush=True)
        raw_equal=bool(vm['shape']==ovm['shape'] and sha_file(raw)==sha_file(oraw))
    summary=dict(stage='GS64-A0.3',dataset=str(dataset),old_dataset=str(old_ds),views=n,new_manifest_sha256=sha_file(new_manifest),old_manifest_sha256=s['manifest_sha256'],fov_verified_views=int((errors<=a.fov_tolerance_deg).sum()),fov_tolerance_deg=a.fov_tolerance_deg,fov_verification_pass=fov_ok,requested_fov_deg=stats(requested),actual_fov_deg=stats(actual),abs_fov_error_deg=stats(errors),fov_change_from_old_deg=stats(actual-old_fov),yaw_delta_deg=stats(delta),abs_yaw_delta_deg=stats(np.abs(delta)),conditioning_image_equal_views=image_equal,foreground_mask_equal_views=mask_equal,foreground_mask_float_equal_views=sum(r['foreground_mask_float_equal'] for r in rows),vsr_raw_bitwise_equal=raw_equal,rigs={},camera_comparison=None,notes=['Actual FOV is reconstructed from stored normalized MoGe K, not the manifest alone.','Comparison uses old historical camera distance and mesh_scale. No per-view distance refitting.','Foreground equality uses the A0 threshold >0.5; float equality is separately reported. Bitwise image equality is strict; a different image does not itself prove a different physical view.','Yaw list order is assumed to match the new VSR manifest; no source-frame index provenance supplied by the list itself.','Experimental rigs are not exports of actual native Pixal3D runtime cameras.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gs64_a03_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir()
        with (work/'per_view_camera_statistics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        if fov_ok and mask_equal==n:
            source=dict(baseline_camera=str(base_path),baseline_camera_sha256=base['camera_bundle_sha256'],new_dataset=str(dataset),new_manifest_sha256=summary['new_manifest_sha256'],yaw_file=str(a.yaws.resolve()),yaw_sha256=sha_file(a.yaws),distance_policy='fixed historical per-view distance',fov_source='stored MoGe normalized intrinsics; verified against VSR manifest')
            variants={'baseline':(nominal,old_fov),'yaw':(yaw,old_fov),'fov':(nominal,actual),'yaw_fov':(yaw,actual)}; rigs={}
            for name,(yy,ff) in variants.items():
                j=copy.deepcopy(base) if name=='baseline' else make_rig(base,yy,ff,name,source); fn=f'camera_config_{name}.json'; path=work/fn; write_json(path,j); fingerprint=audit_sha(j); camera_bundle(path,n,fingerprint)
                rigs[name]=j; summary['rigs'][name]=dict(path=str(out/fn),shape_input_audit_sha256=fingerprint,camera_bundle_sha256=j['camera_bundle_sha256'],compatible_with_new_moge_intrinsics=name in ('fov','yaw_fov'))
            if a.old_tracks and image_equal==n and raw_equal is not False:
                summary['camera_comparison']=evaluate_rigs(rigs,a.old_tracks,a.feature_resolution)
            elif a.old_tracks:
                summary['notes'].append('Historical track comparison skipped: old/new conditioning images or VSR frames are not bitwise identical. Re-extract tracks for the new dataset.')
        else:
            summary['notes'].append('No camera rigs emitted: FOV verification or thresholded foreground mask equality failed. Historical scale/framing must not be reused blindly.')
        write_json(work/'summary.json',summary); work.rename(out)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    if not summary['rigs']: raise SystemExit(2)

if __name__=='__main__': main()
