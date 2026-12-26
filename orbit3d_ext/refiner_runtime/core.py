"""Live Pixal3D MV -> frozen MGE64 and Hybrid A inference, no dataset access."""
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
import torch
from PIL import Image
from . import v1,v2,v3,v4,hd,r3,completion,memory

REQ=v1.req
KEYS=('geometry_evidence','point_evidence','cross_evidence')
SHAPES=((41,64,64,64),(12,64,64,64),(12,64,64,64))
PARAMS=(3420330,3428106)
PROFILES=('max_iou','high_precision_joint','strict_joint','full_budget_4_4','fixed_5000_4_4')
DEFAULT_SUMMARY='/mnt/orbit-data/orbit3d-gt-dataset-mge-rebuild-v1/experiments/ss64_refiner/hybrid_scaling_v1/summary.json'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def as_np(x):
    return x.detach().to(device='cpu',dtype=torch.float32).numpy()

def cameras(views):
    C=as_np(views['transform_matrix']);fov=as_np(views['camera_angle_x']);dist=as_np(views['camera_distance']);scale=float(views['mesh_scale']);V=C.shape[1]
    REQ(V in (24,120) and C.shape==(1,V,4,4) and fov.shape==dist.shape==(1,V),'Refiner v1 requires one object, 24 or 120 views')
    C=C[0];fov=fov[0];dist=dist[0]
    REQ(np.isfinite(C).all() and np.isfinite(fov).all() and np.isfinite(dist).all() and np.all((fov>0)&(fov<np.pi)) and np.all(dist>0) and np.isfinite(scale) and scale>0,'Invalid camera values')
    REQ(np.max(np.abs(dist-np.linalg.norm(C[:,:3,3],axis=1)))<1e-5,'Camera distance mismatch')
    F=np.array([[1,0,0,0],[0,0,-1,-dist[0]],[0,1,0,0],[0,0,0,1]],np.float32)
    calc=F@np.linalg.inv(C[0])@C
    yaw=np.array([v2.sector(c)[1] for c in calc]);expected=np.arange(V)*360/V
    REQ(np.max(np.abs((yaw-expected+180)%360-180))<1e-3,'Refiner v1 requires ordered, full, uniform positive yaw orbit')
    REQ(np.max(np.abs(calc[:,2,3]))<1e-4*max(1,float(dist.max())),'Refiner v1 requires yaw-only cameras')
    REQ(np.bincount([v2.sector(c)[0] for c in calc],minlength=4).tolist()==[V//4]*4,'Invalid sectors')
    return calc,fov,scale

class NativeAlpha:
    """Exactly the training nearest expansion of the Lanczos 512 alpha, indexed lazily."""
    def __init__(self,pil,H,W):
        REQ(pil.mode=='RGBA' and pil.size==(W,H),'Clay/MoGe sizes differ')
        self.a=np.asarray(pil.resize((512,512),Image.Resampling.LANCZOS).getchannel('A'),dtype=np.float32)/255.
        self.iy=np.floor(np.arange(H)*512/H).astype(int);self.ix=np.floor(np.arange(W)*512/W).astype(int)
    def __getitem__(self,key):
        y,x=key;return self.a[self.iy[y],self.ix[x]]
    def dense(self):return self.a[self.iy[:,None],self.ix[None,:]]

def view_fields(views,i):
    geo=views['ss_geometry'];p=as_np(geo['points'][0,i]);n=as_np(geo['normal'][0,i]);depth=as_np(geo['depth'][0,i]);mask=geo['mask'][0,i].detach().cpu().numpy().astype(bool);K=as_np(geo['intrinsics'][0,i]);H,W=p.shape[:2]
    REQ(p.shape==n.shape==(H,W,3) and depth.shape==mask.shape==(H,W) and K.shape==(3,3),'MoGe field shape mismatch')
    alpha=NativeAlpha(views['native_images'][i],H,W);z=p[...,2]
    valid=mask&np.isfinite(p).all(-1)&(z>0)&(alpha.dense()>.5)
    REQ(np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0,'Invalid MoGe intrinsics')
    dv=valid&np.isfinite(depth)&(depth>0);REQ(dv.sum()>64,'Too few valid depth pixels')
    rel=np.abs(z[dv]-depth[dv])/np.maximum(z[dv],1e-8);REQ(np.quantile(rel,.99)<.01,'MoGe points.z and depth disagree')
    return p,n,z,alpha,valid,K

def thread_limit():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1,user_api='blas')
    except ImportError:
        print('[Orbit Refiner] threadpoolctl unavailable; BLAS may run more slowly',flush=True)
        return contextlib.nullcontext()

def evidence(views,scratch_root,interrupt=lambda:None):
    """Same frozen kernels; Z/valid are temporary disk-backed arrays; alpha is compact exact indexing."""
    cams,fovs,scale=cameras(views);V=len(cams);N=64**3
    REQ('ss_geometry' in views and 'native_images' in views,'Missing MoGe or native RGBA in PIXAL3D_MV_VIEWS')
    geo=views['ss_geometry'];ps=tuple(geo['points'].shape);REQ(len(ps)==5 and ps[:2]==(1,V) and ps[-1]==3,'Invalid MoGe points batch');H,W=ps[2:4]
    REQ(H==W and len(views['native_images'])==V,'Expected aligned square views')
    for k,shape in {'normal':ps,'depth':(1,V,H,W),'mask':(1,V,H,W),'intrinsics':(1,V,3,3)}.items():REQ(tuple(geo[k].shape)==shape,'Missing or mismatched '+k)
    root=Path(scratch_root).expanduser();root.mkdir(parents=True,exist_ok=True);needed=V*H*W*5
    REQ(shutil.disk_usage(root).free>needed+512*2**20,'Not enough scratch disk for MGE depth/valid maps')
    js=v4.neighbors(cams);world=v1.points_grid(scale);acc=np.zeros((8,N),np.float32);acc[7]=8;ind=acc.copy();sa=np.zeros((4,6,N),np.float32);counts=[0]*4;dist=np.zeros((4,N),np.float32);dist[2]=1;dist[3]=-1;norm=np.zeros((4,N),np.float32);A=v2.matrix('x,y,z')
    reader=views.get('orbit3d_moge_cache_reader');start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='orbit-refiner-mge-',dir=root) as td, thread_limit():
        zs=np.memmap(Path(td)/'z.bin',mode='w+',dtype=np.float32,shape=(V,H,W));vs=np.memmap(Path(td)/'valid.bin',mode='w+',dtype=np.bool_,shape=(V,H,W));maps=[];samples=[];targets=[]
        try:
            for i in range(V):
                interrupt();p,n,z,al,valid,K=view_fields(views,i);s,_=v2.sector(cams[i]);counts[s]+=1
                meta=v2.accumulate_extra(world,cams[i],fovs[i],scale,z,al,valid,K,n,'signed',A,acc,sa[s],dist,norm)
                v1.accumulate(world,cams[i],fovs[i],scale,z,al,valid,K,ind);gauge=float(meta['gauge']);stride=max(1,int(np.ceil(max(H,W)/512)));sl=np.s_[stride//2::stride,stride//2::stride]
                pp=p[sl][valid[sl]].copy();nn=n[sl][valid[sl]].copy();REQ(len(pp)>0,'Empty source view')
                samples.append(pp);targets.append(v4.prepare(pp,nn,cams[i],gauge,scale));zs[i]=z;vs[i]=valid;maps.append((zs[i],al,vs[i],gauge))
                del p,n,z,valid,pp,nn
                if reader is not None:reader.clear()
                if i==0 or (i+1)%10==0:
                    print(f'[Orbit Refiner] MGE views {i+1}/{V}',flush=True);memory.log('MGE native views','PROGRESS',view=i+1,total=V)
            zs.flush();vs.flush()
            with memory.stage('MGE V2 finalize'):
                x2=hd.make_v2(acc,sa,counts,dist,norm,V);REQ(np.array_equal(x2[:8],v1.features(ind,V)),'V1 prefix mismatch')
            del acc,ind,sa,dist,norm,world;gc.collect();interrupt()
            with memory.stage('MGE V3 cross-view point evidence'):
                x3,_=v3.aggregate(samples,maps,cams,fovs,scale,interrupt)
            samples.clear();gc.collect();interrupt()
            with memory.stage('MGE V4 local cross-view consistency'):
                x4,_=v4.aggregate(targets,maps,cams,fovs,scale,js,interrupt)
            interrupt()
        finally:
            if reader is not None:reader.clear()
            maps.clear();samples.clear();targets.clear();del zs,vs;gc.collect()
    result=dict(zip(KEYS,(torch.from_numpy(x2),torch.from_numpy(x3),torch.from_numpy(x4))))
    validate_evidence(result);print(f'[Orbit Refiner] MGE ready {time.monotonic()-start:.1f}s; {V} views; native {W}x{H}',flush=True)
    return result

def validate_evidence(e):
    for k,shape in zip(KEYS,SHAPES):
        t=e[k];REQ(torch.is_tensor(t) and tuple(t.shape)==shape and t.dtype==torch.float16 and bool(torch.isfinite(t).all()),'Invalid '+k)
        REQ(float(t.min())>=(-1 if k==KEYS[0] else 0) and float(t.max())<=1,'Invalid evidence range '+k)

def validate_condition(cond):
    for k,shape in [('proj',(1,4096,1024)),('global',(1,5,1024))]:
        t=cond[k];REQ(torch.is_tensor(t) and tuple(t.shape)==shape and t.dtype==torch.float32 and bool(torch.isfinite(t).all()),'Invalid SS conditioning '+k)

def input_from_logits(logits,coords=None):
    REQ(torch.is_tensor(logits) and tuple(logits.shape)==(1,1,64,64,64) and bool(torch.isfinite(logits).all()),'Invalid RAW logits')
    l=as_np(logits)[0,0];x=r3.make_input(l>0,l);p=x[0]>0
    if coords is not None:
        c=coords.detach().cpu();REQ(c.ndim==2 and c.shape[1]==4 and c.dtype in (torch.int32,torch.int64) and len(c)>0 and bool((c[:,0]==0).all() and (c[:,1:]>=0).all() and (c[:,1:]<64).all()),'Invalid T5SA coords');c=c.numpy();m=completion.mask_from_coords(c);REQ(m.sum()==len(c) and np.array_equal(m,p),'T5SA coords do not match captured logits')
    return torch.from_numpy(x)

def resolve_summary(path,n,profile):
    p=Path(path).expanduser().resolve();s=json.loads(p.read_text());REQ(s.get('format')=='orbit3d_hybrid_a_scaling_v1','Unsupported Hybrid summary format')
    REQ(str(n) in s['runs'] and s['complete'].get(str(n)),'Requested N is not completed');r=s['runs'][str(n)];REQ(r['n']==n and r['plan_sha256']==s['plan_sha256'],'Run/summary binding mismatch')
    op=r['profiles'][profile];REQ(op['add_model']=='V3' and op['remove_model']=='V4','Not Hybrid A')
    refs=[r['checkpoint_refs'][tag][str(op[k])] for tag,k in [('V3','add_step'),('V4','remove_step')]]
    return op,refs

def load_model(cls,ref,step,params):
    p=Path(ref['path']).expanduser();REQ(p.is_file() and p.stat().st_size==ref['bytes'] and sha(p)==ref['sha256'],'Checkpoint missing or SHA mismatch: '+str(p));ck=torch.load(p,map_location='cpu',weights_only=True);REQ(ck['step']==step,'Checkpoint step mismatch')
    with torch.random.fork_rng(devices=[]):model=cls()
    REQ(sum(x.numel() for x in model.parameters())==params,'Architecture parameter count mismatch');model.load_state_dict(ck['model'],strict=True);return model.eval()

def _run_head(cls,keys,head,step,params,ref,x,cond,ev,device,interrupt,min_free_mib):
    label='V3 ADD' if head==0 else 'V4 REMOVE'
    model=a=proj=glob=out=None;cpu_started=False;gpu_started=False
    try:
        interrupt();memory.guard(device,min_free_mib)
        cpu_started=True
        with memory.stage(label+' CPU checkpoint load',device):
            model=load_model(cls,ref,step,params)
        interrupt()
        memory.guard(device,min_free_mib);gpu_started=True
        with memory.stage(label+' GPU load',device):
            model.to(device)
            a=torch.cat([x]+[ev[k].float() for k in keys],dim=0)[None].to(device)
            proj=cond['proj'].to(device);glob=cond['global'].to(device)
        interrupt()
        with memory.stage(label+' inference',device):
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(a,proj,glob)
            # CPU transfer waits for the relevant CUDA work; no new global sync.
            s=out[0,head].float().cpu().numpy().copy();REQ(np.isfinite(s).all(),'Nonfinite Refiner scores')
        interrupt();return s
    except BaseException as exc:
        memory.clear_failure_frames(exc);raise
    finally:
        # Clear every owned reference BEFORE collecting/releasing cache.
        model=a=proj=glob=out=None
        if cpu_started:
            memory.cleanup(device if gpu_started else torch.device('cpu'));memory.log(label,'RELEASED_OWNED_REFERENCES',device)
        else:memory.log(label,'NO_MODEL_LOADED',device)

@torch.inference_mode()
def refine(logits,cond,ev,op,refs,device,coords=None,interrupt=lambda:None,min_free_mib=0):
    device=torch.device(device);REQ(device.type=='cuda' and torch.cuda.is_bf16_supported(),'Refiner requires CUDA BF16 (same as validation)');validate_condition(cond);validate_evidence(ev);x=input_from_logits(logits,coords);p=x[0].numpy()>0
    scores=[]
    with memory.stage('Hybrid A',device):
        for cls,keys,head,step,params,ref in [(v3.PointCG,KEYS[:2],0,op['add_step'],PARAMS[0],refs[0]),(v4.CrossCG,KEYS,1,op['remove_step'],PARAMS[1],refs[1])]:
            scores.append(_run_head(cls,keys,head,step,params,ref,x,cond,ev,device,interrupt,min_free_mib))
        interrupt()
        add=(~p)&(scores[0]>=op['add_threshold']);remove=p&(scores[1]>=op['remove_threshold']);q=(p&~remove)|add;REQ(q.any(),'Refiner produced empty occupancy')
        c=torch.from_numpy(completion.coords_from_mask(q))
    memory.log('Hybrid A','READY_FOR_SHAPE',device)
    return c,int(add.sum()),int(remove.sum())
