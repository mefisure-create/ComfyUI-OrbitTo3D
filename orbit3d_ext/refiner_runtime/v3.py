# Inference subset of orbit_ss64_refiner_mge64_v3.py; selected definitions copied verbatim.
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
from . import v1,v2,cg,old,r1

REQ=v1.req

N=64**3

CHANNELS=['point_raw_view_support','point_masked_view_support','point_masked_near1_view_support','point_raw_distance','point_masked_distance','point_cross_foreground_fraction','point_cross_background_fraction','point_cross_projection_coverage','point_cross_free_conflict','point_cross_depth_coverage','point_raw_centroid_dispersion','point_masked_sector_breadth']

WORLD_TO_NATIVE=np.array([[1,0,0],[0,0,1],[0,-1,0]],np.float32)

FLIP=np.array([1,-1,-1],np.float32)

def voxel_coords(points,c,gauge,scale):
    world=(points*FLIP*np.float32(gauge))@c[:3,:3].T+c[:3,3]
    q=(world@WORLD_TO_NATIVE.T*np.float32(scale)+.5)*64
    return world,q

def linear(q):
    i=np.floor(q).astype(np.int64);return (i[:,0]*64+i[:,1])*64+i[:,2]

def cross_evidence(world,source,maps,cams,fovs,scale):
    # Each source point is tested at its actual position, NOT its voxel center.
    n=len(world);counts=np.zeros((5,n),np.float32)
    for j,(z,alpha,valid,gauge) in enumerate(maps):
        if j==source:continue
        x,y,cz,projected,_=v1.project(world,cams[j],fovs[j]);H,W=z.shape
        ix=np.rint((x+.5)*(W/512.)-.5).astype(np.int64).clip(0,W-1);iy=np.rint((y+.5)*(H/512.)-.5).astype(np.int64).clip(0,H-1)
        a=alpha[iy,ix];use=projected&valid[iy,ix];d=(cz-z[iy,ix]*gauge)*(64*scale);use &= np.isfinite(d)
        counts[0]+=projected;counts[1]+=projected&(a>.9);counts[2]+=projected&(a<.1);counts[3]+=use;counts[4]+=use&(d< -1.5)
    proj,fg,bg,use,free=counts
    keep=(bg==0)&(fg>0)
    feats=np.stack([v1.divide(fg,proj),v1.divide(bg,proj),proj/(len(maps)-1),v1.divide(free,use),v1.divide(use,proj)])
    return keep,feats

def bmean(ids,values,n):
    return v1.divide(np.bincount(ids,weights=values,minlength=N),n)

def distance(points):
    if not points or sum(len(q) for q in points)==0:return np.ones(N,np.float32)
    q=(np.indices((64,64,64),dtype=np.float32).reshape(3,-1).T+.5)
    tree=cKDTree(np.concatenate(points,axis=0));d=tree.query(q,k=1,distance_upper_bound=8.,workers=2)[0]
    return np.minimum(d,8).astype(np.float32)/8

def aggregate(samples,maps,cams,fovs,scale,interrupt=lambda:None):
    V=len(maps);REQ(V>=2 and len(samples)==V,'Need >=2 matched views')
    raw=np.zeros(N,np.float32);masked=raw.copy();near=raw.copy();sumstats=np.zeros((5,N),np.float32);cent=np.zeros((3,N),np.float32);cent2=raw.copy();sectors=np.zeros((4,N),bool);raw_pts=[];keep_pts=[];reports=[]
    for i,points in enumerate(samples):
        interrupt()
        if (i+1)%10==0:print(f"[Orbit Refiner] V3 {i+1}/{V}",flush=True)
        world,q=voxel_coords(points,cams[i],maps[i][3],scale);inside=np.isfinite(q).all(1)&((q>=0)&(q<64)).all(1);world=world[inside];q=q[inside]
        keep,s=cross_evidence(world,i,maps,cams,fovs,scale);ids=linear(q);ki=ids[keep];n=np.bincount(ids,minlength=N);hit=n>0;mh=np.bincount(ki,minlength=N)>0
        raw+=hit;masked+=mh;near+=maximum_filter(mh.reshape(64,64,64),size=3,mode='constant',cval=0).ravel();sectors[v2.sector(cams[i])[0]]|=mh
        for k in range(5):sumstats[k]+=bmean(ids,s[k],n)
        # Subtract bin origin for stable within-cell variance computation.
        frac=q-np.floor(q);cc=np.stack([bmean(ids,frac[:,k],n) for k in range(3)]);cent+=cc;cent2+=(cc*cc).sum(0)
        raw_pts.append(q);keep_pts.append(q[keep]);reports.append(dict(view=i,sampled=len(points),in_grid=len(q),strict_kept=int(keep.sum()),raw_cells=int(hit.sum()),strict_cells=int(mh.sum()),background_conflict_points=int((s[1]>0).sum()),mean_cross_coverage=float(s[2].mean()) if len(q) else 0.,mean_free_conflict=float(s[3].mean()) if len(q) else 0.))
    m=np.stack([v1.divide(c,raw) for c in cent]);disp=np.sqrt(np.maximum(v1.divide(cent2,raw)-(m*m).sum(0),0)/3);disp[raw<2]=0
    x=np.stack([raw/V,masked/V,near/V,distance(raw_pts),distance(keep_pts),*[v1.divide(s,raw) for s in sumstats],disp,sectors.sum(0)/4])
    REQ(x.shape==(len(CHANNELS),N) and np.isfinite(x).all() and x.min()>=-1e-6 and x.max()<=1.00001,'Feature range')
    REQ(np.all(masked<=raw) and np.all(x[4]+1e-6>=x[3]),'Mask gating invariant')
    x=np.clip(x,0,1).reshape(len(CHANNELS),64,64,64).astype(np.float16)
    return x,reports

class PointCG(cg.CG):
    def __init__(self):
        super().__init__();stem=self.stem;self.stem=nn.Conv3d(44+len(CHANNELS),r1.WIDTHS[0],3,padding=1)
        with torch.no_grad():self.stem.weight.zero_();self.stem.weight[:,:44].copy_(stem.weight);self.stem.bias.copy_(stem.bias)
    def forward(self,x,proj,glob):
        REQ(tuple(x.shape[1:])==(44+len(CHANNELS),64,64,64),'Invalid V3 input')
        REQ(tuple(proj.shape)==(len(x),4096,1024) and tuple(glob.shape)==(len(x),5,1024),'Invalid conditioning')
        h=self.stem(x);s=[]
        for i,b in enumerate(self.enc):
            if i==2:
                c=old.projection_grid(self.proj_reduce(proj));z=self.global_reduce(self.global_norm(glob).flatten(1))[:,:,None,None,None].expand(-1,-1,16,16,16);h=h+self.fuse(torch.cat((c,z),dim=1)).to(h.dtype)
            h=b(h);s.append(h)
            if i<len(self.down):h=self.down[i](h)
        for i in reversed(range(len(self.up))):h=self.dec[i](torch.cat((self.up[i](torch.nn.functional.interpolate(h,scale_factor=2,mode='nearest')),s[i]),1))
        return self.head(h)
