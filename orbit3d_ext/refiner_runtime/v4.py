# Inference subset of orbit_ss64_refiner_mge64_v4.py; selected definitions copied verbatim.
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from . import v3 as pg
from . import v1,v2,cg,old,r1

REQ=v1.req

N=64**3

CHANNELS=['cross_local_depth_coverage','cross_local_occluded_fraction','cross_local_nn_within1','cross_local_nn_within2','cross_local_nn_mean','cross_local_nn_min','cross_local_nn_std','cross_local_normal_agreement','cross_local_normal_coverage','cross_local_plane_distance','cross_local_cycle_within1','cross_local_ray_agreement']

def neighbors(cams):
    y=np.array([v2.sector(c)[1] for c in cams],dtype=float)
    # sector() returns yaw in degrees; test below checks physical separation.
    result=[]
    for i in range(len(y)):
        idx=[]
        for d in (-30,-15,15,30):
            err=np.abs((y-y[i]-d+180)%360-180);err[i]=np.inf;j=int(err.argmin());REQ(err[j]<1e-3,'Expected exact 15deg yaw spacing');idx.append(j)
        REQ(len(set(idx))==4,'Repeated neighbor');result.append(idx)
    return result

def prepare(points,normals,c,gauge,scale):
    world,q=pg.voxel_coords(points,c,gauge,scale);ok=np.isfinite(q).all(1)&((q>=0)&(q<64)).all(1)
    normals=normals[ok];good=np.isfinite(normals).all(1)&(np.linalg.norm(normals,axis=1)>.5)&(np.linalg.norm(normals,axis=1)<1.5)
    normal=np.zeros((int(ok.sum()),3),np.float32);normal[good]=v2.unit((normals[good]*pg.FLIP)@c[:3,:3].T@pg.WORLD_TO_NATIVE.T)[0]
    q=q[ok].astype(np.float32);REQ(len(q)>0,'Empty in-grid source view')
    return dict(world=world[ok],q=q,normal=normal,normal_valid=good,tree=cKDTree(q))

def comparisons(src,targets,maps,cams,fovs,scale,js):
    q=src['q'];world=src['world'];n=len(q);valid=np.zeros(n,np.float32);occ=valid.copy();comp=valid.copy();close1=valid.copy();close2=valid.copy();ds=valid.copy();ds2=valid.copy();dm=np.full(n,8,np.float32);nc=valid.copy();na=valid.copy();plane=valid.copy();cycle=valid.copy();ray=valid.copy()
    for j in js:
        z,al,use0,gauge=maps[j];H,W=z.shape;x,y,cz,projected,_=v1.project(world,cams[j],fovs[j]);ix=np.rint((x+.5)*(W/512.)-.5).astype(np.int64).clip(0,W-1);iy=np.rint((y+.5)*(H/512.)-.5).astype(np.int64).clip(0,H-1)
        residual=(cz-z[iy,ix]*gauge)*(64*scale);use=projected&use0[iy,ix]&(al[iy,ix]>.9)&np.isfinite(residual);occluded=use&(residual>1.5);eligible=use&~occluded
        valid+=use;occ+=occluded;comp+=eligible;ray+=eligible&(np.abs(residual)<=1.5)
        ids=np.flatnonzero(eligible)
        if not len(ids):continue
        t=targets[j];dd,ii=t['tree'].query(q[ids],k=1,distance_upper_bound=8.,workers=2);d=np.minimum(dd,8).astype(np.float32);ds[ids]+=d;ds2[ids]+=d*d;dm[ids]=np.minimum(dm[ids],d);close1[ids]+=(d<=1);close2[ids]+=(d<=2)
        near=(d<=2)&(ii<len(t['q']));si=ids[near];ti=ii[near]
        if len(si):
            _,back=src['tree'].query(t['q'][ti],k=1,workers=2);cycle[si]+=(np.linalg.norm(src['q'][back]-q[si],axis=1)<=1.)
            good=src['normal_valid'][si]&t['normal_valid'][ti];si=si[good];ti=ti[good]
            if len(si):
                dot=np.clip((src['normal'][si]*t['normal'][ti]).sum(1),-1,1);nc[si]+=1;na[si]+=(dot+1)*.5;plane[si]+=np.minimum(np.abs(((q[si]-t['q'][ti])*t['normal'][ti]).sum(1)),2)/2
    mean=v1.divide(ds,comp);std=np.sqrt(np.maximum(v1.divide(ds2,comp)-mean*mean,0));mean=np.where(comp>0,mean,8)
    f=np.stack([valid/len(js),v1.divide(occ,valid),v1.divide(close1,comp),v1.divide(close2,comp),mean/8,dm/8,std/8,v1.divide(na,nc),v1.divide(nc,comp),v1.divide(plane,nc),v1.divide(cycle,comp),v1.divide(ray,comp)])
    REQ(np.isfinite(f).all() and f.min()>=-1e-6 and f.max()<=1.00001,'Bad cross feature range');REQ(np.all(close1<=close2) and np.all(close2<=comp) and np.all(comp<=valid),'Pair count invariant')
    return np.clip(f,0,1),dict(points=n,valid_pairs=int(valid.sum()),occluded_pairs=int(occ.sum()),comparable_pairs=int(comp.sum()),near1_pairs=int(close1.sum()),near2_pairs=int(close2.sum()),normal_pairs=int(nc.sum()),cycle_pairs=int(cycle.sum()),ray_pairs=int(ray.sum()))

def aggregate(targets,maps,cams,fovs,scale,js,interrupt=lambda:None):
    raw=np.zeros(N,np.float32);s=np.zeros((len(CHANNELS),N),np.float32);reports=[]
    for i,src in enumerate(targets):
        interrupt()
        if (i+1)%10==0:print(f"[Orbit Refiner] V4 {i+1}/{len(targets)}",flush=True)
        f,r=comparisons(src,targets,maps,cams,fovs,scale,js[i]);ids=pg.linear(src['q']);n=np.bincount(ids,minlength=N);raw+=n>0
        for k in range(len(CHANNELS)):s[k]+=pg.bmean(ids,f[k],n)
        reports.append(dict(view=i,neighbors=js[i],**r))
    x=np.stack([v1.divide(t,raw) for t in s]);x[4:6,raw==0]=1
    REQ(np.isfinite(x).all() and x.min()>=-1e-6 and x.max()<=1.00001,'Bad volume range');REQ(np.all(x[2]<=x[3]+1e-6) and np.all(x[5]<=x[4]+1e-6),'Volume invariants')
    return np.clip(x,0,1).reshape(len(CHANNELS),64,64,64).astype(np.float16),reports

class CrossCG(pg.PointCG):
    def __init__(self):
        super().__init__();stem=self.stem;self.stem=nn.Conv3d(56+len(CHANNELS),r1.WIDTHS[0],3,padding=1)
        with torch.no_grad():self.stem.weight.zero_();self.stem.weight[:,:56].copy_(stem.weight);self.stem.bias.copy_(stem.bias)
    def forward(self,x,proj,glob):
        REQ(tuple(x.shape[1:])==(56+len(CHANNELS),64,64,64),'Invalid V4 input')
        REQ(tuple(proj.shape)==(len(x),4096,1024) and tuple(glob.shape)==(len(x),5,1024),'Invalid conditioning')
        h=self.stem(x);s=[]
        for i,b in enumerate(self.enc):
            if i==2:
                c=old.projection_grid(self.proj_reduce(proj));z=self.global_reduce(self.global_norm(glob).flatten(1))[:,:,None,None,None].expand(-1,-1,16,16,16);h=h+self.fuse(torch.cat((c,z),dim=1)).to(h.dtype)
            h=b(h);s.append(h)
            if i<len(self.down):h=self.down[i](h)
        for i in reversed(range(len(self.up))):h=self.dec[i](torch.cat((self.up[i](torch.nn.functional.interpolate(h,scale_factor=2,mode='nearest')),s[i]),1))
        return self.head(h)
