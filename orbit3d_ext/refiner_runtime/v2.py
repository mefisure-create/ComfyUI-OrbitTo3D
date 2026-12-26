# Inference subset of orbit_ss64_mge64_v2.py; selected definitions copied verbatim.
import numpy as np
import math
from . import v1

EXTRA=['signed_distance_mean','signed_distance_std','signed_distance_min','signed_distance_max','normal_mean_x','normal_mean_y','normal_mean_z','normal_coherence','normal_validity']

SECTOR=['view_coverage','mask_support','mask_conflict','depth_validity','surface_support','free_space_support']

CHANNELS=v1.CHANNELS+EXTRA+[f's{s}_{k}' for s in range(4) for k in SECTOR]

N=64**3

REQ=v1.req

def matrix(axes):
    fields=axes.split(','); REQ(len(fields)==3,'axes must specify three comma-separated signed source axes')
    A=np.zeros((3,3),np.float32)
    for i,f in enumerate(fields):
        f=f.strip(); k=f.lstrip('+-'); REQ(k in ('x','y','z'),'Invalid axis '+f)
        A[i,'xyz'.index(k)]=-1 if f.startswith('-') else 1
    REQ(np.array_equal(A@A.T,np.eye(3)),'Axes must be a signed permutation')
    return A

def decoded(n,encoding):
    return n if encoding=='signed' else n*2-1

def unit(n):
    norm=np.linalg.norm(n,axis=-1,keepdims=True)
    return np.divide(n,norm,out=np.zeros_like(n),where=np.isfinite(norm)&(norm>1e-6)),norm[...,0]

def sector(c):
    # Native x=world x, native z=-world y; first camera is +native z.
    x,y,z=c[:3,3]; REQ(np.hypot(x,y)>1e-6,'Undefined camera yaw')
    yaw=math.degrees(math.atan2(float(x),float(-y)))%360
    return int(math.floor((yaw+45.0001)/90))%4,yaw

def accumulate_extra(world,c,fov,scale,z,alpha,valid,K,normal,encoding,A,acc,sa,dist,norm):
    dmeta=v1.accumulate(world,c,fov,scale,z,alpha,valid,K,acc)
    H,W=z.shape;x,y,cz,projected,_=v1.project(world,c,fov)
    ix=np.rint((x+.5)*(W/512.)-.5).astype(np.int64).clip(0,W-1);iy=np.rint((y+.5)*(H/512.)-.5).astype(np.int64).clip(0,H-1)
    a=alpha[iy,ix];use=projected&valid[iy,ix];d=(cz-z[iy,ix]*dmeta['gauge'])*(64*scale);use &= np.isfinite(d)
    near=use&(np.abs(d)<=1.5);free=use&(d< -1.5)
    sa[0]+=projected;sa[1]+=projected&(a>.9);sa[2]+=projected&(a<.1);sa[3]+=use;sa[4]+=near;sa[5]+=free
    t=np.where(use,np.clip(d,-8,8)/8,0).astype(np.float32)
    dist[0]+=t;dist[1]+=t*t;np.minimum(dist[2],np.where(use,t,1),out=dist[2]);np.maximum(dist[3],np.where(use,t,-1),out=dist[3])
    raw=normal[iy,ix];q=decoded(raw,encoding);u,l=unit(q); nv=near&np.isfinite(raw).all(-1)&np.isfinite(l)&(l>1e-6)
    nv &= ((raw>=(-1.01 if encoding=='signed' else -.01)) & (raw<=1.01)).all(-1)
    # MoGe point-map XYZ -> OpenGL camera -> V1 projection frame -> native XYZ.
    R=np.array([[1,0,0],[0,0,1],[0,-1,0]],np.float32)@c[:3,:3]@np.diag(np.array([1,-1,-1],np.float32))@A
    u=u@R.T;norm[:3]+=np.where(nv[:,None],u,0).T;norm[3]+=nv
    return dmeta
