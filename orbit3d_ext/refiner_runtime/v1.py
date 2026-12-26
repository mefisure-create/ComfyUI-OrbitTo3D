# Inference subset of orbit_ss64_mge64_v1.py; selected definitions copied verbatim.
import numpy as np
import math
from PIL import Image
from safetensors.torch import load_file

CHANNELS=['view_coverage','mask_support','mask_conflict','surface_support','free_space_support','occlusion_fraction','depth_validity','surface_distance']

R=64

def req(ok,msg):
    if not ok: raise ValueError(msg)

def divide(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=np.float32),where=b>0)

def points_grid(scale):
    # Physical native occupancy cell centers, NOT the feature projection endpoint lattice.
    q=(np.arange(R,dtype=np.float32)+.5)/R-.5
    i,j,k=np.meshgrid(q,q,q,indexing='ij')
    return np.stack((i,-k,j),-1).reshape(-1,3)/scale

def project(world,c,fov):
    w=np.linalg.inv(c).astype(np.float32);cam=world@w[:3,:3].T+w[:3,3];z=-cam[:,2]
    f=np.float32(256/np.tan(fov/2));den=z+1e-8
    x=f*cam[:,0]/den+256;y=-f*cam[:,1]/den+256
    valid=np.isfinite(x)&np.isfinite(y)&(x>=0)&(x<512)&(y>=0)&(y<512)&(z>0)
    return x,y,z,valid,float(-w[2,3])

def geom(g,a):
    # Load only one view. Torch reader supports original BF16 if present.
    d=load_file(str(g),device='cpu');req(all(k in d for k in ('points','depth','mask','intrinsics')),'missing MoGe fields')
    p=d['points'].float().numpy();mask=d['mask'].numpy();K=d['intrinsics'].float().numpy();depth=d['depth'].float().numpy()
    req(p.ndim==4 and p.shape[0]==1 and p.shape[-1]==3,'points must be [1,H,W,3]')
    p=p[0];H,W=p.shape[:2];req(mask.shape==(1,H,W) and depth.shape==(1,H,W) and K.shape==(1,3,3),'MoGe tensor shape mismatch');mask=mask[0].astype(bool);K=K[0];depth=depth[0]
    with Image.open(a) as im:
        req(im.mode=='RGBA' and im.size==(W,H),'clay PNG / MoGe alignment mismatch')
        alpha=np.asarray(im.resize((512,512),Image.Resampling.LANCZOS).getchannel('A'),dtype=np.float32)/255.
    # Match torch interpolate(mode=nearest) for foreground in SS SoftOcc.
    alpha=alpha[np.floor(np.arange(H)*512/H).astype(int)[:,None],np.floor(np.arange(W)*512/W).astype(int)[None,:]]
    valid=mask&np.isfinite(p).all(-1)&(p[...,2]>0)&(alpha>.5)
    req(np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0,'invalid intrinsics')
    z=p[...,2];dv=valid&np.isfinite(depth)&(depth>0)
    req(dv.sum()>64,'too few valid depth pixels')
    rel=np.abs(z[dv]-depth[dv])/np.maximum(z[dv],1e-8)
    req(np.quantile(rel,.99)<.01,'MoGe points.z and depth disagree')
    return z,alpha,valid,K,float(np.quantile(rel,.99))

def accumulate(world,c,fov,scale,z,alpha,valid,K,acc):
    H,W=z.shape;stride=max(1,max(H,W)//512);zv=z[::stride,::stride][valid[::stride,::stride]]
    req(len(zv)>=64,'too few foreground gauge samples')
    q01,q99=np.quantile(zv,[.01,.99]);x,y,cz,projected,target=project(world,c,fov)
    gauge=target/((q01+q99)*.5);req(np.isfinite(gauge) and gauge>0,'invalid radial gauge')
    # Same cond-resolution -> native pixel conversion and nearest rounding as SS SoftOcc.
    ix=np.rint((x+.5)*(W/512.)-.5).astype(np.int64).clip(0,W-1);iy=np.rint((y+.5)*(H/512.)-.5).astype(np.int64).clip(0,H-1)
    a=alpha[iy,ix];use=projected&valid[iy,ix];d=(cz-z[iy,ix]*gauge)*(R*scale)
    use &= np.isfinite(d)
    acc[0]+=projected;acc[1]+=projected&(a>.9);acc[2]+=projected&(a<.1)
    acc[3]+=use&(np.abs(d)<=1.5);acc[4]+=use&(d < -1.5);acc[5]+=use&(d>1.5);acc[6]+=use
    np.minimum(acc[7],np.where(use,np.abs(d),8.),out=acc[7])
    expected_fx=.5/math.tan(float(fov)/2)
    return {'valid_pixels':int(valid.sum()),'q01':float(q01),'q99':float(q99),'gauge':float(gauge),'camera_origin_z':target,'moge_fov_x_deg':math.degrees(2*math.atan(.5/float(K[0,0]))),'moge_fov_y_deg':math.degrees(2*math.atan(.5/float(K[1,1]))),'pixal_fov_deg':math.degrees(float(fov)),'K_normalized':K.tolist(),'fx_relative_difference':float(K[0,0]/expected_fx-1),'usable_voxels':int(use.sum())}

def features(acc,V):
    out=np.stack((acc[0]/V,divide(acc[1],acc[0]),divide(acc[2],acc[0]),divide(acc[3],acc[6]),divide(acc[4],acc[6]),divide(acc[5],acc[6]),divide(acc[6],acc[0]),acc[7]/8)).reshape(8,R,R,R)
    req(np.isfinite(out).all() and out.min()>=0 and out.max()<=1,'invalid evidence range')
    return out.astype(np.float16)
