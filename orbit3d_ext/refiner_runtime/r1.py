# Inference subset of orbit_ss64_refiner_r1_v3.py; selected definitions copied verbatim.
import torch
from torch import nn
import torch.nn.functional as F

WIDTHS=(24,48,96,128)

MGE_RECIPE={'format': 'orbit3d_mge64_v1', 'grid': 'native_xyz_64_cell_centers', 'channels': ['view_coverage', 'mask_support', 'mask_conflict', 'surface_support', 'free_space_support', 'occlusion_fraction', 'depth_validity', 'surface_distance'], 'band_voxels': 1.5, 'distance_clip_voxels': 8.0, 'gauge': 'pixal_radial_quantile_01_99', 'alpha': 'clay_png_alpha_lanczos512_nearest_native', 'surface_support': 'fraction of usable depth views within band', 'mask_support': 'fraction of projected views alpha>0.9', 'mask_conflict': 'fraction of projected views alpha<0.1', 'surface_distance': 'min absolute residual clipped to 8 voxels / 8; 1 if no usable view', 'depth_validity': 'fraction of projected views with usable foreground depth'}

def require(x,msg):
    if not x: raise ValueError(msg)

class Res(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.c1=nn.Conv3d(a,b,3,padding=1);self.n1=nn.GroupNorm(8,b);self.c2=nn.Conv3d(b,b,3,padding=1);self.n2=nn.GroupNorm(8,b);self.skip=nn.Identity() if a==b else nn.Conv3d(a,b,1)
    def forward(self,x):return F.silu(self.n2(self.c2(F.silu(self.n1(self.c1(x)))))+self.skip(x))

class UNet(nn.Module):
    def __init__(self,channels=1,widths=WIDTHS):
        super().__init__();w=widths;self.stem=nn.Conv3d(channels,w[0],3,padding=1);self.enc=nn.ModuleList([Res(k,k) for k in w]);self.down=nn.ModuleList([nn.Conv3d(a,b,2,stride=2) for a,b in zip(w,w[1:])]);self.up=nn.ModuleList([nn.Conv3d(b,a,3,padding=1) for a,b in zip(w,w[1:])]);self.dec=nn.ModuleList([Res(2*a,a) for a in w[:-1]]);self.head=nn.Conv3d(w[0],2,1);nn.init.zeros_(self.head.weight);nn.init.constant_(self.head.bias,-2.)
    def forward(self,x):
        h=self.stem(x);s=[]
        for i,b in enumerate(self.enc):
            h=b(h);s.append(h)
            if i<len(self.down):h=self.down[i](h)
        for i in reversed(range(len(self.up))):h=self.dec[i](torch.cat((self.up[i](F.interpolate(h,scale_factor=2,mode='nearest')),s[i]),1))
        return self.head(h)
