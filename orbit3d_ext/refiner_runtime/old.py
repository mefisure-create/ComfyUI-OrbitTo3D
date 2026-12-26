# Inference subset of orbit_ss64_refiner_r3_compare.py; selected definitions copied verbatim.
import torch
from torch import nn
import torch.nn.functional as F
from . import r1,r3

require=r1.require

def projection_grid(tokens):
    # ProjGrid meshgrid(indexing='ij'), then world rotation, flatten(-1,3).
    # Native index (i*16+j)*16+k; no extra world-axis rotation.
    # Same-index latent-grid fusion, NOT physical resampling to cell centers.
    require(tokens.ndim==3 and tokens.shape[1]==4096,'invalid projection layout')
    return tokens.transpose(1,2).reshape(tokens.shape[0],tokens.shape[2],16,16,16)

class ConditionedUNet(r1.UNet):
    def __init__(self):
        super().__init__(len(r3.CHANNELS))
        self.proj_reduce=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,32),nn.SiLU())
        self.global_norm=nn.LayerNorm(1024)
        self.global_reduce=nn.Sequential(nn.Linear(5*1024,32),nn.SiLU())
        self.fuse=nn.Conv3d(64,r1.WIDTHS[2],1)
        nn.init.zeros_(self.fuse.weight);nn.init.zeros_(self.fuse.bias)
    def forward(self,x,proj,glob):
        require(tuple(x.shape[1:])==(11,64,64,64),'invalid R3-C voxel input')
        require(tuple(proj.shape)==(len(x),4096,1024) and tuple(glob.shape)==(len(x),5,1024),'invalid SS conditioning shape')
        h=self.stem(x);s=[]
        for i,b in enumerate(self.enc):
            if i==2:
                c=projection_grid(self.proj_reduce(proj))
                z=self.global_reduce(self.global_norm(glob).flatten(1))[:,:,None,None,None].expand(-1,-1,16,16,16)
                h=h+self.fuse(torch.cat((c,z),dim=1)).to(h.dtype)
            h=b(h);s.append(h)
            if i<len(self.down):h=self.down[i](h)
        for i in reversed(range(len(self.up))):h=self.dec[i](torch.cat((self.up[i](F.interpolate(h,scale_factor=2,mode='nearest')),s[i]),1))
        return self.head(h)
