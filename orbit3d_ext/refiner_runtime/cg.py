# Inference subset of orbit_ss64_refiner_r3cg_compare.py; selected definitions copied verbatim.
import torch
from torch import nn
from . import old,r1

REQ=r1.require

class CG(old.ConditionedUNet):
    def __init__(self):
        super().__init__()
        original=self.stem
        self.stem=nn.Conv3d(44,r1.WIDTHS[0],3,padding=1)
        with torch.no_grad():
            self.stem.weight.zero_();self.stem.weight[:,:11].copy_(original.weight);self.stem.bias.copy_(original.bias)
    def forward(self,x,proj,glob):
        # Original forward has a hardcoded 11-channel input assertion. Use its exact
        # operations with the expanded stem, without changing the backbone/fusion.
        REQ(tuple(x.shape[1:])==(44,64,64,64),'invalid R3-CG input')
        REQ(tuple(proj.shape)==(len(x),4096,1024) and tuple(glob.shape)==(len(x),5,1024),'invalid conditioning')
        h=self.stem(x);s=[]
        for i,b in enumerate(self.enc):
            if i==2:
                c=old.projection_grid(self.proj_reduce(proj))
                z=self.global_reduce(self.global_norm(glob).flatten(1))[:,:,None,None,None].expand(-1,-1,16,16,16)
                h=h+self.fuse(torch.cat((c,z),dim=1)).to(h.dtype)
            h=b(h);s.append(h)
            if i<len(self.down):h=self.down[i](h)
        for i in reversed(range(len(self.up))):h=self.dec[i](torch.cat((self.up[i](torch.nn.functional.interpolate(h,scale_factor=2,mode='nearest')),s[i]),1))
        return self.head(h)
