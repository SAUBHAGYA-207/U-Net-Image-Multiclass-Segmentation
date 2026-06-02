import torch
import torch.nn as nn
from .convblock import ConvBlock
class Decoder(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.transconv=nn.ConvTranspose2d(in_channels=in_channels,out_channels=out_channels,kernel_size=2,stride=2)
        self.convblock=ConvBlock(in_channels=2*out_channels,out_channels=out_channels)
    def forward(self,x,skip_features):
        upsample=self.transconv(x)
        conc=torch.cat([upsample,skip_features],dim=1)
        final=self.convblock(conc)
        return final