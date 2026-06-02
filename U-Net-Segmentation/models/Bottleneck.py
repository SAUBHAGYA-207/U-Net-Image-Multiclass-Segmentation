import torch
import torch.nn as nn
from .convblock import ConvBlock
class Bottleneck(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.conv1=ConvBlock(in_channels=in_channels,out_channels=out_channels)
    def forward(self,x):
        x=self.conv1(x)
        return x
    
