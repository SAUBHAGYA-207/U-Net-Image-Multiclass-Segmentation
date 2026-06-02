import torch
import torch.nn as nn
from .convblock import ConvBlock
class EncoderBlock(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.conv=ConvBlock(in_channels,out_channels)
        self.maxpool=nn.MaxPool2d(kernel_size=2,stride=2)
    def forward(self,x):
        skip=self.conv(x)
        pooled=self.maxpool(skip)
        return skip,pooled
