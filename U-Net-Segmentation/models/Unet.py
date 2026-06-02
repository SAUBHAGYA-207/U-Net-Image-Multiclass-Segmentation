import torch
import torch.nn as nn
from .convblock import ConvBlock
from .encoder import EncoderBlock
from .Bottleneck import Bottleneck
from .decoder import Decoder

class U_net(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.encoder1=EncoderBlock(in_channels,64)
        self.encoder2=EncoderBlock(64,128)
        self.encoder3=EncoderBlock(128,256)
        self.bottleneck=Bottleneck(256,512)
        self.decoder1=Decoder(512,256)
        self.decoder2=Decoder(256,128)
        self.decoder3=Decoder(128,64)
        self.conv=nn.Conv2d(in_channels=64,out_channels=out_channels,kernel_size=1)
    def forward(self,x):
        #print("Input:",x.shape)
        skip1,pooled1=self.encoder1(x)
        #print("Skip-1:",skip1.shape)
        #print("Pooled-1:",pooled1.shape)
        skip2,pooled2=self.encoder2(pooled1)
        #print("Skip-2:",skip2.shape)
        #print("Pooled-2:",pooled2.shape)
        skip3,pooled3=self.encoder3(pooled2)
        #print("Skip-3:",skip3.shape)
        #print("Pooled-3:",pooled3.shape)
        bottle=self.bottleneck(pooled3)
        #print("Bottleneck:",bottle.shape)
        decod1=self.decoder1(bottle,skip3)
        #print("decoder-1:",decod1.shape)
        decod2=self.decoder2(decod1,skip2)
        #print("decoder-2:",decod2.shape)
        decod3=self.decoder3(decod2,skip1)
        #print("decoder-3:",decod3.shape)
        conv=self.conv(decod3)
        #print("Output:",conv.shape)
        return conv
