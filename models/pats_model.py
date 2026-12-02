from math import log
from .unet_parts import *
#from unet_model import UNet
#import dice_score import dice_coeff
#from medpy import metric
import torchvision
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split
import os
import numpy as np
import random
import time
from PIL import Image
import argparse
import os.path as osp

from functools import partial

from timm.models.layers import DropPath, trunc_normal_

def normalize_img(img):
    if torch.max(img) > 1 or torch.min(img) < 0:
        # img: b x c x h x w
        b, c, h, w = img.shape
        temp_img = img.view(b, c, h*w)
        im_max = torch.max(temp_img, dim=2)[0].view(b, c, 1)
        im_min = torch.min(temp_img, dim=2)[0].view(b, c, 1)

        temp_img = (temp_img - im_min) / (im_max - im_min + 1e-7)
        
        img = temp_img.view(b, c, h, w)
    
    return img

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# In[19]:
class FuseModule(nn.Module):
    def __init__(self,in_channel):
        super().__init__()
        self.fuse_module = nn.Conv2d(in_channel,in_channel,1)

    def forward(self,c,t):
        _,cc,hc,wc = c.shape
        color_token,tokens = t[:,0][:,None,:],t[:,1:]
        b,l,tc = tokens.shape
        if l == 16*16:
            ht,wt = 16,16
            t_fold = tokens.permute(0,2,1).contiguous().view(b,tc,16,16)
        if l == 14*14:
            ht,wt = 14,14
            t_fold = tokens.permute(0,2,1).contiguous().view(b,tc,14,14)
        t_fold_up = F.interpolate(t_fold,size=(hc,wc),mode='bilinear')
        concat = torch.cat([t_fold_up,c],dim=1)
        fuse = self.fuse_module(concat)
        tf,cf = fuse[:,:tc,:,:],fuse[:,tc:,:,:]
        t_fold_down = F.interpolate(t_fold_up,size=(ht,wt),mode='bilinear')
        t_fold = t_fold + t_fold_down
        t_out = t_fold.view(b,tc,-1).permute(0,2,1).contiguous()
        t_out = torch.cat([color_token,t_out],dim=1)
        c_out = c + cf
        return c_out,t_out



class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, img_size,bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        factor = 2 if bilinear else 1
        self.bilinear = bilinear
        if img_size==224:
            self.pool = nn.AdaptiveAvgPool2d((14,14))
        if img_size == 256:
            self.pool = nn.AdaptiveAvgPool2d((16,16))
        self.tuner_conv = nn.Conv2d(3,16,3,2)
        self.tuner_linear = nn.Linear(16,1)
        self.Btrans_in = nn.Conv2d(64,384,1)
        self.b = nn.Linear(384,n_channels)


        ####
        self.Btrans_1 = Block(dim=384,num_heads=6)
        self.Btrans_2 = Block(dim=384,num_heads=6)
        self.Btrans_3 = Block(dim=384,num_heads=6)
        self.Btrans_4 = Block(dim=384,num_heads=6)
        self.Btrans_5 = Block(dim=384,num_heads=6)
            
        self.Bf1 = FuseModule(128+384)
        self.Bf2 = FuseModule(256+384)
        self.Bf3 = FuseModule(512+384)
        self.Bf4 = FuseModule(512+384)

        self.color_token = nn.Parameter(torch.zeros(1,1,384))
        self.downsample = nn.MaxPool2d(2)
#### for t(x)######
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64,3,3,1,1)
#### for t(x)######

#### for B(x)######
        self.Binc = DoubleConv(n_channels, 64)
        self.Bdown1 = Down(64, 128)
        self.Bdown2 = Down(128, 256)
        self.Bdown3 = Down(256, 512)
        
        self.Bdown4 = Down(512, 1024 // factor)
        self.Bup1 = Up(1024, 512 // factor, bilinear)
        self.Bup2 = Up(512, 256 // factor, bilinear)
        self.Bup3 = Up(256, 128 // factor, bilinear)
        self.Bup4 = Up(128, 64, bilinear)
        self.Boutc = nn.Conv2d(64,3,3,1,1)
#### for B(x)######

        self.trans_norm = nn.LayerNorm(384)
        self.sigmoid = nn.Sigmoid()
    
    

    def forward(self, x):

        I = x
        weight = self.tuner_conv(x)
        weight = weight.mean(dim=(-1,-2))
        weight = self.tuner_linear(weight)
        weight = self.sigmoid(weight)
        r_channel,gb_channel = x[:,0,:,:].unsqueeze(1),x[:,1:,:,:]
        weight = weight.view(weight.shape[0],1,1,1).expand_as(r_channel)
        r_channel = weight * r_channel
        x_tune = torch.cat([r_channel,gb_channel],dim=1)

        ### dirct component branch
        x1 = self.inc(x_tune)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        D_logits = self.outc(x)
        D_logits = 1+(D_logits-D_logits.min()) # 1-inf


#### Backscatter branch ####
        x1 = self.Binc(x_tune)
        x_p = self.pool(x1)
        tokens = self.Btrans_in(x_p).flatten(-2).permute(0,2,1).contiguous()
        b,l,c = tokens.shape
        color_tokens = self.color_token.expand(b,-1,-1)
        tokens = torch.cat([color_tokens,tokens],dim=1)
        tokens = self.Btrans_1(tokens)

        x2 = self.Bdown1(x1)
        tokens = self.Btrans_2(tokens)
        x2,tokens = self.Bf1(x2,tokens)

        x3 = self.Bdown2(x2)
        tokens = self.Btrans_3(tokens)
        x3,tokens = self.Bf2(x3,tokens)

        x4 = self.Bdown3(x3)
        tokens = self.Btrans_4(tokens)
        x4,tokens = self.Bf3(x4,tokens)

        x5 = self.Bdown4(x4)
        tokens = self.Btrans_5(tokens)
        x5,tokens = self.Bf4(x5,tokens)

        x = self.Bup1(x5, x4)
        x = self.Bup2(x, x3)
        x = self.Bup3(x, x2)
        x = self.Bup4(x, x1)
        Blogits = self.Boutc(x)
        Blogits = self.sigmoid(Blogits)

        tokens = self.trans_norm(tokens)
        #tokens = tokens.mean(1)
        b = self.b(tokens[:,0])
        b = self.sigmoid(b)
        batch,c = b.shape
        # b,3
        ambient = b.view(batch,c,1,1).expand_as(I)

        B_map = (1-Blogits)*ambient
        
#### For J(x) ####
        predict = (I-B_map)*D_logits
        predict = normalize_img(predict)
        
        return predict,D_logits,Blogits,B_map,ambient

