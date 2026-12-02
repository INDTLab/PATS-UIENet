import torch
import os
import numpy as np 
from PIL import Image
from scipy.stats import pearsonr
import importlib
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import torch.nn as nn
import torchvision.models as models
import skimage

def lab_to_rgb(lab):
    lab_pixels = lab.permute(0, 2, 3, 1).reshape(-1, 3) # reshape
    lab_to_fxfyfz = torch.tensor([
        [1/116.0, 1/116.0,  1/116.0], # l
        [1/500.0,     0.0,      0.0], # a
        [    0.0,     0.0, -1/200.0], # b
    ], dtype=lab.dtype, device=lab.device)
    fxfyfz_pixels = torch.matmul(lab_pixels + torch.tensor([16.0, 0.0, 0.0], device=lab.device), lab_to_fxfyfz)
    epsilon = 6/29
    linear_mask = (fxfyfz_pixels <= epsilon).to(lab.dtype)
    exponential_mask = (fxfyfz_pixels > epsilon).to(lab.dtype)
    xyz_pixels = (3 * epsilon**2 * (fxfyfz_pixels - 4/29)) * linear_mask + (fxfyfz_pixels ** 3) * exponential_mask
    xyz_pixels = xyz_pixels * torch.tensor([0.950456, 1.0, 1.088754], dtype=lab.dtype, device=lab.device)

    xyz_to_rgb = torch.tensor([
        [ 3.2404542, -0.9692660,  0.0556434], # x
        [-1.5371385,  1.8760108, -0.2040259], # y
        [-0.4985314,  0.0415560,  1.0572252], # z
    ], dtype=lab.dtype, device=lab.device)
    rgb_pixels = torch.matmul(xyz_pixels, xyz_to_rgb)
    rgb_pixels = torch.clamp(rgb_pixels, 0.0, 1.0)
    linear_mask = (rgb_pixels <= 0.0031308).to(lab.dtype)
    exponential_mask = (rgb_pixels > 0.0031308).to(lab.dtype)
    srgb_pixels = (rgb_pixels * 12.92 * linear_mask) + ((rgb_pixels ** (1/2.4) * 1.055) - 0.055) * exponential_mask

    return srgb_pixels.view_as(lab.permute(0, 2, 3, 1)).permute(0, 2, 3, 1)
    
def rgb_to_lab(srgb):      
    srgb_pixels = srgb.view(-1, 3)
    linear_mask = srgb_pixels <= 0.04045
    exponential_mask = srgb_pixels > 0.04045
    rgb_pixels = (srgb_pixels / 12.92 * linear_mask.float()) + (((srgb_pixels + 0.055) / 1.055) ** 2.4) * exponential_mask.float()
    rgb_to_xyz = torch.tensor([
        #    X        Y          Z
        [0.412453, 0.212671, 0.019334], # R
        [0.357580, 0.715160, 0.119193], # G
        [0.180423, 0.072169, 0.950227], # B
    ])
    xyz_pixels = torch.matmul(rgb_pixels, rgb_to_xyz)
    xyz_normalized_pixels = xyz_pixels / torch.tensor([0.950456, 1.0, 1.088754])

    epsilon = 6/29
    linear_mask = xyz_normalized_pixels <= (epsilon**3)
    exponential_mask = xyz_normalized_pixels > (epsilon**3)
    fxfyfz_pixels = (xyz_normalized_pixels / (3 * epsilon**2) + 4/29) * linear_mask.float() + (xyz_normalized_pixels ** (1/3)) * exponential_mask.float()
    fxfyfz_to_lab = torch.tensor([
        #  l       a       b
        [  0.0,  500.0,    0.0], # fx
        [116.0, -500.0,  200.0], # fy
        [  0.0,    0.0, -200.0], # fz
    ])
    lab_pixels = torch.matmul(fxfyfz_pixels, fxfyfz_to_lab) + torch.tensor([-16.0, 0.0, 0.0])
      
    return lab_pixels.view(srgb.size())
    


def data_aug_funiegan(image,re_size=None):
    if re_size:
        image = TF.resize(image,(re_size,re_size))
    image = TF.normalize(image,[0.5,0.5,0.5],[0.5,0.5,0.5])
    return image




def data_aug(image,re_size=None):
    if re_size:
        image = TF.resize(image,(re_size,re_size))
    return image



def val_data_aug(image,re_size=None):
    if re_size:
        image = TF.resize(image,(re_size,re_size))
        # label = TF.resize(label,(re_size,re_size))
    return image

class Wild_train(Dataset):
    def __init__(self,train_lst,image_size):
        self.path_lst =train_lst
        self.image_size = image_size
        print(f"got {len(self.path_lst)} wild images")
    def __getitem__(self,index):
        name = self.path_lst[index][0].split('/')[-1]
        img = Image.open(self.path_lst[index][0]).convert('RGB')
        image = TF.to_tensor(img) #.float().contiguous()
        
        image = data_aug(image,self.image_size)
    
        return {
            'image': image, #unsqueeze add channel dim
            'name':name
        }
    def __len__(self):
        return len(self.path_lst)


class UIE_train(Dataset):
    def __init__(self,train_lst,image_size):
        self.path_lst =train_lst
        self.image_size = image_size
        print(f"got {len(self.path_lst)} images,{len(self.path_lst)} references")
        
    def __getitem__(self,index):
        name = self.path_lst[index][0].split('/')[-1]
        img = Image.open(self.path_lst[index][0])
        ref = Image.open(self.path_lst[index][1])
        if len(self.path_lst[index]) == 2:
            tx = img
        else:
            tx = Image.open(self.path_lst[index][2])
        
        image = TF.to_tensor(img)
        ref = TF.to_tensor(ref)
        tx = TF.to_tensor(tx)
        
        image,ref = data_aug(image,self.image_size),data_aug(ref,self.image_size)
        tx = data_aug(tx,self.image_size)
        
        return {
            'image': image, #unsqueeze add channel dim
            'ref': ref,
            'tx' : tx,
            'name':name

        }
    def __len__(self):
        return len(self.path_lst)
        

class UIE_c60(Dataset):
    def __init__(self,train_lst,image_size):
        self.path_lst =train_lst
        self.image_size = image_size
        print(f"got {len(self.path_lst)} images,{len(self.path_lst)} references")
    def __getitem__(self,index):
        name = self.path_lst[index][0].split('/')[-1]
        img = Image.open(self.path_lst[index][0]).convert('RGB')        
        image = TF.to_tensor(img) #.float().contiguous()        
        image = val_data_aug(image,self.image_size)
        
        return {
            'image': image, #unsqueeze add channel dim
            'name':name
        }
    def __len__(self):
        return len(self.path_lst)


class UIE_val(Dataset):
    def __init__(self,train_lst,image_size):
        
        self.path_lst =train_lst
        self.image_size = image_size
        print(f"got {len(self.path_lst)} images,{len(self.path_lst)} references")
    def __getitem__(self,index):
        name = self.path_lst[index][0].split('/')[-1]
        img = Image.open(self.path_lst[index][0])
        ref = Image.open(self.path_lst[index][1])
        
        image = TF.to_tensor(img)
        ref = TF.to_tensor(ref)
        
        image,ref = data_aug(image,self.image_size),data_aug(ref,self.image_size)
        
        return {
            'image': image, #unsqueeze add channel dim
            'ref': ref,
            'name':name
        }
    def __len__(self):
        return len(self.path_lst)

def get_file_lst(file_path,gt_path):
    file_list = os.listdir(file_path)
    num_train = len(file_list)
    path_lst = []
    for f in file_list:
        f_path = os.path.join(file_path,f)
        gt_f_path = os.path.join(gt_path,f)
        path_lst.append((f_path,gt_f_path))
    train_lst = path_lst
    return train_lst


def get_file_lst_c60(file_path):
   
    file_list = os.listdir(file_path)
    num_train = len(file_list)
    path_lst = []
    for f in file_list:
        f_path = os.path.join(file_path,f)
        path_lst.append((f_path,))
    train_lst = path_lst
    return train_lst
    

def get_obj_from_string(string):
    module,clas = string.rsplit('.',1)
    return getattr(importlib.import_module(module,package=None),clas)


def log_config(f,config):
    for k,v in config.items():
        f.write(f'{k}: {v}\n')


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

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


class L_color(nn.Module):
	def __init__(self):
		super(L_color, self).__init__()

	def forward(self, x):
		mean_rgb = torch.mean(x,[2,3])
		mr,mg, mb = torch.chunk(mean_rgb,3, dim=1)
		Drg = torch.pow(mr-mg,2)
		Drb = torch.pow(mr-mb,2)
		Dgb = torch.pow(mb-mg,2)
		k = torch.pow(torch.pow(Drg,2) + torch.pow(Drb,2) + torch.pow(Dgb,2),0.5)
		return k.mean()

class I_TV(nn.Module):
	def __init__(self):
		super(I_TV,self).__init__()
		pass

	def forward(self,x):
		batch_size, h_x, w_x = x.size()[0], x.size()[2], x.size()[3]
		count_h, count_w = (h_x-1) * w_x, h_x * (w_x - 1)
		h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
		w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
		return (h_tv/count_h+w_tv/count_w)/batch_size

def getA(img):
    if len(img) != 1:
        _,c,h,w = img.shape
        kernel = (h+w)//2-1
        blur = TF.gaussian_blur(img,kernel_size=(kernel,kernel))
    else:
        # only one image
        _,c,h,w = img.shape
        kernel = (h+w)//2-1
        blur = TF.gaussian_blur(img,kernel_size=(kernel,kernel))
    return blur