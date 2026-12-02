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
import yaml
import os
from utils import AverageMeter,normalize_img,get_obj_from_string,log_config,UIE_train,UIE_val,get_file_lst
import importlib
from skimage.metrics import structural_similarity as compare_ssim
from tqdm import tqdm
import scipy.io as sio
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--cuda_id', type=int, default=0,help="id of cuda device,default:0")
parser.add_argument('--exp', type=str, default=0,help="path experiment config")
parser.add_argument('--debug', type=bool, default=False,help="debug or not")
parser.add_argument('--ckpt', type=str, default="best",help="what checkpoint to use, defaulte best loss")
parser.add_argument('--data', type=str, default="ts",help="which dataset to evaluate")
parser.add_argument('--wild', type=str, default="",help="path to wild dataset")
parser.add_argument('--resize', type=int, default=0,help="resize input images")

args = parser.parse_args()

with open(args.exp,'r') as f:
    config = yaml.load(f,Loader=yaml.FullLoader)


random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
torch.cuda.manual_seed(1234)
# In[3]:


device = torch.device(f'cuda:{args.cuda_id}')
config['model_name'] = config['model_file'].split('.')[1]
weight_decay = config['weight_decay']

if args.debug:
    
    log_path = f"./exp_results/{config['name']}_{config['model_name']}_epoch{config['num_epochs']}_log/"
    snapshot_path = log_path + 'weights/'# to save loss and dice score etc.

else:
    log_path = f"./exp_results/{config['name']}_{config['model_name']}_epoch{config['num_epochs']}_log/"
    snapshot_path = log_path + 'weights/'


if args.data == 'ts':
    val_vis = f"./{log_path}predict/Testvis_{args.ckpt}"
    
if args.data == 'u80':
    val_vis = f"./{log_path}predict/UIEBTestvis_{args.ckpt}"
if args.data == 's110':
    val_vis = f"./{log_path}predict/suimvis_{args.ckpt}"
if args.data == 'euvp':
    val_vis = f"./{log_path}predict/EUVPvis_{args.ckpt}"

if args.data == 'c60':
    val_vis = f"./{log_path}predict/C60vis_{args.ckpt}"    
if args.data == 'sqk':
    val_vis = f"./{log_path}predict/squidKatzaavis_{args.ckpt}"
if args.data == 'sqm':
    val_vis = f"./{log_path}predict/squidMichmoretvis_{args.ckpt}"
if args.data == 'sqn':
    val_vis = f"./{log_path}predict/squidNachsholimvis_{args.ckpt}"
if args.data == 'sqs':
    val_vis = f"./{log_path}predict/squidSatilvis_{args.ckpt}"
if len(args.wild) != 0:
    if len(args.wild.split('/')[-1]) != 0:
        wild_name = args.wild.split('/')[-1]
    else:
        wild_name = args.wild.split('/')[-2]        
    val_vis = f"./{log_path}predict_withBD/{wild_name}vis_{args.ckpt}"

val_vis_imgs = f'{val_vis}/imgs'        
val_vis_eval = f'{val_vis}/BD_eval'    
   
    
if not osp.exists(val_vis_imgs):
    os.makedirs(val_vis_imgs)
    
if not osp.exists(val_vis_eval):
    os.makedirs(val_vis_eval) 




def data_aug(image,label,re_size=None):
    if re_size:
        image = TF.resize(image,(re_size,re_size))
        label = TF.resize(label,(re_size,re_size))
    return image,label



def val_data_aug(image,label,re_size=None):
    if re_size:
        image = TF.resize(image,(re_size,re_size))
        label = TF.resize(label,(re_size,re_size))
    return image,label


def get_file_lst(file_path,gt_path):
    # file path contains img
    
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


class UIE_c60(Dataset):
    def __init__(self,train_lst,image_size):
        self.path_lst =train_lst
        self.image_size = image_size
        print(f"got {len(self.path_lst)} images,{len(self.path_lst)} references")
    def __getitem__(self,index):
        name = self.path_lst[index][0].split('/')[-1]
        img = Image.open(self.path_lst[index][0]).convert('RGB')        
        image = TF.to_tensor(img) #.float().contiguous()
        
        image,ref = val_data_aug(image,image,self.image_size)
        
        return {
            'image': image, #unsqueeze add channel dim
            'name':name
        }
    def __len__(self):
        return len(self.path_lst)

class UIE_squid(Dataset):
    def __init__(self,train_lst):
        self.path_lst =train_lst
        print(f"got {len(self.path_lst)} images,{len(self.path_lst)} references")
    def __getitem__(self,index):
        name = self.path_lst[index][0].split('/')[-1]
        img = Image.open(self.path_lst[index][0]).convert('RGB')
        
        image = TF.to_tensor(img) #.float().contiguous()
        c,h,w = image.shape
        image = TF.resize(image,(h//2,w//2))
        
        return {
            'image': image, #unsqueeze add channel dim
            'name':name
        }
    def __len__(self):
        return len(self.path_lst)


if args.data == 'ts':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_c60(val_lst,image_size=None)
if args.data == 'u80':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_c60(val_lst,image_size=None)
if args.data == 's110':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_c60(val_lst,image_size=None)
if args.data == 'euvp':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_c60(val_lst,image_size=None)

if args.data == 'c60':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_c60(val_lst,image_size=None)
if args.data == 'sqk':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_squid(val_lst)
if args.data == 'sqm':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_squid(val_lst)
if args.data == 'sqn':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_squid(val_lst)
if args.data == 'sqs':
    val_lst = get_file_lst_c60(" ")
    val_set = UIE_squid(val_lst)


if len(args.wild) != 0:
    val_lst = get_file_lst_c60(args.wild)
    val_set = UIE_c60(val_lst,image_size=None)

val_loader = DataLoader(val_set,batch_size = 1,shuffle=False,num_workers=8,pin_memory=False)

in_channels = 3
num_class = 3

net = get_obj_from_string(config['model_file'])(in_channels,num_class,img_size=config['img_size']).to(device)


mse_loss_lst = []
val_mse_loss_lst = []


def predict(net,args):
    if args.ckpt == 'best':
        ckpt = torch.load(f'{snapshot_path}best_val.pth',map_location=device)
        print(f'load bset val loss checkpoint...')
    if args.ckpt == 'best2':
        ckpt = torch.load(f'{snapshot_path}best_val2.pth',map_location=device)
        print(f'load bset val loss checkpoint...')
    if args.ckpt == 'last':
        ckpt = torch.load(f'{snapshot_path}latest.pth',map_location=device)
        print(f'load latest checkpoint...')
    net.load_state_dict(ckpt['net'])
    print(f'Loading Done!')  
    
    net.eval()
    print(f'start inference...')
    with torch.no_grad():
        for data in tqdm(val_loader):
            name = data['name']
            if args.resize == 0:      
                image = data['image'].to(device)
            else:
                size = args.resize
                image = data['image']
                b, c, h, w = image.shape
                image = F.interpolate(image, size=(size, size), mode='bilinear').to(device)
    
            pred_ = net(image)
            if isinstance(pred_, tuple):
                pred, D_logits, Blogits, _, _ = pred_
            else:
                pred = pred_
                D_logits = None
                Blogits = None
    
            if args.resize != 0:
                pred = F.interpolate(pred, size=(h, w), mode='bilinear')
                if D_logits is not None:
                    D_logits = F.interpolate(D_logits, size=(h, w), mode='bilinear')
                if Blogits is not None:
                    Blogits = F.interpolate(Blogits, size=(h, w), mode='bilinear')
    

            # torchvision.utils.save_image(pred, f'{val_vis_B_eval}/{name[0][:-4]}.png')
            torchvision.utils.save_image(pred, f'{val_vis_imgs}/{name[0][:-4]}.png')
    
            if D_logits is not None:
                D_logits_np = D_logits.detach().cpu().numpy()
                D_min, D_max = D_logits_np.min(), D_logits_np.max()                
                # 3 channels transmission maps
                D_logits_img = D_logits_np[0]                
                D_logits_img_R = D_logits_np[0][0]
                sio.savemat(f'{val_vis_eval}/{name[0][:-4]}_D_R.mat', {'trans': D_logits_img_R})                
                plt.close()
    
            if Blogits is not None:
                Blogits_np = Blogits.detach().cpu().numpy()
                B_min, B_max = Blogits_np.min(), Blogits_np.max()                
                # 3 channels transmission maps
                Blogits_img = Blogits_np[0]
                Blogits_img_R = Blogits_np[0][0]
                sio.savemat(f'{val_vis_eval}/{name[0][:-4]}_B_R.mat', {'trans': Blogits_img_R})                                   
                plt.close()
    
    print("Inference completed and images have been saved.")

predict(net,args)