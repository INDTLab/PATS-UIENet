from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
import torchvision
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import os
import numpy as np
import random
import time
from PIL import Image
import argparse
import os.path as osp
import yaml
import os.path as osp
from tqdm import tqdm
import os
from utils import AverageMeter,normalize_img,get_obj_from_string,log_config,UIE_train,UIE_val,get_file_lst,get_file_lst_c60,Wild_train,L_color,I_TV,UIE_c60,getA
import importlib
from tensorboardX import SummaryWriter
from torchvision.utils import make_grid



parser = argparse.ArgumentParser()
parser.add_argument('--cuda_id', type=int, default=0,help="id of cuda device,default:0")
parser.add_argument('--exp', type=str, default=0,help="path experiment config")
parser.add_argument('--debug', type=bool, default=False,help="debug or not")
parser.add_argument('--resize_val', type=bool, default=False,help="resize validation or not")
args = parser.parse_args()

with open(args.exp,'r') as f:
    config = yaml.load(f,Loader=yaml.FullLoader)


random.seed(423)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)



device = torch.device(f'cuda:{args.cuda_id}')
config['model_name'] = config['model_file'].split('.')[1]
weight_decay = config['weight_decay']

if args.debug:
    log_path = f"./debug/{config['name']}_{config['model_name']}_epoch{config['num_epochs']}_log/"
    snapshot_path = log_path + 'weights/'# to save loss and dice score etc.

else:
    log_path = f"./exp_results/{config['name']}_{config['model_name']}_epoch{config['num_epochs']}_log/"
    snapshot_path = log_path + 'weights/'
    
if not osp.exists(snapshot_path):
    os.makedirs(snapshot_path)
if not osp.exists(log_path):
    os.makedirs(log_path)


f = open(log_path+'save_log.txt','w')
f.write(f'experiment config file:{args.exp}\n')
for k in config.keys():
    f.write(f'{k}: {config[k]}\n')

# "../raw-890/raw-890","../reference-890"
if 'UIEB' in config['name'] :
    tr_input_path= ''
    tr_gt_path = ''
    val_input_path= ''
    val_gt_path = ''

    

squid_val_input = '/data2/shixuan/PATS-UIENet/dataset/SQUID/squid_val/'

squid_lst = get_file_lst_c60(squid_val_input)
squid_val_set = UIE_c60(squid_lst,image_size=256)
squid_val_loader = DataLoader(squid_val_set,batch_size=1,shuffle=False,num_workers=8,pin_memory=True)


print(f'input path:{tr_input_path} --- gt path:{tr_gt_path}')
train_lst = get_file_lst(tr_input_path,tr_gt_path)


train_set = UIE_train(train_lst,image_size=config['img_size'])

train_bs = config['batch_size']


wild_lst = get_file_lst_c60('/data2/shixuan/PATS-UIENet/dataset/degraded')

random.shuffle(wild_lst)
wild_lst_part = wild_lst#[:800]
wild_train_set = Wild_train(wild_lst_part,image_size=config['img_size'])


train_loader = DataLoader(train_set,batch_size = train_bs,shuffle=True,num_workers=16,pin_memory=True)
wild_train_loader = DataLoader(wild_train_set,batch_size = train_bs//2,shuffle=True,num_workers=16,pin_memory=True)



print(f'val input:{val_input_path}--- val gt:{val_gt_path}')
val_lst = get_file_lst(val_input_path,val_gt_path)
if args.resize_val:
    val_set = UIE_val(val_lst,image_size=config['img_size'])
else:
    val_set = UIE_val(val_lst,image_size=None)


val_loader = DataLoader(val_set,batch_size = 1,shuffle=True,num_workers=8,pin_memory=True)


in_channels = 3
num_class = 3
num_epochs = config['num_epochs']
lr = config['lr']


net = get_obj_from_string(config['model_file'])(in_channels,num_class,img_size=config['img_size']).to(device)


optimizer = torch.optim.AdamW(net.parameters(),lr = lr,weight_decay=weight_decay)

criterion = nn.MSELoss()


mse_loss_lst = []
rev_mse_loss_lst = []
val_mse_loss_lst = []
val_psnr_lst = []
val_ssim_lst = []
color_criterion = L_color()
tv_criterion = I_TV()


t_loss_lst = []
US_a_loss_lst = []
a_loss_lst = []
color_loss_lst = []
tv_loss_lst = []

max_iters_uieb = len(train_loader)
stage1 = num_epochs //3

writer = SummaryWriter(f'{log_path[:-1]}_tensorboard')


def train(net,num_epochs):
    
    
    num_iter = 0
    best_val_loss = 1000
    best_val_loss2 = 1000
    best_psnr = -100
    best_ssim = -100
    rev_weight = config['rev_weight']
    a_weight = config['a_weight']
    pred2_weight = config['pred2_weight']

    
    ### warm up network using 30 epochs with supervised data
    for epoch in range(50):
        warm_tr_mse = AverageMeter()
        net.train()
        for data in tqdm(train_loader):#the type of data is dict
            optimizer.zero_grad()
            image = data['image'].to(device)
            label = data['ref'].to(device)
            predict,D_logits,Blogits,B_map,ambient = net(image)

            Alabel = getA(image)
            loss_mse = criterion(predict,label)
            a_loss = criterion(B_map,Alabel)

            predict2 = predict - B_map
            pred2_loss = criterion(predict2,label)

            rev = label*(1/D_logits) + B_map
            loss_mse_rev = criterion(rev,image)
            Bmap_tv_loss = tv_criterion(B_map)

            t_map = (1/D_logits).detach()
            two_map_loss = criterion(B_map,t_map)

            loss = loss_mse + rev_weight*loss_mse_rev + a_weight*a_loss + Bmap_tv_loss + two_map_loss + pred2_weight*pred2_loss

            warm_tr_mse.update(loss_mse.item(),len(label))    

            loss.backward()
            optimizer.step()
        print(f'warm up [{epoch+1}]/50, tr mse:{warm_tr_mse.avg}')

        

    for epoch in range(num_epochs):
        net.train()
    
        D_loss_meter = AverageMeter()
        B_loss_meter = AverageMeter()
        color_loss_meter = AverageMeter()
        tv_loss_meter = AverageMeter()
        rec_loss_meter = AverageMeter()
        two_map_loss_meter = AverageMeter()
        Bmap_tv_loss_meter = AverageMeter()

        tr_loss_meter = AverageMeter()
        tr_aloss_meter = AverageMeter()
        tr_rev_loss_meter = AverageMeter()

        sup_mse_meter= AverageMeter()
        sup_Bmap_tv_loss_meter= AverageMeter()
        sup_rev_mse_meter= AverageMeter()
        sup_aloss_meter = AverageMeter()
        sup_pred2loss_meter = AverageMeter()
        if (epoch+1) == stage1:
            rev_weight = config['rev_weight']* 100

        tic = time.time()
        iters = 0


        for data in tqdm(wild_train_loader):#the type of data is dict
            if (iters+1)%(30) == 0:
                break
            else:          
                optimizer.zero_grad()
                image = data['image'].to(device)
                Alabel = getA(image)
                
                predict,D_logits,B_logits,B_map,ambient = net(image)
                color_loss = color_criterion(predict)
                Bmap_tv_loss = tv_criterion(B_map)
                a_loss = criterion(B_map,Alabel)

                

                D_logits_detach = D_logits.detach()
                B_map_detach = B_map.detach()
                
                K = (torch.rand(1)*0.1).view(1,1,1,1).to(device)
                imageX = K*image + (1-K)*B_map 
                
                predictX,D_logitsX,B_logitsX,B_mapX,ambientX = net(imageX)
                D_loss = criterion(1/D_logitsX,K/D_logits_detach)
                B_loss = criterion(B_mapX,B_map_detach)


                two_map_loss = criterion(B_logitsX,1/D_logits)
                D_loss_meter.update(D_loss.item(),len(image))
                B_loss_meter.update(B_loss.item(),len(image))
                color_loss_meter.update(color_loss.item(),len(image))
                two_map_loss_meter.update(two_map_loss.item(),len(image)) 
                Bmap_tv_loss_meter.update(Bmap_tv_loss.item(),len(image))
                loss_us = (color_loss  + D_loss + B_loss + two_map_loss + Bmap_tv_loss)*0.1 + a_weight*a_loss
                
                
                loss_us.backward()
                optimizer.step()
                iters += 1

                 
        toc = time.time()
        print(f"D loss{D_loss_meter.avg}, B loss{B_loss_meter.avg}, color loss{color_loss_meter.avg},"\
            f"tv loss{tv_loss_meter.avg}  two_map_loss{two_map_loss_meter.avg} Bmap_tv_loss{Bmap_tv_loss_meter.avg} time:{toc-tic}")
        
        if (epoch+1)%10 == 0:
    
            writer.add_image('input',make_grid(image))
            writer.add_image(f'pred_iter{iters}',make_grid(predict),iters)
            writer.add_image(f'B_map_iter{iters}',make_grid(B_map),iters)
            writer.add_image(f'inputX_iter{iters}',make_grid(imageX),iters)
            writer.add_image(f'predX_iter{iters}',make_grid(predictX),iters)            
            writer.add_scalar('Loss/two_map_loss',two_map_loss_meter.avg,iters)
            writer.add_scalar('Loss/D',D_loss_meter.avg,iters)
            writer.add_scalar('Loss/B',B_loss_meter.avg,iters)
            writer.add_scalar('Loss/Btv',Bmap_tv_loss_meter.avg,iters)
            writer.add_scalar('Loss/color',color_loss_meter.avg,iters)

        
        tic = time.time()
        for data in tqdm(train_loader):#the type of data is dict
            optimizer.zero_grad()
            image = data['image'].to(device)
            label = data['ref'].to(device)
            predict,D_logits,Blogits,B_map,ambient = net(image)

            Alabel = getA(image)
            loss_mse = criterion(predict,label)
            a_loss = criterion(B_map,Alabel)

            predict2 = predict - B_map
            pred2_loss = criterion(predict2,label)

            rev = label*(1/D_logits) + B_map
            loss_mse_rev = criterion(rev,image)
            Bmap_tv_loss = tv_criterion(B_map)

            t_map = (1/D_logits).detach()
            two_map_loss = criterion(B_map,t_map)

            loss = loss_mse + rev_weight*loss_mse_rev + a_weight*a_loss + Bmap_tv_loss + two_map_loss + pred2_weight*pred2_loss


            sup_mse_meter.update(loss_mse.item(),len(label))  
            sup_rev_mse_meter.update(loss_mse_rev.item(),len(label)) 
            sup_aloss_meter.update(a_loss.item(),len(label))
            sup_pred2loss_meter.update(pred2_loss.item(),len(label))

            loss.backward()
            optimizer.step()

            
        toc = time.time()
        print(f"epoch:{epoch+1}/{num_epochs} SV, mse loss{sup_mse_meter.avg:.5f},  rev mse loss{sup_rev_mse_meter.avg:.5f} time:{toc-tic}")
        writer.add_scalar('Loss/train',sup_mse_meter.avg,epoch)
        writer.add_scalar('Loss/train_rev',sup_rev_mse_meter.avg,epoch)
        writer.add_scalar('Loss/train_A',sup_aloss_meter.avg,epoch)
        writer.add_scalar('Loss/train_pred2',sup_pred2loss_meter.avg,epoch)

        if (epoch+1)%10 == 0:
            input_grid_image = make_grid(image)
            rev_grid_image = make_grid(rev)
            Alabel_image = make_grid(Alabel)
            Apred = make_grid(ambient)
            pred2_image = make_grid(predict2)
            writer.add_image('A_label', Alabel_image,global_step=epoch)
            writer.add_image('A_pred', Apred,global_step=epoch)
            writer.add_image('input', input_grid_image,global_step=epoch)
            writer.add_image('rev', rev_grid_image,global_step=epoch)
            writer.add_image('pred2', pred2_image,global_step=epoch)

        net.eval()
        val_loss_meter = AverageMeter()
        tic = time.time()
        with torch.no_grad():
            for data in tqdm(val_loader):
                image = data['image'].to(device)
                label = data['ref'].to(device)

                predict,D_logits,Blogits,B_map,ambient = net(image)
                loss_mse = criterion(predict,label)
                
                val_loss_meter.update(loss_mse.item())
            if (epoch+1) % 10 == 0:
                writer.add_image(f'UIEB_val',make_grid(image),epoch)
                writer.add_image(f'UIEB_val_pred',make_grid(predict),epoch)
            
                for data in tqdm(squid_val_loader):
                    name = data['name']
                    in_img = data['image'].to(device)
                    predict,D_logits,Blogits,B_map,ambient = net(in_img)
                    writer.add_image(f'Squid/{name}',make_grid(predict),epoch)
                
        toc = time.time()
        print(f'on val set loss:{val_loss_meter.avg:.5f} time:{toc-tic:.5f}')
        writer.add_scalar('Loss/val',val_loss_meter.avg,epoch)

        if(val_loss_meter.avg < best_val_loss):
            best_val_loss = val_loss_meter.avg
            state_dict = {'net':net.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch}
            torch.save(state_dict, snapshot_path + f'best_val.pth')
            print(f'save best val model on epoch{epoch}')
            f.write(f'save best val model on epoch:{epoch},val loss:{best_val_loss}\n')


        state_dict = {'net':net.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch}
        torch.save(state_dict, snapshot_path + f'latest.pth')

       
    f.close()
                
train(net,num_epochs)
