import importlib
import os
from pathlib import Path
import sys
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
env_path = str(Path(__file__).resolve().parent)
if env_path not in sys.path:
    sys.path.append(env_path)
import torch
import torch.nn.functional as F
import cv2 as cv
import matplotlib.pyplot as plt
from  torchvision import utils as vutils
from lib.test.tracker.bat import BATTrack
from lib.test.evaluation import get_dataset

def read_image(image_file: str):
        im = cv.imread(image_file)
        return cv.cvtColor(im, cv.COLOR_BGR2RGB)

def FeatureMapVisible(outputs):
    outputs = (outputs ** 2).sum(1)
    b, h, w = outputs.size()
    outputs = outputs.view(b, h * w)
    outputs = F.normalize(outputs, p=2, dim=1)
    outputs = outputs.view(b, h, w)

    font = cv.FONT_HERSHEY_COMPLEX
    image_h = image_w = 256
    for j in range(outputs.size(0)):
        am = outputs[j, ...].cpu().numpy()
        am = cv.resize(am, (image_h, image_w))
        am = 255 * (am - np.min(am)) / (
                np.max(am) - np.min(am) + 1e-12
        )
        am = np.uint8(np.floor(am))
        
        am=np.stack((am,am,am),axis=0)
        am=np.transpose(am,(1,2,0))

        am=cv.applyColorMap(am,cv.COLORMAP_JET)
        am = torch.tensor(am).permute(2,0,1).unsqueeze(0)
        return am

def convert2bchw(tensor):
    tensor = (tensor[:64,-320:].unsqueeze(-1).permute(0, 3, 2, 1)).contiguous().view(1,16,16)
    return tensor


def imshow(tensor,path,img_name):
    vis_path = path
    vutils.save_image(tensor, vis_path+img_name+'.jpg', normalize=True,nrow=3)
    
def renorm_img(img):
    from torchvision import transforms
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    reverse_mean = [-i/j for i,j in zip(mean,std)]
    reverse_std = [1/j for j in std]
    img_new = transforms.Normalize(reverse_mean, reverse_std)(img)
    return img_new
def show_mask_on_image(img, mask):
    img = np.float32(img) / 255
    heatmap = cv.applyColorMap(np.uint8(255 * mask), cv.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    cam = heatmap.transpose(2,0,1) + np.float32(img)
    cam = cam / np.max(cam)
    return np.uint8(255 * cam)


'''

'''
if __name__=='__main__':
    dataset_name = 'lasher'
    index = 1
    vis_path = 'vis/attn/attention/{}/'.format(dataset_name)
    if not os.path.exists(vis_path):
        os.mkdir(vis_path)
    param_module = importlib.import_module("lib.test.parameter.{}".format('bat'))
    params = param_module.parameters("rgbt")
    params.debug = 0
    ckpt_path = str(Path(env_path) / 'output/checkpoints/train/bat/rgbt/BATrack_ep0030.pth.tar')
    params.checkpoint = ckpt_path
    tracker = BATTrack(params)
    dataset = get_dataset(dataset_name)
    
    
    for seq in dataset:
        init_info = seq.init_info()
        image_v = read_image(seq.frames_v[0])
        image_t = read_image(seq.frames_i[0])
        images = np.concatenate((image_v,image_t), axis=-1)
        out = tracker.initialize(images, init_info)
        frame_num=0
        for frame_path_v, frame_path_i in zip(seq.frames_v[1:], seq.frames_i[1:]):
            names = frame_path_v.split('/')
            frame_num += 1
            image_name = names[-3] + str(frame_num)
            image_v = read_image(frame_path_v)
            image_i = read_image(frame_path_i)
            
            info = seq.frame_info(frame_num)
            expected_width, expected_height = 960,576
            actual_height, actual_width = image_v.shape[:2]
            actual_heighttir, actual_widthtir = image_i.shape[:2]
            if (actual_width, actual_height) != (actual_heighttir, actual_widthtir):
                image_v = cv.resize(image_v, (actual_widthtir,actual_heighttir), interpolation=cv.INTER_AREA) 
                image_i = cv.resize(image_i, (actual_widthtir,actual_heighttir), interpolation=cv.INTER_AREA)            
            images = np.concatenate((image_v,image_i), axis=-1)
            x_dict, out_dict = tracker.track(images, info, vis_feat=True)
            im_v = renorm_img(x_dict[0].cpu())*255
            im_t = renorm_img(x_dict[1].cpu())*255

            scm_attn = out_dict['scm']
            scm_attni = out_dict['scm_i']
            ten_attn = out_dict['attn'][0]
            ten_attni = out_dict['attni'][0]
            shiyi_attn = out_dict['attn'][1]
            shiyi_attni = out_dict['attni'][1]
            shier_attn = out_dict['attn'][2]
            shier_attni = out_dict['attni'][2]

            ten_w = out_dict['w_r'][0]
            ten_wi = out_dict['w_t'][0]
            shiyi_w = out_dict['w_r'][1]
            shiyi_wi = out_dict['w_t'][1]
            shier_w = out_dict['w_r'][2]
            shier_wi = out_dict['w_t'][2]






            ten_attn_t2s = ten_attn[0,:,:128,-256:]
            ten_attn_t2s_mean = ten_attn_t2s.mean(dim=0)
            mean_ten_attn = ten_attn_t2s_mean.mean(dim=0)
            mean_ten_attn = mean_ten_attn.reshape(16, 16).cpu().numpy() 
            mean_ten_attn = (mean_ten_attn - mean_ten_attn.min()) / (mean_ten_attn.max() - mean_ten_attn.min())

            shiyi_attn_t2s = shiyi_attn[0,:,:128,-256:]
            shiyi_attn_t2s_mean = shiyi_attn_t2s.mean(dim=0)
            mean_shiyi_attn = shiyi_attn_t2s_mean.mean(dim=0)
            mean_shiyi_attn = mean_shiyi_attn.reshape(16, 16).cpu().numpy() 
            mean_shiyi_attn = (mean_shiyi_attn - mean_shiyi_attn.min()) / (mean_shiyi_attn.max() - mean_shiyi_attn.min())


            shier_attn_t2s = shier_attn[0,:,:128,-256:]
            shier_attn_t2s_mean = shier_attn_t2s.mean(dim=0)
            mean_shier_attn = shier_attn_t2s_mean.mean(dim=0)
            mean_shier_attn = mean_shier_attn.reshape(16, 16).cpu().numpy() 
            mean_shier_attn = (mean_shier_attn - mean_shier_attn.min()) / (mean_shier_attn.max() - mean_shier_attn.min())
            shier_attni_t2s = shier_attni[0,:,:128,-256:]
            shier_attni_t2s_mean = shier_attni_t2s.mean(dim=0)
            mean_shier_attni = shier_attni_t2s_mean.mean(dim=0)
            mean_shier_attni = mean_shier_attni.reshape(16, 16).cpu().numpy() 
            mean_shier_attni = (mean_shier_attni - mean_shier_attni.min()) / (mean_shier_attni.max() - mean_shier_attni.min())

            scm_attn_t2s = scm_attn[0,128:192,-256:]
            scm_attn_t2s_mean = scm_attn_t2s.mean(dim=0)
            mean_scm_attn = scm_attn_t2s_mean
            mean_scm_attn = mean_scm_attn.reshape(16, 16).cpu().numpy() 
            mean_scm_attn = (mean_scm_attn - mean_scm_attn.min()) / (mean_scm_attn.max() - mean_scm_attn.min())
            scm_attni_t2s = scm_attni[0,128:192,-256:]
            scm_attni_t2s_mean = scm_attni_t2s.mean(dim=0)
            mean_scm_attni = scm_attni_t2s_mean
            mean_scm_attni = mean_scm_attni.reshape(16, 16).cpu().numpy() 
            mean_scm_attni = (mean_scm_attni - mean_scm_attni.min()) / (mean_scm_attni.max() - mean_scm_attni.min())




            scm_mask = cv.resize(mean_scm_attn, (im_v.shape[1], im_v.shape[2]))
            scm_mask = show_mask_on_image(im_v,scm_mask)
            scm_mask = np.transpose(scm_mask, (1, 2, 0))

            scm_i_mask = cv.resize(mean_scm_attni, (im_t.shape[1], im_t.shape[2]))
            scm_i_mask = show_mask_on_image(im_t,scm_i_mask)
            scm_i_mask = np.transpose(scm_i_mask, (1, 2, 0))

            ten_mask = cv.resize(mean_ten_attn, (im_t.shape[1], im_t.shape[2]))
            ten_mask = show_mask_on_image(im_v,ten_mask)
            ten_mask = np.transpose(ten_mask, (1, 2, 0))

            shiyi_mask = cv.resize(mean_shiyi_attn, (im_t.shape[1], im_t.shape[2]))
            shiyi_mask = show_mask_on_image(im_v,shiyi_mask)
            shiyi_mask = np.transpose(shiyi_mask, (1, 2, 0))

            shier_mask = cv.resize(mean_shier_attn, (im_t.shape[1], im_t.shape[2]))
            shier_mask = show_mask_on_image(im_v,shier_mask)
            shier_mask = np.transpose(shier_mask, (1, 2, 0))

            shier_maski = cv.resize(mean_shier_attni, (im_t.shape[1], im_t.shape[2]))
            shier_maski = show_mask_on_image(im_t,shier_maski)
            shier_maski = np.transpose(shier_maski, (1, 2, 0))


            save_dir = 'vis/attn/attention/lasher' + '/' + names[-3]
            if not os.path.exists(save_dir):
                os.mkdir(save_dir)
            save_path_rgb_ori = save_dir + '/' + image_name + 'rgb.jpg'
            save_path_tir_ori = save_dir + '/' + image_name + 'tir.jpg'
            save_path_weight = save_dir + '/' + image_name + 'shier_rgb.jpg'
            save_path_weighti = save_dir + '/' + image_name + 'shier_tir.jpg'
            save_path_weight_crossrgb = save_dir + '/' + image_name + 'scm_rgb.jpg'
            save_path_weight_crosstir = save_dir + '/' + image_name + 'scm_tir.jpg'
            im_v = np.transpose(im_v.cpu().numpy(), (1, 2, 0))
            im_v = cv.cvtColor(im_v, cv.COLOR_BGR2RGB)
            im_t = np.transpose(im_t.cpu().numpy(), (1, 2, 0))

            if frame_num % 20 == 0:
                if not os.path.exists(save_path_weight):
                    cv.imwrite(save_path_weight_crossrgb,scm_mask)
                    cv.imwrite(save_path_weight_crosstir,scm_i_mask)
                    cv.imwrite(save_path_weight,shier_mask)
                    cv.imwrite(save_path_weighti,shier_maski)
                    cv.imwrite(save_path_rgb_ori,im_v)
                    cv.imwrite(save_path_tir_ori,im_t)
                
        
            
            
        
