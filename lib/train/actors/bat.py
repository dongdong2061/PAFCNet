import pdb
import torch.nn as nn
from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.train.admin import multigpu

from scipy.spatial.distance import pdist, squareform
from scipy.stats import wasserstein_distance
import torch.nn.functional as F
from scipy.spatial.distance import cdist
import numpy as np
from thop import profile, clever_format
class BATActor(BaseActor):
    """ Actor for training BAT models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize
        self.cfg = cfg

        self.criterion = nn.BCEWithLogitsLoss()

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        out_dict = self.forward_pass(data)
        loss, status = self.compute_losses(out_dict, data)

        return loss, status
    
    def get_bboxes_masks(self, bboxes, B, H, W, patch_size=16):
        grid_size = H // patch_size

        bboxes_masks = torch.zeros(B, grid_size, grid_size, dtype=torch.bool, device=bboxes.device)

        x1, y1, w, h = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]

        x1_pixel = x1 * W
        y1_pixel = y1 * H
        w_pixel = w * W
        h_pixel = h * H
        x2_pixel = x1_pixel + w_pixel
        y2_pixel = y1_pixel + h_pixel

        patch_x1 = (x1_pixel // patch_size).long()
        patch_y1 = (y1_pixel // patch_size).long()
        patch_x2 = (x2_pixel // patch_size).long()
        patch_y2 = (y2_pixel // patch_size).long()

        patch_x1 = torch.clamp(patch_x1, 0, grid_size - 1)
        patch_y1 = torch.clamp(patch_y1, 0, grid_size - 1)
        patch_x2 = torch.clamp(patch_x2, 0, grid_size - 1)
        patch_y2 = torch.clamp(patch_y2, 0, grid_size - 1)

        for b in range(B):
            bboxes_masks[b, patch_y1[b]:patch_y2[b] + 1, patch_x1[b]:patch_x2[b] + 1] = True

        return bboxes_masks   



    def forward_pass(self, data):

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])

        box_mask_z = None
        ce_keep_rate = None
        self.epoch = data['epoch']
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        if len(template_list) == 1:
            template_list = template_list[0]

        B,C,H_S,W_S = search_img.size()
        search_bboxes = torch.tensor(data['search_anno'][-1], dtype=torch.float32, device='cuda')
        self.search_bboxes_masks = self.get_bboxes_masks(search_bboxes, B, H_S, W_S)
        self.search_bboxes_masks = self.search_bboxes_masks.view(B, -1)
        self.search_masks = torch.where(self.search_bboxes_masks, torch.tensor(1).to('cuda'), torch.tensor(0).to('cuda')).to('cuda')
        
        
        B,C,H_T,W_T = template_img_i.size()
        template_bboxes = torch.tensor(data['template_anno'][-1], dtype=torch.float32, device='cuda')
        template_bboxes_masks = self.get_bboxes_masks(template_bboxes, B, H_T, W_T)
        self.template_bboxes_masks = template_bboxes_masks.view(B, -1)     
        self.template_masks = torch.where(self.template_bboxes_masks, torch.tensor(1).to('cuda'), torch.tensor(0).to('cuda')).to('cuda')  

        if len(template_list) == 2:
            template_bboxes = torch.tensor(data['template_anno'][0], dtype=torch.float32, device='cuda')
            template_bboxes_masks = self.get_bboxes_masks(template_bboxes, B, H_T, W_T)
            self.template_bboxes_masks = template_bboxes_masks.view(B, -1)     
            self.template_masks_ = self.template_masks2 = torch.where(self.template_bboxes_masks, torch.tensor(1).to('cuda'), torch.tensor(0).to('cuda')).to('cuda')
            template_mask_list = []
            for i in range(B):
                template_mask_list.append(torch.cat([self.template_masks2[i].unsqueeze(0),self.template_masks[i].unsqueeze(0)],dim=0))
            self.template_masks2 = torch.cat(template_mask_list,dim=0)
            search_mask_list = []
            for i in range(B):
                search_mask_list.append(torch.cat([self.search_masks[i].unsqueeze(0),self.search_masks[i].unsqueeze(0)],dim=0))
            self.search_masks = torch.cat(search_mask_list,dim=0)
            out_dict = self.net(template=template_list,
                                search=search_img,
                                ce_template_mask=box_mask_z,
                                ce_keep_rate=ce_keep_rate,
                                return_last_attn=False,
                                seq_name =None,
                                template_masks = self.template_masks2,
                                )
        else:
            flops, params = profile(self.net, inputs=(template_list,
                                search_img,
                                box_mask_z,
                                ce_keep_rate,
                                False,
                                None,
                                self.template_masks,))
            flops, params = clever_format([flops, params], "%.3f")
            print(f"FLOPs: {flops}")
            print(f"Params: {params}")   


            out_dict = self.net(template=template_list,
                                search=search_img,
                                ce_template_mask=box_mask_z,
                                ce_keep_rate=ce_keep_rate,
                                return_last_attn=False,
                                seq_name =None,
                                template_masks = self.template_masks,
                                )

        return out_dict

    def compute_losses(self, pred_dict, gt_dict,return_status=True):

        gt_bbox = gt_dict['search_anno'][-1]
        B,_ = gt_bbox.shape
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)


        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        pred_boxes_vec= box_cxcywh_to_xyxy(pred_boxes)
        pred_boxes_vec = pred_boxes_vec.view(-1, 4)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)
        gt_boxes_vec = gt_boxes_vec[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0,max=1.0)

        
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()



        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)
        loss = self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * l1_loss + self.loss_weight['focal'] * location_loss

        if return_status:
            mean_iou = iou.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                      "IoU": mean_iou.item(),
                    }
            return loss, status
        else:
            return loss


    
    def emd_loss(self,gt_track,pred_track):
        device = torch.device('cuda:0')
        gt_centroids = (gt_track[:, :2] + gt_track[:, 2:]) / 2
        pred_centeroids = (pred_track[:, :2] + pred_track[:, 2:]) / 2
        sequence = torch.arange(1, 33, 1).to(device)
        true_3d_coords = torch.cat((gt_centroids, sequence.unsqueeze(1)), dim=1)
        predicted_3d_coords = torch.cat((pred_centeroids, sequence.unsqueeze(1)), dim=1)

        predicted_points_np = predicted_3d_coords.cpu().detach().numpy()
        true_points_np = true_3d_coords.cpu().detach().numpy()

        x,y,z = predicted_points_np[:, 0],predicted_points_np[:, 1],predicted_points_np[:, 2]
        x2,y2,z2 = true_points_np[:, 0],true_points_np[:, 1],true_points_np[:, 2]

        distance_matrix = np.sqrt(np.power(x-x2,2)+np.power(y-y2,2)+np.power(z-z2,2))

        emd = torch.from_numpy(distance_matrix).to(device).mean() * 0.1
        return emd

    def Uncertainy_Location(self,sigma_w,sigma_h,gw,gh,w,h):
        w_loss = self.gaussian_dist_pdf(gw,w,sigma_w)+1e-9
        h_loss = self.gaussian_dist_pdf(gh,h,sigma_h)+1e-9

        return 0.05*(w_loss + h_loss)


    def gaussian_dist_pdf(self,val, mean, var):
        return torch.exp((-var))*(val - mean) ** 2.0 + var / 2


    def kl_divergence(self,alpha, num_classes, device):
        ones = torch.ones([1, num_classes], dtype=torch.float32, device=device)
        sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
        first_term = (
            torch.lgamma(sum_alpha)
            - torch.lgamma(alpha).sum(dim=1, keepdim=True)
            + torch.lgamma(ones).sum(dim=1, keepdim=True)
            - torch.lgamma(ones.sum(dim=1, keepdim=True))
        )
        second_term = (
            (alpha - ones)
            .mul(torch.digamma(alpha) - torch.digamma(sum_alpha))
            .sum(dim=1, keepdim=True)
        )
        kl = first_term + second_term
        return kl








        
        
        
        


        
