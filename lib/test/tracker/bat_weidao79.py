import gc
import math
from pathlib import Path
import random

import cv2
import numpy as np
import os
import torch
import torch.nn as nn

from lib.models.bat import build_batrack
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.data_utils import PreprocessorMM
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class BATTrack(BaseTracker):
    def __init__(self, params):
        super(BATTrack, self).__init__(params)
        network = build_batrack(params.cfg, training=False)
        network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu', weights_only=False)['net'],
            strict=False
        )
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()

        self.preprocessor = PreprocessorMM()
        self.state = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.use_visdom = True
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

        self.initial_template = None
        self.last_template = None
        self.dynamic_template = None
        self.templates_list = []
        self.search_list = []

    def initialize(self, image, info: dict):
        H, W, _ = image.shape

        z_patch_arr, z_resize_factor, z_amask_arr = sample_target(
            image,
            info['init_bbox'],
            self.params.template_factor,
            output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr

        self.u_min = None
        self.ui_min = None
        self.new_template = None
        self.rgb_update = False
        self.tir_update = False
        self.count = 0

        self.score_list = []
        self.ulist = []
        self.score_mean = None
        self.u_mean = None
        self.score_var = None
        self.u_var = None

        self.interval = getattr(self.params, 'template_update_interval', 10)

        self.base_threshold = getattr(self.params, 'template_update_base_threshold', 0.65)
        self.min_threshold = getattr(self.params, 'template_update_min_threshold', 0.50)
        self.max_threshold = getattr(self.params, 'template_update_max_threshold', 0.90)
        self.score_history_len = getattr(self.params, 'template_update_score_history_len', 50)
        self.warmup_frames = getattr(self.params, 'template_update_warmup_frames', 5)
        self.std_scale = getattr(self.params, 'template_update_std_scale', 0.1)
        self.threshold = self.base_threshold

        torch.cuda.empty_cache()
        self.new_template_list = []
        self.search_lists = []
        self.max_score_list = []
        self.update_templates_list = []
        self.update_candidates = []

        x_patch_arr, x_resize_factor, x_amask_arr = sample_target(
            image,
            info['init_bbox'],
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        self.search_init = self.preprocessor.process(x_patch_arr)

        template = self.preprocessor.process(z_patch_arr)
        self.initial_template = template
        self.last_template = template

        with torch.no_grad():
            self.z_tensor = template

        template_bbox = self.transform_bbox_to_crop(
            info['init_bbox'],
            z_resize_factor,
            template.device
        ).squeeze(1)

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)

        z_H, z_W, _ = z_patch_arr.shape
        self.template_mask = self.get_bboxes_masks(template_bbox, 1, z_H, z_W)
        self.template_bboxes_masks = self.template_mask.view(1, -1)
        self.template_mask = self.template_bboxes_masks.to(device=template.device, dtype=torch.long)

        self.state = info['init_bbox']
        self.frame_id = 0

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def _save_template_image(self, template_tensor, frame_id):
        """
        保存模板 tensor 为 png/jpg。
        template_tensor: [1, C, H, W]，通常 C=6，前三个通道为 RGB，后三个通道为 TIR。
        """
        def tensor_to_uint8_img(tensor_chw):
            tensor_chw = tensor_chw.detach().float().cpu()
            if tensor_chw.ndim == 4:
                tensor_chw = tensor_chw[0]
            img = tensor_chw.permute(1, 2, 0).numpy()
            img_min, img_max = img.min(), img.max()
            img = (img - img_min) / (img_max - img_min + 1e-6)
            img = (img * 255.0).clip(0, 255).astype(np.uint8)
            return img

        if not hasattr(self, 'template_save_dir'):
            self.template_save_dir = Path('templates_log')
        self.template_save_dir.mkdir(parents=True, exist_ok=True)

        T_r = tensor_to_uint8_img(template_tensor[:, :3, :, :])
        T_t = tensor_to_uint8_img(template_tensor[:, 3:6, :, :])

        save_path_r = self.template_save_dir / f'template_rgb_f{frame_id:04d}.jpg'
        save_path_t = self.template_save_dir / f'template_tir_f{frame_id:04d}.jpg'
        cv2.imwrite(str(save_path_r), cv2.cvtColor(T_r, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(save_path_t), cv2.cvtColor(T_t, cv2.COLOR_RGB2BGR))

    def get_dynamic_update_threshold(self):
        """
        根据近期跟踪分数计算动态模板更新阈值。

        冷启动阶段使用 base_threshold；
        之后使用 mean + std_scale * std，并限制在 [min_threshold, max_threshold] 内。
        """
        if len(self.score_list) < self.warmup_frames:
            self.threshold = self.base_threshold
            return self.threshold

        recent_scores = np.array(self.score_list[-self.score_history_len:], dtype=np.float32)
        score_mean = float(recent_scores.mean())
        score_std = float(recent_scores.std())

        dynamic_threshold = score_mean + self.std_scale * score_std
        dynamic_threshold = float(np.clip(dynamic_threshold, self.min_threshold, self.max_threshold))

        self.score_mean = score_mean
        self.score_var = float(recent_scores.var())
        self.threshold = dynamic_threshold
        return dynamic_threshold

    def track(self, image, info: dict = None, vis_feat=False):
        H, W, _ = image.shape
        self.frame_id += 1

        prev_state = self.state.copy() if isinstance(self.state, list) else list(self.state)

        x_patch_arr, x_resize_factor, x_amask_arr = sample_target(
            image,
            self.state,
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        self.search_list = [search, search]
        x_tensor = torch.cat(self.search_list, dim=0)

        if self.frame_id == 1:
            self.templates_list = [self.initial_template, self.initial_template]
        else:
            self.templates_list = [self.initial_template, self.last_template]
        self.z_tensor = torch.cat(self.templates_list, dim=0)

        with torch.no_grad():
            out_dict = self.network.forward(
                template=self.z_tensor,
                search=x_tensor,
                ce_template_mask=self.box_mask_z,
                Test=True,
                frame_id=self.frame_id,
                template_masks=self.template_mask
            )

        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response,
            out_dict['size_map'],
            out_dict['offset_map'],
            return_score=True
        )

        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes[0].view(-1, 4)

        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / x_resize_factor).tolist()
        self.state = clip_box(self.map_box_back(pred_box, x_resize_factor), H, W, margin=10)

        update_threshold = self.get_dynamic_update_threshold()
        self.score_list.append(max_score)

        z_patch_arr, z_resize_factor, z_amask_arr = sample_target(
            image,
            self.state,
            self.params.template_factor,
            output_sz=self.params.template_size
        )
        new_template = self.preprocessor.process(z_patch_arr)
        self.new_template = new_template

        if max_score > update_threshold:
            candidate = {
                'template': new_template,
                'score': max_score,
                'threshold': update_threshold,
                'frame_id': self.frame_id,
                'bbox': self.state.copy() if isinstance(self.state, list) else list(self.state),
            }
            self.update_candidates.append(candidate)

            self.max_score_list.append(max_score)
            self.update_templates_list.append(new_template)

        if self.frame_id % self.interval == 0:
            if len(self.update_candidates) > 0:
                selected_candidate = max(self.update_candidates, key=lambda item: item['score'])
                self.last_template = selected_candidate['template']
                self.dynamic_template = selected_candidate['template']

            self.update_candidates.clear()
            self.max_score_list.clear()
            self.update_templates_list.clear()

        if vis_feat:
            x_rs = search[0, :3, :, :]
            x_is = search[0, 3:, :, :]
            T_r = new_template[:, :3, :, :]
            T_i = new_template[:, 3:, :, :]
            x_dict = [x_rs, x_is, T_r, T_i]
            u_m = out_dict['u_m']
            return x_dict, out_dict, u_m, max_score

        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(
                image_BGR,
                f'score:{max_score:.3f} thr:{update_threshold:.3f}',
                (40, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(
                pred_boxes * self.params.search_size / x_resize_factor,
                x_resize_factor
            )
            all_boxes_save = all_boxes.view(-1).tolist()
            return {
                "target_bbox": self.state,
                "all_boxes": all_boxes_save,
                "best_score": max_score
            }
        else:
            return {
                "target_bbox": self.state,
                "best_score": max_score
            }

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def find_median(self, lst):
        sorted_lst = sorted(lst)
        n = len(sorted_lst)
        if n == 0:
            return None
        if n % 2 == 1:
            median_index = (n + 1) // 2 - 1
            return sorted_lst[median_index]
        else:
            median_index = n // 2 - 1
            return (sorted_lst[median_index] + sorted_lst[median_index + 1]) / 2

    def get_bboxes_masks(self, bboxes, B, H, W, patch_size=16):
        grid_h = H // patch_size
        grid_w = W // patch_size

        bboxes_masks = torch.zeros(B, grid_h, grid_w, dtype=torch.bool, device=bboxes.device)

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

        patch_x1 = torch.clamp(patch_x1, 0, grid_w - 1)
        patch_y1 = torch.clamp(patch_y1, 0, grid_h - 1)
        patch_x2 = torch.clamp(patch_x2, 0, grid_w - 1)
        patch_y2 = torch.clamp(patch_y2, 0, grid_h - 1)

        for b in range(B):
            bboxes_masks[b, patch_y1[b]:patch_y2[b] + 1, patch_x1[b]:patch_x2[b] + 1] = True

        return bboxes_masks

    def calculate_p_mean(self, classification_confidences):
        """
        保留原函数，避免外部代码调用时报错。
        当前模板更新默认使用 get_dynamic_update_threshold()。
        """
        n = len(classification_confidences)
        if n == 0:
            return 0.0, 0.0

        p_mean = 0.0
        for m in range(1, n + 1):
            sum_confidences = sum(classification_confidences[:m])
            p_mean += sum_confidences / m
        mean = sum(classification_confidences) / n
        p_mean /= n
        return p_mean, mean


def get_tracker_class():
    return BATTrack
