# ------------------------------------------------------------------------
# Modified from MOTRv2 (https://github.com/megvii-research/MOTRv2)
# Copyright (c) 2022 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------

"""
model and criterion classes.
"""
import copy
import math
import datetime
import numpy as np
import torch
import torch.nn.functional as F

from torch import nn, Tensor
from typing import List
from util import box_ops, checkpoint
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate, get_rank,
                       is_dist_avail_and_initialized, inverse_sigmoid,
                       linear_assignment)

from models.structures import Instances, Boxes, pairwise_iou, matched_boxlist_iou

from .backbone import build_backbone
from .deformable_transformer_plus import build_deforamble_transformer, pos2posemb
from .query_updating import build as build_query_updating_layer
from .deformable_detr import SetCriterion, MLP, focal_loss
from .prototype_bank import PrototypeMemoryBank
from .loss import MultiPosCrossEntropyLoss, L2Loss


class ClipMatcher(SetCriterion):
    def __init__(self, num_classes, matcher, weight_dict, losses, match_thresh,
                 progressive_alpha=0.8):
        super().__init__(num_classes, matcher, weight_dict, losses)
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.match_thresh = match_thresh
        self.focal_loss = True
        self.losses_dict = {}
        self._current_frame_idx = 0
        self.mpce_loss = MultiPosCrossEntropyLoss()
        self._last_new_valid_indices = None
        self.progressive_alpha = progressive_alpha
        self._proto_readiness = 0.0

    def initialize_for_single_clip(self, gt_instances: List[Instances]):
        self.gt_instances = gt_instances
        self.sample_device = torch.device('cpu')
        self._current_frame_idx = 0
        self.losses_dict = {}
        self.num_frames = len(gt_instances)
        self._last_new_valid_indices = None
        self._proto_readiness = 0.0

    def _step(self):
        self._current_frame_idx += 1

    def get_num_boxes(self, num_samples):
        num_boxes = torch.as_tensor(num_samples, dtype=torch.float32, device=self.sample_device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()
        return num_boxes

    def get_loss(self, loss: str, outputs: dict):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'pt_weights': self.loss_pt_weights,
            'pp_weights': self.loss_pp_weights,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs)

    def set_proto_readiness(self, r: float):
        self._proto_readiness = float(r)

    def get_dynamic_weights(self):
        r = self._proto_readiness
        w_pc = self.progressive_alpha * r
        return w_pc

    def loss_boxes(self, outputs):
        gt_instances = outputs['gt_instances']
        indices = outputs['indices']
        num_boxes = outputs['num_boxes']
        filtered_idx = []
        for src_per_img, tgt_per_img in indices:
            keep = tgt_per_img != -1
            filtered_idx.append((src_per_img[keep], tgt_per_img[keep]))
        indices = filtered_idx
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([gt_per_img.boxes[i] for gt_per_img, (_, i) in zip(gt_instances, indices)], dim=0)
        target_obj_ids = torch.cat([gt_per_img.obj_ids[i] for gt_per_img, (_, i) in zip(gt_instances, indices)], dim=0)
        mask = (target_obj_ids != -1)
        loss_bbox = F.l1_loss(src_boxes[mask], target_boxes[mask], reduction='none')
        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes[mask]),
            box_ops.box_cxcywh_to_xyxy(target_boxes[mask])))
        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_pt_weights(self, outputs):
        weights_cos = outputs['pt_weights_cos']
        weights_mm = outputs['pt_weights_mm']
        if weights_cos.numel() > 0:
            gt = torch.zeros_like(weights_cos)
            pt_matched_indices = outputs['pt_matched_indices']
            gt[pt_matched_indices[:, 0], pt_matched_indices[:, 1]] = 1
            loss_1 = focal_loss(weights_cos, gt, alpha=1-1/weights_cos.shape[1],
                                gamma=2, num_boxes=weights_cos.shape[0], mean_in_dim0=False)
            loss_2 = self.mpce_loss(weights_mm, gt, (gt.sum(dim=1) > 0).float())
            loss = loss_1 + loss_2
        else:
            loss = torch.tensor(0.0, device=self.sample_device)
        return {'loss_pt_weight': loss}

    def loss_pp_weights(self, outputs):
        weights_cos = outputs['pp_weights_cos']
        weights_mm = outputs['pp_weights_mm']
        if weights_cos.numel() > 0:
            gt = torch.eye(weights_cos.shape[1], dtype=torch.float32, device=weights_cos.device)
            loss1 = focal_loss(weights_cos, gt, alpha=1-1/weights_cos.shape[1],
                               gamma=2, num_boxes=weights_cos.shape[0], mean_in_dim0=False)
            loss2 = self.mpce_loss(weights_mm, gt, (gt.sum(dim=1) > 0).float())
            loss = loss1 + loss2
        else:
            loss = torch.tensor(0.0, device=self.sample_device)
        return {'loss_pp_weight': loss}

    def loss_pc_weights(self, pc_weights_cos, pc_weights_mm, gt_id_matrix):
        if pc_weights_cos is None or pc_weights_cos.numel() == 0:
            loss = torch.tensor(0.0, device=self.sample_device)
        else:
            gt = gt_id_matrix.float().to(pc_weights_cos.device)
            loss1 = focal_loss(
                pc_weights_cos, gt,
                alpha=1 - 1 / max(pc_weights_cos.shape[1], 1),
                gamma=2,
                num_boxes=pc_weights_cos.shape[0],
                mean_in_dim0=False,
            )
            loss2 = self.mpce_loss(pc_weights_mm, gt, (gt.sum(dim=1) > 0).float())
            w_pc = self.get_dynamic_weights()
            loss = w_pc * (loss1 + loss2)

        key = 'weight_loss_cross_clip'
        if key in self.losses_dict:
            self.losses_dict[key] = self.losses_dict[key] + loss
        else:
            self.losses_dict[key] = loss

    def match_for_single_frame(self, outputs: dict, num_proposals: int):
        gt_instances_i = self.gt_instances[self._current_frame_idx]
        track_instances: Instances = outputs['track_instances']
        track_instances.matched_gt_ids[:] = -1
        pt_weights_cos = outputs['pt_weights_cos'][0]
        pt_weights_mm = outputs['pt_weights_mm'][0]

        is_valid = track_instances.gt_ids[:num_proposals] >= -1
        valid_proposal_instances = track_instances[:num_proposals][is_valid]
        invalid_proposal_instances = track_instances[:num_proposals][~is_valid]
        track_query_instances = track_instances[num_proposals:]
        proposal_instances = track_instances[:num_proposals]

        i, j = torch.where(valid_proposal_instances.gt_ids[:, None] == gt_instances_i.obj_ids)
        matched_indices = torch.stack([i, j], dim=1).to(pt_weights_cos.device)
        valid_proposal_instances.matched_gt_ids[i] = j

        valid_proposal_instances.obj_ids[matched_indices[:, 0]] = gt_instances_i.obj_ids[matched_indices[:, 1]].long()
        valid_proposal_instances.matched_gt_ids[matched_indices[:, 0]] = matched_indices[:, 1]
        assert torch.all(valid_proposal_instances.obj_ids >= 0) and torch.all(valid_proposal_instances.matched_gt_ids >= 0)

        active_idxes = (valid_proposal_instances.obj_ids >= 0) & (valid_proposal_instances.matched_gt_ids >= 0)
        active_track_boxes = valid_proposal_instances.pred_boxes[active_idxes]
        if len(active_track_boxes) > 0:
            gt_boxes = gt_instances_i.boxes[valid_proposal_instances.matched_gt_ids[active_idxes]]
            active_track_boxes = box_ops.box_cxcywh_to_xyxy(active_track_boxes)
            gt_boxes = box_ops.box_cxcywh_to_xyxy(gt_boxes)
            valid_proposal_instances.iou[active_idxes] = matched_boxlist_iou(Boxes(active_track_boxes), Boxes(gt_boxes))

        neg_valid_proposal_mask = valid_proposal_instances.iou < 0.5
        neg_is_valid_idx = torch.where(is_valid)[0][neg_valid_proposal_mask]
        is_valid_mask = torch.ones_like(is_valid, dtype=torch.bool)
        is_valid_mask[neg_is_valid_idx] = False
        new_is_valid = is_valid[is_valid_mask]
        new_valid_proposal_instances = valid_proposal_instances[~neg_valid_proposal_mask]
        pt_weights_cos, pt_weights_mm = pt_weights_cos[is_valid_mask], pt_weights_mm[is_valid_mask]
        valid_pt_weights_cos = pt_weights_cos[new_is_valid]
        valid_pt_weights_mm = pt_weights_mm[new_is_valid]

        is_valid_indices = torch.where(is_valid)[0]
        new_valid_original_indices = is_valid_indices[~neg_valid_proposal_mask]
        self._last_new_valid_indices = new_valid_original_indices

        i, j = torch.where(new_valid_proposal_instances.gt_ids[:, None] == track_query_instances.gt_ids)
        pt_matched_indices = torch.stack([i, j], dim=1).to(pt_weights_cos.device)

        with torch.no_grad():
            for (valid_p_idx, t_idx) in pt_matched_indices:
                similarity = valid_pt_weights_cos[valid_p_idx, t_idx]
                if similarity < 1 - self.match_thresh:
                    new_valid_proposal_instances.obj_ids[valid_p_idx] = -1
                    new_valid_proposal_instances.gt_ids[valid_p_idx] = -2
                else:
                    track_query_instances.obj_ids[t_idx] = -1
                    new_valid_proposal_instances.matched_track_embedding[valid_p_idx] = track_query_instances.query_pos[t_idx]
                    new_valid_proposal_instances.new[valid_p_idx] = False

            pt_weight_np = pt_weights_cos.detach().clone().cpu().numpy().astype('float32')
            matches, unmatched_ps, unmatched_ts = linear_assignment(1 - pt_weight_np, thresh=self.match_thresh)
            for invalid_p_idx in torch.where(~new_is_valid)[0].cpu().numpy():
                assert invalid_p_idx not in pt_matched_indices.cpu().numpy()[:, 0]
                p_idx = (~new_is_valid)[:invalid_p_idx].sum()
                if invalid_p_idx in matches[:, 0]:
                    t_idx = matches[matches[:, 0] == invalid_p_idx][0][1]
                    assert new_is_valid[invalid_p_idx] == False
                    if track_query_instances.gt_ids[t_idx] >= 0:
                        invalid_proposal_instances.gt_ids[p_idx] = -3
                    else:
                        track_query_instances.gt_ids[t_idx] = -3
                        invalid_proposal_instances.matched_track_embedding[p_idx] = track_query_instances.query_pos[t_idx]
                        invalid_proposal_instances.new[p_idx] = False
                else:
                    invalid_proposal_instances.new[p_idx] = True

        num_boxes = max(len(valid_proposal_instances.pred_boxes), 1)
        outputs_last = {
            'pred_boxes': valid_proposal_instances.pred_boxes.unsqueeze(0),
            'indices': [(matched_indices[:, 0], matched_indices[:, 1])],
            'gt_instances': [gt_instances_i],
            'pt_weights_cos': valid_pt_weights_cos,
            'pt_weights_mm': valid_pt_weights_mm,
            'pt_matched_indices': pt_matched_indices,
            'pp_weights_cos': outputs['pp_weights_cos'][0],
            'pp_weights_mm': outputs['pp_weights_mm'][0],
            'num_boxes': num_boxes,
        }
        self.sample_device = pt_weights_cos.device
        for loss in self.losses:
            new_track_loss = self.get_loss(loss, outputs=outputs_last)
            self.losses_dict.update(
                {'frame_{}_{}'.format(self._current_frame_idx, key): value
                 for key, value in new_track_loss.items()})

        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                outputs_layer = {
                    'pred_boxes': aux_outputs['pred_boxes'][0, is_valid].unsqueeze(0),
                    'indices': [(matched_indices[:, 0], matched_indices[:, 1])],
                    'gt_instances': [gt_instances_i],
                    'pt_weights_cos': aux_outputs['pt_weights_cos'][0, is_valid_mask][new_is_valid],
                    'pt_weights_mm': aux_outputs['pt_weights_mm'][0, is_valid_mask][new_is_valid],
                    'pt_matched_indices': pt_matched_indices,
                    'pp_weights_cos': aux_outputs['pp_weights_cos'][0],
                    'pp_weights_mm': aux_outputs['pp_weights_mm'][0],
                    'num_boxes': num_boxes,
                }
                for loss in self.losses:
                    l_dict = self.get_loss(loss, outputs=outputs_layer)
                    self.losses_dict.update(
                        {'frame_{}_aux{}_{}'.format(self._current_frame_idx, i, key): value
                         for key, value in l_dict.items()})
        self._step()
        return Instances.cat([new_valid_proposal_instances, invalid_proposal_instances, track_query_instances])

    def forward(self, outputs, input_data: dict):
        losses = outputs.pop("losses_dict")
        for loss_name, loss in losses.items():
            losses[loss_name] /= self.num_frames
        return losses


class RuntimeTrackerBase(object):
    def __init__(self, val_match_high_thresh, val_match_low_thresh, miss_tolerance, match_high_score):
        self.val_match_high_thresh = val_match_high_thresh
        self.val_match_low_thresh = val_match_low_thresh
        self.miss_tolerance = miss_tolerance
        self.match_high_score = match_high_score
        self.max_obj_id = 0

    def clear(self):
        self.max_obj_id = 0

    def update(self, track_instances: Instances, weights):
        num_proposals = weights.shape[0]
        proposal_instances = track_instances[:num_proposals]
        high_score_mask = proposal_instances.det_scores > self.match_high_score
        low_score_mask = ~high_score_mask
        high_proposal_instances = proposal_instances[high_score_mask]
        low_proposal_instances = proposal_instances[low_score_mask]
        track_query_instances = track_instances[num_proposals:]
        device = proposal_instances.obj_ids.device
        assert torch.all(proposal_instances.disappear_time == 0)

        high_weights = weights[high_score_mask].cpu().numpy().astype('float32')
        high_matches, high_unmatched_p, high_unmatched_t = linear_assignment(1 - high_weights, thresh=self.val_match_high_thresh)
        high_proposal_instances.obj_ids[high_matches[:, 0]] = track_query_instances.obj_ids[high_matches[:, 1]]
        high_proposal_instances.new[high_matches[:, 0]] = False
        high_proposal_instances.matched_track_embedding[high_matches[:, 0]] = track_query_instances.query_pos[high_matches[:, 1]]
        track_query_instances.obj_ids[high_matches[:, 1]] = -1

        low_weights = weights[low_score_mask][:, high_unmatched_t].cpu().numpy().astype('float32')
        low_matches, low_unmatched_p, low_unmatched_t = linear_assignment(1 - low_weights, thresh=self.val_match_low_thresh)
        low_proposal_instances.obj_ids[low_matches[:, 0]] = track_query_instances.obj_ids[high_unmatched_t[low_matches[:, 1]]]
        low_proposal_instances.new[low_matches[:, 0]] = False
        low_proposal_instances.matched_track_embedding[low_matches[:, 0]] = track_query_instances.query_pos[high_unmatched_t[low_matches[:, 1]]]
        track_query_instances.obj_ids[high_unmatched_t[low_matches[:, 1]]] = -1

        num_new_objs = high_unmatched_p.size
        high_proposal_instances.obj_ids[high_unmatched_p] = self.max_obj_id + torch.arange(num_new_objs, device=device)
        self.max_obj_id += num_new_objs
        low_proposal_instances.obj_ids[low_unmatched_p] = -1
        track_query_instances.disappear_time[high_unmatched_t[low_unmatched_t]] += 1
        to_del = track_query_instances.disappear_time >= self.miss_tolerance
        track_query_instances.obj_ids[to_del] = -1
        return Instances.cat([high_proposal_instances, low_proposal_instances, track_query_instances])


class TrackerPostProcess(nn.Module):
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, track_instances: Instances, target_size) -> Instances:
        out_bbox = track_instances.pred_boxes
        if len(out_bbox) != 0:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
            boxes = boxes.clamp(min=0, max=1)
            img_h, img_w = target_size
            scale_fct = torch.Tensor([img_w, img_h, img_w, img_h]).to(boxes)
            boxes = boxes * scale_fct[None, :]
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32, device=out_bbox.device)
        track_instances.boxes = boxes
        return track_instances


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class ProMoTrack(nn.Module):
    def __init__(self, backbone, transformer, num_classes, num_feature_levels, criterion, track_embed,
                 aux_loss=True, with_box_refine=False, two_stage=False,
                 use_checkpoint=False,
                 proto_alpha=0.9,
                 proto_lambda=0.3,
                 proto_num_prototypes=4,
                 proto_novelty_thresh=0.6,
                 proto_warm_alpha_min=0.3,
                 proto_motion_alpha=0.7,   # 新增：速度EMA平滑系数
                 motion_lambda=0.1,
                 fusion_mode="weighted",
                 proto_fusion_thresh=0.0,
                 motion_fusion_thresh=0.0,
                 use_mpmb=True,      # 新增：MPMB 总开关
                 use_maa=True,
                 use_proto_attention=True,
                 use_proto_loss=True,
                 use_proto_fusion=True,
                 ):
        super().__init__()
        self.num_clip = 0
        self.debug_file_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        self.track_embed = track_embed
        self.transformer = transformer
        hidden_dim = transformer.d_model
        self.num_classes = num_classes
        self.num_feature_levels = num_feature_levels
        self.use_checkpoint = use_checkpoint
        self.proto_lambda = proto_lambda
        self.motion_lambda = motion_lambda
        self.fusion_mode = fusion_mode
        self.proto_fusion_thresh = proto_fusion_thresh
        self.motion_fusion_thresh = motion_fusion_thresh
        self.use_mpmb = use_mpmb
        self.use_maa = use_maa
        self.use_proto_attention = use_proto_attention
        self.use_proto_loss = use_proto_loss
        self.use_proto_fusion = use_proto_fusion

        self.det_embed = nn.Embedding(1, hidden_dim)
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        self.two_stage = two_stage

        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        num_pred = (transformer.decoder.num_layers + 1) if two_stage else transformer.decoder.num_layers
        if with_box_refine:
            self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
            nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            self.bbox_embed = None
            self.transformer.decoder.bbox_embed = None

        if two_stage:
            self.transformer.decoder.class_embed = self.class_embed
            for box_embed in self.bbox_embed:
                nn.init.constant_(box_embed.layers[-1].bias.data[2:], 0.0)

        self.post_process = TrackerPostProcess()
        self.track_base = None
        self.criterion = criterion

        self.proto_bank = PrototypeMemoryBank(
            d_model=hidden_dim,
            alpha=proto_alpha,
            max_tracks=500,
            num_prototypes=proto_num_prototypes,
            novelty_thresh=proto_novelty_thresh,
            warm_alpha_min=proto_warm_alpha_min,
            detach_features=True,
            motion_alpha=proto_motion_alpha,
        )
        self.weight_attn = self.transformer.decoder.layers[-1].weight_attn

        # 记录每条 track 的帧龄，供 update_with_confidence 的 warmup 机制使用
        self._track_ages: dict = {}

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def _generate_empty_tracks(self, proposals=None):
        track_instances = Instances((1, 1))
        _, d_model = self.det_embed.weight.shape
        if proposals is None:
            track_instances.ref_pts = torch.empty((0, 4), dtype=torch.float32)
            track_instances.query_pos = torch.empty((0, d_model), dtype=torch.float32)
            track_instances.labels = torch.empty((0), dtype=torch.long)
            track_instances.det_scores = torch.empty((0), dtype=torch.float32)
        else:
            track_instances.ref_pts = proposals[:, :4]
            track_instances.query_pos = pos2posemb(proposals[:, 4:5], d_model) + self.det_embed.weight
            track_instances.labels = proposals[:, 5].long()
            track_instances.det_scores = proposals[:, 4].float()
        track_instances.output_embedding = torch.zeros((len(track_instances), d_model))
        track_instances.obj_ids = torch.full((len(track_instances),), -1, dtype=torch.long)
        track_instances.matched_gt_ids = torch.full((len(track_instances),), -1, dtype=torch.long)
        track_instances.disappear_time = torch.zeros((len(track_instances),), dtype=torch.long)
        track_instances.iou = torch.zeros((len(track_instances),), dtype=torch.float32)
        track_instances.pred_boxes = torch.zeros((len(track_instances), 4), dtype=torch.float32)
        track_instances.save_period = torch.zeros((len(track_instances),), dtype=torch.float32)
        track_instances.matched_track_embedding = torch.zeros((len(track_instances), d_model), dtype=torch.float32)
        track_instances.new = torch.ones((len(track_instances),), dtype=torch.bool)
        if self.training:
            if proposals is None:
                track_instances.gt_ids = torch.empty((0), dtype=torch.long)
            else:
                track_instances.gt_ids = proposals[:, 6].long()
        return track_instances.to(self.det_embed.weight.device)

    def clear(self):
        if not self.training:
            self.track_base.clear()
            self.proto_bank.reset()
            self._track_ages.clear()

    @torch.jit.unused
    def _set_aux_loss(self, outputs_coord, pt_weights_cos, pp_weights_cos, pt_weights_mm, pp_weights_mm):
        return [{'pred_boxes': a, 'pt_weights_cos': b, 'pp_weights_cos': c,
                 'pt_weights_mm': d, 'pp_weights_mm': e}
                for a, b, c, d, e in zip(outputs_coord[:-1], pt_weights_cos[:-1],
                                          pp_weights_cos[:-1], pt_weights_mm[:-1], pp_weights_mm[:-1])]

    def _get_proto_bank_tensor(self, device):
        if not (self.use_mpmb and self.use_proto_attention):
            return None, None
        proto_feats = self.proto_bank.get_bank_tensor(device)
        if proto_feats is None:
            return None, None
        proto_bank_tensor = proto_feats.unsqueeze(0)
        proto_bank_pad_mask = torch.zeros(
            1, proto_feats.shape[0], dtype=torch.bool, device=device)
        return proto_bank_tensor, proto_bank_pad_mask

    def _build_gt_id_matrix(self, proposal_gt_ids: torch.Tensor, device: torch.device):
        if not (self.use_mpmb and self.use_proto_loss):
            return None
        proto_ids = self.proto_bank.get_bank_ids()
        if not proto_ids:
            return None
        proto_id_tensor = torch.tensor(proto_ids, dtype=torch.long, device=device)
        matrix = proposal_gt_ids.unsqueeze(1) == proto_id_tensor.unsqueeze(0)
        matrix[proposal_gt_ids < 0] = False
        return matrix

    def _forward_single_image(self, samples, track_instances: Instances, num_proposals: int, gtboxes=None):
        features, pos = self.backbone(samples)
        src, mask = features[-1].decompose()
        assert mask is not None

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None

        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)

        if gtboxes is not None:
            raise ValueError("gtboxes is not None")

        query_embed = track_instances.query_pos
        ref_pts = track_instances.ref_pts
        attn_mask = None

        device = query_embed.device
        proto_bank_tensor, proto_bank_pad_mask = self._get_proto_bank_tensor(device)

        (p_hs, init_p_ref_pts, inter_p_ref_pts,
         pt_weights_cos, pp_weights_cos,
         pt_weights_mm, pp_weights_mm,
         pc_weights_cos, pc_weights_mm,
         hs_pre_proto) = \
            self.transformer(srcs, masks, pos, num_proposals, query_embed,
                             ref_pts=ref_pts, attn_mask=attn_mask,
                             proto_bank=proto_bank_tensor,
                             proto_bank_pad_mask=proto_bank_pad_mask)

        outputs_coords = []
        for lvl in range(p_hs.shape[0]):
            if lvl == 0:
                reference = init_p_ref_pts
            else:
                reference = inter_p_ref_pts[lvl - 1]
            if self.bbox_embed is not None:
                reference = inverse_sigmoid(reference)
                tmp = self.bbox_embed[lvl](p_hs[lvl])
                if reference.shape[-1] == 4:
                    tmp += reference
                else:
                    assert reference.shape[-1] == 2
                    tmp[..., :2] += reference
                outputs_coord = tmp.sigmoid()
            else:
                outputs_coord = reference
            outputs_coords.append(outputs_coord)

        outputs_coord = torch.stack(outputs_coords)

        out = {
            'pred_boxes': outputs_coord[-1],
            'pt_weights_cos': pt_weights_cos[-1],
            'pp_weights_cos': pp_weights_cos[-1],
            'pt_weights_mm': pt_weights_mm[-1],
            'pp_weights_mm': pp_weights_mm[-1],
            'pc_weights_cos': pc_weights_cos[-1] if pc_weights_cos is not None else None,
            'pc_weights_mm':  pc_weights_mm[-1]  if pc_weights_mm  is not None else None,
        }
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_coord, pt_weights_cos, pp_weights_cos, pt_weights_mm, pp_weights_mm)
        out['hs'] = p_hs[-1]
        out['hs_pre_proto'] = hs_pre_proto
        return out

    def _post_process_single_image(self, frame_res, track_instances, num_proposals, is_last):
        track_instances.pred_boxes[:num_proposals] = frame_res['pred_boxes'][0]
        track_instances.output_embedding[:num_proposals] = frame_res['hs'][0, :num_proposals]
        track_instances.matched_track_embedding[:num_proposals] = frame_res['hs'][0, :num_proposals]

        if self.training:
            r_frame = min(
                self.criterion._current_frame_idx / max(self.criterion.num_frames - 1, 1),
                1.0
            )
            self.criterion.set_proto_readiness(r_frame)

            frame_res['track_instances'] = track_instances
            track_instances = self.criterion.match_for_single_frame(frame_res, num_proposals)

            new_valid_orig_idx = self.criterion._last_new_valid_indices

            pc_weights_cos = frame_res.get('pc_weights_cos', None)
            pc_weights_mm  = frame_res.get('pc_weights_mm', None)

            if (pc_weights_cos is not None
                    and new_valid_orig_idx is not None
                    and len(new_valid_orig_idx) > 0):
                pc_cos_valid = pc_weights_cos[0][new_valid_orig_idx]
                pc_mm_valid  = pc_weights_mm[0][new_valid_orig_idx]

                n_new_valid = len(new_valid_orig_idx)
                proposal_gt_ids = track_instances.gt_ids[:n_new_valid]

                gt_id_matrix = self._build_gt_id_matrix(proposal_gt_ids, pc_cos_valid.device)

                if gt_id_matrix is not None:
                    self.criterion.loss_pc_weights(pc_cos_valid, pc_mm_valid, gt_id_matrix)

            if self.use_mpmb and new_valid_orig_idx is not None and len(new_valid_orig_idx) > 0:
                n_new_valid = len(new_valid_orig_idx)
                new_valid_hs_pre = frame_res['hs_pre_proto'][0][new_valid_orig_idx]
                new_valid_gt_ids = track_instances.gt_ids[:n_new_valid]
                new_valid_iou    = track_instances.iou[:n_new_valid]

                update_mask = new_valid_gt_ids >= 0
                if update_mask.any():
                    update_ids    = new_valid_gt_ids[update_mask]
                    update_feats  = new_valid_hs_pre[update_mask]
                    update_scores = new_valid_iou[update_mask]

                    self.proto_bank.update_with_confidence(
                        track_ids=update_ids,
                        features=update_feats,
                        scores=update_scores,
                        warmup_frames=5,
                        track_ages=self._track_ages,
                    )

                    for tid in update_ids.tolist():
                        self._track_ages[int(tid)] = self._track_ages.get(int(tid), 0) + 1

        else:
            pt_weights = frame_res['pt_weights_cos']
            s_temporal = pt_weights[0]

            proposal_instances_pre = track_instances[:num_proposals]
            proposals_feat     = frame_res['hs'][0, :num_proposals]
            proposals_feat_pre = frame_res['hs_pre_proto'][0, :num_proposals]

            high_score_mask = proposal_instances_pre.det_scores > self.track_base.match_high_score

            track_query_instances = track_instances[num_proposals:]
            track_obj_ids = track_query_instances.obj_ids

            # [MODIFY 1] track_base.update 内部会对 track_obj_ids 做 in-place 修改
            # （把已匹配轨迹的 obj_id 设为 -1），导致后续无法通过 obj_id 找到对应列。
            # 在 update 之前先保存一份原始 ID 列表，用于之后精确定位 s_final 的列号。
            track_ids_before_list = track_obj_ids.tolist()

            s_proto_aligned = torch.zeros_like(s_temporal)
            s_motion = torch.zeros_like(s_temporal)

            if self.use_mpmb and self.use_proto_fusion and self.proto_lambda > 0:
                proto_ids = self.proto_bank.get_bank_ids()
                proto_feats = self.proto_bank.get_bank_tensor(proposals_feat.device)

                if proto_feats is not None and len(proto_ids) > 0:
                    oq_norm = F.normalize(proposals_feat_pre, dim=-1)
                    pr_norm = F.normalize(proto_feats, dim=-1)
                    s_all = torch.clamp(oq_norm @ pr_norm.T, min=0.0)

                    proto_id_to_cols = {}
                    for col, pid in enumerate(proto_ids):
                        proto_id_to_cols.setdefault(int(pid), []).append(col)

                    for j, tid in enumerate(track_obj_ids.tolist()):
                        tid = int(tid)
                        if tid >= 0 and tid in proto_id_to_cols:
                            cols = proto_id_to_cols[tid]
                            track_sim = s_all[:, cols].max(dim=1).values
                            staleness = self.proto_bank.get_staleness(tid, max_gap=10)
                            s_proto_aligned[:, j] = track_sim * staleness

            if self.use_maa and self.motion_lambda > 0:
                s_motion = self.proto_bank.get_motion_similarity(
                    proposal_instances_pre.pred_boxes,  # (N, 4) cx cy w h
                    track_query_instances.obj_ids,       # (M,)
                    iou_type="giou",
                )

            lambda_app = self.proto_lambda if (self.use_mpmb and self.use_proto_fusion) else 0.0
            lambda_mot = self.motion_lambda if self.use_maa else 0.0
            if self.fusion_mode == "residual":
                proto_bonus = (s_proto_aligned - s_temporal).clamp(min=0.0)
                motion_bonus = (s_motion - s_temporal).clamp(min=0.0)
                if self.proto_fusion_thresh > 0:
                    proto_bonus = proto_bonus * (s_proto_aligned >= self.proto_fusion_thresh).to(proto_bonus.dtype)
                if self.motion_fusion_thresh > 0:
                    motion_bonus = motion_bonus * (s_motion >= self.motion_fusion_thresh).to(motion_bonus.dtype)
                s_final = (s_temporal
                           + lambda_app * proto_bonus
                           + lambda_mot * motion_bonus).clamp(0.0, 1.0)
            else:
                lambda_temp = max(0.0, 1.0 - lambda_app - lambda_mot)
                total = max(lambda_temp + lambda_app + lambda_mot, 1e-6)
                lambda_temp = lambda_temp / total
                lambda_app = lambda_app / total
                lambda_mot = lambda_mot / total
                s_final = (lambda_temp * s_temporal
                        + lambda_app * s_proto_aligned
                        + lambda_mot * s_motion)

            track_instances = self.track_base.update(track_instances, s_final)

            orig_order = torch.cat([
                torch.where(high_score_mask)[0],
                torch.where(~high_score_mask)[0]
            ])
            proposals_feat_pre_reordered = proposals_feat_pre[orig_order]

            proposal_instances_post = track_instances[:num_proposals]
            matched_mask = proposal_instances_post.obj_ids >= 0
            if matched_mask.any():
                matched_ids   = proposal_instances_post.obj_ids[matched_mask]
                matched_feats = proposals_feat_pre_reordered[matched_mask]

                # [MODIFY 2] 原来用 s_final[matched_mask].max(dim=1).values，
                # 取的是每个 proposal 对【所有轨迹】的最大相似度，而不是它实际
                # 匹配那条轨迹的相似度，导致置信度虚高，错误特征被高置信度写入
                # 原型库，污染后续帧的匹配。
                #
                # 修改为：逐个 proposal 找到它匹配的轨迹在 s_final 中对应的列，
                # 精确取出该列的相似度分数作为置信度。
                # 对于新出现的轨迹（无历史轨迹可查），改用检测置信度初始化。
                matched_prop_indices = torch.where(matched_mask)[0]  # 重排序后的下标
                matched_scores_list = []

                for reordered_idx, tid in zip(
                    matched_prop_indices.tolist(),
                    matched_ids.tolist()
                ):
                    # orig_order[reordered_idx]：把重排后下标还原为 s_final 的行号
                    # （s_final 的行对应原始 proposal 顺序）
                    orig_idx = orig_order[reordered_idx].item()
                    tid = int(tid)

                    if tid in track_ids_before_list and s_final.shape[1] > 0:
                        # 已有轨迹：在 track_ids_before_list 中找到对应列，
                        # 取该 proposal 与其真实匹配轨迹之间的精确相似度
                        col = track_ids_before_list.index(tid)
                        score = float(s_final[orig_idx, col].item()) * \
                                float(proposal_instances_post.det_scores[reordered_idx].item())
                        score = max(0.0, min(1.0, score))
                    else:
                        # 新轨迹：原型库中没有历史记录，
                        # 用检测置信度作为初始化分数，语义上更合理
                        score = float(
                            proposal_instances_post.det_scores[reordered_idx].item()
                        )
                        score = max(0.0, min(1.0, score))

                    matched_scores_list.append(score)

                matched_scores = torch.tensor(
                    matched_scores_list, dtype=torch.float32, device=s_final.device
                )
                
                matched_boxes = proposal_instances_post.pred_boxes[matched_mask]

                if self.use_mpmb:
                    self.proto_bank.update_with_confidence(
                        track_ids=matched_ids,
                        features=matched_feats,
                        scores=matched_scores,
                        boxes=matched_boxes if self.use_maa else None,
                        warmup_frames=5,
                        track_ages=self._track_ages,
                    )
                elif self.use_maa:
                    self.proto_bank.update_motion(matched_ids, matched_boxes)

                if self.use_mpmb or self.use_maa:
                    for tid in matched_ids.tolist():
                        self._track_ages[int(tid)] = self._track_ages.get(int(tid), 0) + 1

            track_instances.gt_ids = track_instances.obj_ids.clone()

        tmp = {}
        tmp['track_instances'] = track_instances
        out_track_instances, num_active_proposals, active_idxes = self.track_embed(tmp, num_proposals)
        frame_res['track_instances'] = out_track_instances
        frame_res['active_idxes'] = active_idxes

        # 推进 proto_bank 内部帧计数，供 get_staleness 计算 gap 使用
        # 必须在 update_with_confidence 之后、下一帧 get_staleness 之前调用
        if self.use_mpmb or self.use_maa:
            self.proto_bank.step_frame()

        return frame_res, num_active_proposals

    @torch.no_grad()
    def inference_single_image(self, img, ori_img_size, num_proposals, track_instances=None,
                                proposals=None, is_last=False):
        if not isinstance(img, NestedTensor):
            img = nested_tensor_from_tensor_list(img)
        if track_instances is None:
            track_instances = self._generate_empty_tracks(proposals)
        else:
            track_instances = Instances.cat([
                self._generate_empty_tracks(proposals),
                track_instances])

        res = self._forward_single_image(img, track_instances=track_instances, num_proposals=num_proposals)
        res, num_active_proposals = self._post_process_single_image(res, track_instances, num_proposals, is_last)

        track_instances = res['track_instances']
        track_instances = self.post_process(track_instances, ori_img_size)
        ret = {'track_instances': track_instances, 'num_active_proposals': num_active_proposals, 'res': res}
        if 'ref_pts' in res:
            ref_pts = res['ref_pts']
            img_h, img_w = ori_img_size
            scale_fct = torch.Tensor([img_w, img_h]).to(ref_pts)
            ref_pts = ref_pts * scale_fct[None]
            ret['ref_pts'] = ref_pts
        return ret

    def forward(self, data: dict):
        self.num_clip += 1
        if self.training:
            self.criterion.initialize_for_single_clip(data['gt_instances'])

        self.proto_bank.reset()
        self._track_ages.clear()

        frames = data['imgs']
        outputs = {'pred_boxes': []}
        track_instances = None
        keys = list(self._generate_empty_tracks()._fields.keys())

        for frame_index, (frame, gt, proposals, ori_img) in enumerate(
                zip(frames, data['gt_instances'], data['proposals'], data['ori_imgs'])):
            frame.requires_grad = False
            is_last = frame_index == len(frames) - 1
            num_proposals = len(proposals) if proposals is not None else 0
            gtboxes = None

            if track_instances is None:
                track_instances = self._generate_empty_tracks(proposals)
            else:
                track_instances = Instances.cat([
                    self._generate_empty_tracks(proposals),
                    track_instances])

            if self.use_checkpoint and frame_index < len(frames) - 1:
                def fn(frame, gtboxes, num_proposals, *args):
                    frame = nested_tensor_from_tensor_list([frame])
                    tmp = Instances((1, 1), **dict(zip(keys, args)))
                    frame_res = self._forward_single_image(frame, tmp, num_proposals, gtboxes)

                    _EMPTY = torch.empty(0, device=frame_res['pred_boxes'].device)
                    pc_cos   = frame_res['pc_weights_cos'] if frame_res['pc_weights_cos'] is not None else _EMPTY
                    pc_mm    = frame_res['pc_weights_mm']  if frame_res['pc_weights_mm']  is not None else _EMPTY
                    hs_pre_p = frame_res['hs_pre_proto']   if frame_res.get('hs_pre_proto') is not None else _EMPTY

                    return (
                        frame_res['pred_boxes'],     # 0
                        frame_res['hs'],             # 1
                        hs_pre_p,                    # 2
                        frame_res['pt_weights_cos'], # 3
                        frame_res['pp_weights_cos'], # 4
                        frame_res['pt_weights_mm'],  # 5
                        frame_res['pp_weights_mm'],  # 6
                        pc_cos,                      # 7
                        pc_mm,                       # 8
                        *[aux['pred_boxes']     for aux in frame_res['aux_outputs']],  # 9..13
                        *[aux['pt_weights_cos'] for aux in frame_res['aux_outputs']],  # 14..18
                        *[aux['pp_weights_cos'] for aux in frame_res['aux_outputs']],  # 19..23
                        *[aux['pt_weights_mm']  for aux in frame_res['aux_outputs']],  # 24..28
                        *[aux['pp_weights_mm']  for aux in frame_res['aux_outputs']],  # 29..33
                    )

                num_proposals_t = torch.tensor(num_proposals, dtype=torch.long, device=frame.device)
                args = [frame, gtboxes, num_proposals_t] + [track_instances.get(k) for k in keys]
                params = tuple((p for p in self.parameters() if p.requires_grad))
                tmp = checkpoint.CheckpointFunction.apply(fn, len(args), *args, *params)

                hs_pre_proto_raw = tmp[2]
                pc_cos_raw       = tmp[7]
                pc_mm_raw        = tmp[8]
                frame_res = {
                    'pred_boxes':     tmp[0],
                    'hs':             tmp[1],
                    'hs_pre_proto':   hs_pre_proto_raw if hs_pre_proto_raw.numel() > 0 else None,
                    'pt_weights_cos': tmp[3],
                    'pp_weights_cos': tmp[4],
                    'pt_weights_mm':  tmp[5],
                    'pp_weights_mm':  tmp[6],
                    'pc_weights_cos': pc_cos_raw if pc_cos_raw.numel() > 0 else None,
                    'pc_weights_mm':  pc_mm_raw  if pc_mm_raw.numel()  > 0 else None,
                    'aux_outputs': [{
                        'pred_boxes':     tmp[9  + i],
                        'pt_weights_cos': tmp[9 + 5  + i],
                        'pp_weights_cos': tmp[9 + 10 + i],
                        'pt_weights_mm':  tmp[9 + 15 + i],
                        'pp_weights_mm':  tmp[9 + 20 + i],
                    } for i in range(5)],
                }
            else:
                frame = nested_tensor_from_tensor_list([frame])
                frame_res = self._forward_single_image(frame, track_instances, num_proposals, gtboxes)

            frame_res, _ = self._post_process_single_image(
                frame_res, track_instances, int(num_proposals), is_last)

            track_instances = frame_res['track_instances']
            outputs['pred_boxes'].append(frame_res['pred_boxes'])

        if not self.training:
            outputs['track_instances'] = track_instances
        else:
            outputs['losses_dict'] = self.criterion.losses_dict
        return outputs


def build(args):
    num_classes = 1
    device = torch.device(args.device)

    backbone = build_backbone(args)
    transformer = build_deforamble_transformer(args)
    d_model = transformer.d_model
    hidden_dim = args.dim_feedforward
    query_updating_layer = build_query_updating_layer(args)

    num_frames_per_batch = max(args.sampler_lengths)
    weight_dict = {}
    for i in range(num_frames_per_batch):
        weight_dict.update({
            'frame_{}_loss_bbox'.format(i): args.bbox_loss_coef,
            'frame_{}_loss_giou'.format(i): args.giou_loss_coef,
            'frame_{}_loss_pt_weight'.format(i): args.pt_weight_loss_coef,
            'frame_{}_loss_pp_weight'.format(i): args.pp_weight_loss_coef,
        })

    if args.aux_loss:
        for i in range(num_frames_per_batch):
            for j in range(args.dec_layers - 1):
                weight_dict.update({
                    'frame_{}_aux{}_loss_bbox'.format(i, j): args.bbox_loss_coef,
                    'frame_{}_aux{}_loss_giou'.format(i, j): args.giou_loss_coef,
                    'frame_{}_aux{}_loss_pt_weight'.format(i, j): args.pt_weight_loss_coef,
                    'frame_{}_aux{}_loss_pp_weight'.format(i, j): args.pp_weight_loss_coef,
                })
            for j in range(args.dec_layers):
                weight_dict.update({
                    'frame_{}_ps{}_loss_bbox'.format(i, j): args.bbox_loss_coef,
                    'frame_{}_ps{}_loss_giou'.format(i, j): args.giou_loss_coef,
                    'frame_{}_ps{}_loss_pt_weight'.format(i, j): args.pt_weight_loss_coef,
                    'frame_{}_ps{}_loss_pp_weight'.format(i, j): args.pp_weight_loss_coef,
                })

    weight_dict.update({'weight_loss_cross_clip': args.cross_clip_weight_loss_coef})

    losses = ['pt_weights', 'pp_weights']
    if args.with_box_refine:
        losses += ['boxes']

    criterion = ClipMatcher(
        num_classes,
        matcher=None,
        weight_dict=weight_dict,
        losses=losses,
        match_thresh=args.train_match_thresh,
        progressive_alpha=getattr(args, 'progressive_alpha', 0.8),
    )
    criterion.to(device)
    postprocessors = {}

    model = ProMoTrack(
        backbone=backbone,
        transformer=transformer,
        track_embed=query_updating_layer,
        num_feature_levels=args.num_feature_levels,
        num_classes=num_classes,
        aux_loss=args.aux_loss,
        criterion=criterion,
        with_box_refine=args.with_box_refine,
        two_stage=args.two_stage,
        use_checkpoint=args.use_checkpoint,
        proto_alpha=getattr(args, 'proto_alpha', 0.9),
        proto_lambda=getattr(args, 'proto_lambda', 0.3),
        proto_num_prototypes=getattr(args, 'proto_num_prototypes', 4),
        proto_novelty_thresh=getattr(args, 'proto_novelty_thresh', 0.6),
        proto_warm_alpha_min=getattr(args, 'proto_warm_alpha_min', 0.3),
        proto_motion_alpha=getattr(args, 'proto_motion_alpha', 0.7),   # 新增
        motion_lambda=getattr(args, 'motion_lambda', 0.1),
        fusion_mode=getattr(args, 'fusion_mode', 'weighted'),
        proto_fusion_thresh=getattr(args, 'proto_fusion_thresh', 0.0),
        motion_fusion_thresh=getattr(args, 'motion_fusion_thresh', 0.0),
        use_mpmb=getattr(args, 'use_mpmb', True),
        use_maa=getattr(args, 'use_maa', True),
        use_proto_attention=getattr(args, 'use_proto_attention', True),
        use_proto_loss=getattr(args, 'use_proto_loss', True),
        use_proto_fusion=getattr(args, 'use_proto_fusion', True),
    )
    return model, criterion, postprocessors