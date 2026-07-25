import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class PrototypeMemoryBank(nn.Module):

    def __init__(
        self,
        d_model: int = 256,
        alpha: float = 0.9,
        max_tracks: int = 500,
        num_prototypes: int = 4,
        novelty_thresh: float = 0.6,
        warm_alpha_min: float = 0.3,
        detach_features: bool = True,
        motion_alpha: float = 0.7,
    ):
        """
        Args:
            d_model         : 外观特征维度。
            alpha           : EMA 动量上界（低置信度更新时使用）。
            max_tracks      : 原型库最大轨迹容量。
            num_prototypes  : K，每条轨迹保留的外观原型槽数。K=1 退化为单 EMA。
            novelty_thresh  : 余弦相似度阈值，低于此值认为是新的外观模式，
                              分配新槽位而非合并到最近槽位。
            warm_alpha_min  : 年轻轨迹预热阶段的最小 alpha（适应更快）。
            detach_features : 是否对存入的特征 stop-gradient（默认 True）。
            motion_alpha    : 速度 EMA 平滑系数。越大历史速度权重越重，
                              取值建议 0.5~0.8。
                              0.7 表示: new_v = 0.7*old_v + 0.3*raw_v
        """
        super().__init__()
        self.d_model = d_model
        self.alpha = alpha
        self.max_tracks = max_tracks
        self.K = num_prototypes
        self.novelty_thresh = novelty_thresh
        self.warm_alpha_min = warm_alpha_min
        self.detach_features = detach_features
        self.motion_alpha = motion_alpha

        # ── 外观原型存储 ──────────────────────────────────────────────
        self.register_buffer(
            "_proto",
            torch.zeros(max_tracks, self.K, d_model),
            persistent=False,
        )
        self.register_buffer(
            "_slot_filled",
            torch.zeros(max_tracks, self.K, dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "_last_update",
            torch.full((max_tracks,), -(10 ** 9), dtype=torch.long),
            persistent=False,
        )

        # ── 运动状态存储: [cx, cy, w, h, vx, vy] ────────────────────
        self.register_buffer(
            "_motion_state",
            torch.zeros(max_tracks, 6),
            persistent=False,
        )
        self.register_buffer(
            "_motion_initialized",
            torch.zeros(max_tracks, dtype=torch.bool),
            persistent=False,
        )

        # id <-> row 映射（小 Python dict，只在分配/驱逐时访问）
        self._id2row: Dict[int, int] = {}
        self._row2id: Dict[int, int] = {}
        self._free_rows: List[int] = list(range(max_tracks - 1, -1, -1))
        self._current_frame: int = 0

    # ──────────────────────────────────────────────────────────────────
    # 生命周期 API
    # ──────────────────────────────────────────────────────────────────

    def reset(self):
        """在每条新视频序列开始时调用，清空所有状态。"""
        self._proto.zero_()
        self._slot_filled.zero_()
        self._last_update.fill_(-(10 ** 9))
        self._motion_state.zero_()
        self._motion_initialized.zero_()
        self._id2row.clear()
        self._row2id.clear()
        self._free_rows = list(range(self.max_tracks - 1, -1, -1))
        self._current_frame = 0

    def step_frame(self):
        """每帧处理完毕后调用，推进内部帧计数（用于新鲜度计算）。"""
        self._current_frame += 1

    # ──────────────────────────────────────────────────────────────────
    # 行分配 / 驱逐
    # ──────────────────────────────────────────────────────────────────

    def _evict_one(self):
        """驱逐 last_update 最旧的轨迹，释放一行。"""
        if not self._row2id:
            return
        occ_rows = list(self._row2id.keys())
        rows_t = torch.tensor(occ_rows, device=self._last_update.device)
        victim_local = int(torch.argmin(self._last_update[rows_t]).item())
        victim_row = occ_rows[victim_local]
        victim_id = self._row2id.pop(victim_row)
        self._id2row.pop(victim_id, None)
        self._slot_filled[victim_row] = False
        self._motion_initialized[victim_row] = False
        self._free_rows.append(victim_row)

    def _row_for(self, tid: int) -> int:
        """返回 tid 对应的存储行号，必要时分配（或驱逐后分配）。"""
        if tid in self._id2row:
            return self._id2row[tid]
        if not self._free_rows:
            self._evict_one()
        row = self._free_rows.pop()
        self._id2row[tid] = row
        self._row2id[row] = tid
        self._slot_filled[row] = False
        self._motion_initialized[row] = False
        return row

    # ──────────────────────────────────────────────────────────────────
    # 运动状态更新
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def update_motion(
        self,
        track_ids: torch.Tensor,
        boxes: torch.Tensor,
    ):
        """
        更新已匹配轨迹的运动状态（速度用 EMA 平滑）。

        Args:
            track_ids : (M,)  匹配到的轨迹 ID，负值忽略。
            boxes     : (M, 4) 对应的检测框，格式为 [cx, cy, w, h]，
                        坐标已归一化到 [0, 1]（与 ProMoTrack 内部坐标系一致）。

        速度更新规则:
            首次观测 → vx=vy=0（无历史可估）
            后续帧   → raw_v = 当前中心 - 上一帧中心
                        smooth_v = motion_alpha * old_v + (1-motion_alpha) * raw_v
        """
        if track_ids.numel() == 0:
            return

        device = self._motion_state.device
        boxes = boxes.to(device).float()
        ids_list = [int(t) for t in track_ids.tolist()]

        for i, tid in enumerate(ids_list):
            if tid < 0:
                continue
            row = self._row_for(tid)
            cx, cy, w, h = boxes[i].tolist()

            if self._motion_initialized[row]:
                old = self._motion_state[row]
                raw_vx = cx - old[0].item()
                raw_vy = cy - old[1].item()
                # EMA 平滑速度，抑制噪声帧引起的速度跳变
                svx = self.motion_alpha * old[4].item() \
                    + (1.0 - self.motion_alpha) * raw_vx
                svy = self.motion_alpha * old[5].item() \
                    + (1.0 - self.motion_alpha) * raw_vy
                self._motion_state[row] = torch.tensor(
                    [cx, cy, w, h, svx, svy],
                    device=device, dtype=torch.float32,
                )
            else:
                # 首次观测：零速初始化
                self._motion_state[row] = torch.tensor(
                    [cx, cy, w, h, 0.0, 0.0],
                    device=device, dtype=torch.float32,
                )
                self._motion_initialized[row] = True

    # ──────────────────────────────────────────────────────────────────
    # 运动预测
    # ──────────────────────────────────────────────────────────────────

    def predict_boxes(
        self, track_ids: List[int]
    ) -> Dict[int, torch.Tensor]:
        """
        使用匀速运动模型预测各轨迹下一帧的边界框。

        Args:
            track_ids : 需要预测的轨迹 ID 列表。

        Returns:
            dict {track_id: predicted_box}，predicted_box 形状 (4,)，
            格式 [cx, cy, w, h]。只包含已初始化运动状态的轨迹。
        """
        preds: Dict[int, torch.Tensor] = {}
        for tid in track_ids:
            tid = int(tid)
            if tid < 0 or tid not in self._id2row:
                continue
            row = self._id2row[tid]
            if not self._motion_initialized[row]:
                continue
            s = self._motion_state[row]
            pred_cx = s[0] + s[4]   # cx + vx
            pred_cy = s[1] + s[5]   # cy + vy
            pred_w  = s[2]
            pred_h  = s[3]
            preds[tid] = torch.stack([pred_cx, pred_cy, pred_w, pred_h])
        return preds

    # ──────────────────────────────────────────────────────────────────
    # 运动相似度矩阵
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_motion_similarity(
        self,
        proposals_boxes: torch.Tensor,
        track_obj_ids: torch.Tensor,
        iou_type: str = "giou",
    ) -> torch.Tensor:
        """
        计算 proposals 与各轨迹运动预测框之间的相似度矩阵。

        Args:
            proposals_boxes : (N, 4)  检测框，格式 [cx, cy, w, h]，归一化坐标。
            track_obj_ids   : (M,)    轨迹 obj_id（负值表示无效轨迹）。
            iou_type        : 'iou' 或 'giou'。推荐 'giou'，对预测框偏移
                              更敏感，尤其是快速运动场景。

        Returns:
            s_motion : (N, M) 运动相似度矩阵，值域 [0, 1]。
                       对于无运动记录或新轨迹，对应列全为 0。

        使用方式（在 promotrack.py 推理分支）:
            s_motion = self.proto_bank.get_motion_similarity(
                proposal_instances_pre.pred_boxes,   # (N, 4)
                track_query_instances.obj_ids,        # (M,)
            )
            s_final = (lambda_temp * s_temporal
                     + lambda_app  * s_proto_aligned
                     + lambda_mot  * s_motion)
        """
        N = proposals_boxes.shape[0]
        M = track_obj_ids.shape[0]
        device = proposals_boxes.device

        s_motion = torch.zeros(N, M, device=device)

        if N == 0 or M == 0:
            return s_motion

        track_ids_list = track_obj_ids.tolist()
        preds = self.predict_boxes(track_ids_list)

        if not preds:
            return s_motion

        # 转为 xyxy 格式便于 IoU 计算
        prop_xyxy = self._cxcywh_to_xyxy(proposals_boxes)   # (N, 4)

        for j, tid in enumerate(track_ids_list):
            tid = int(tid)
            if tid < 0 or tid not in preds:
                continue

            pred_box = preds[tid].to(device)                       # (4,)
            pred_xyxy = self._cxcywh_to_xyxy(pred_box.unsqueeze(0))  # (1, 4)
            pred_xyxy_exp = pred_xyxy.expand(N, -1)                # (N, 4)

            if iou_type == "giou":
                sim = self._giou(prop_xyxy, pred_xyxy_exp)        # (N,) in [-1,1]
                sim = (sim + 1.0) / 2.0                            # 映射到 [0, 1]
            else:
                sim = self._iou(prop_xyxy, pred_xyxy_exp)         # (N,) in [0, 1]

            # 新鲜度折扣：运动预测越陈旧，权重越低
            staleness = self.get_staleness(tid, max_gap=10)
            if staleness <= 0.0:
                continue
            s_motion[:, j] = sim.clamp(0.0, 1.0) * staleness

        return s_motion

    # ──────────────────────────────────────────────────────────────────
    # 外观原型更新（保留原逻辑，新增 boxes 可选参数）
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def update_with_confidence(
        self,
        track_ids: torch.Tensor,
        features: torch.Tensor,
        scores: torch.Tensor,
        boxes: Optional[torch.Tensor] = None,
        warmup_frames: int = 5,
        track_ages: Optional[Dict[int, int]] = None,
    ):
        """
        置信度和年龄感知的多原型 EMA 更新。

        Args:
            track_ids    : (M,)         匹配到的轨迹 ID，负值忽略。
            features     : (M, d_model) 对应的查询特征（hs_pre_proto）。
            scores       : (M,)         每条轨迹的匹配置信度，范围 [0, 1]。
            boxes        : (M, 4) 可选。若提供则同步更新运动状态，
                           格式 [cx, cy, w, h]，归一化坐标。
            warmup_frames: 年轻轨迹 alpha 预热所需帧数。
            track_ages   : 可选 dict {track_id: age_in_frames}。

        置信度 → alpha 映射:
            高置信度 → 小 alpha → 更信任新特征（快速更新）
            低置信度 → 大 alpha → 保守，更信任历史原型
        """
        if track_ids.numel() == 0:
            return

        # ── 同步更新运动状态（若提供边界框）────────────────────────
        if boxes is not None:
            self.update_motion(track_ids, boxes)

        # ── 外观原型更新（原逻辑保持不变）──────────────────────────
        device = self._proto.device
        feats = features.detach() if self.detach_features else features
        feats = feats.to(device)
        feats = F.normalize(feats, dim=-1)                       # (M, d)
        scores = scores.to(device).float()
        ids_list = [int(t) for t in track_ids.tolist()]

        keep, rows = [], []
        for i, tid in enumerate(ids_list):
            if tid < 0:
                continue
            keep.append(i)
            rows.append(self._row_for(tid))
        if not keep:
            return
        keep_t = torch.tensor(keep, device=device)
        rows_t = torch.tensor(rows, device=device)               # (M',)
        feats = feats.index_select(0, keep_t)                    # (M', d)
        scores = scores.index_select(0, keep_t)                  # (M',)
        ids_kept = [ids_list[i] for i in keep]

        # 置信度自适应 alpha
        ALPHA_MIN, ALPHA_MAX = 0.5, self.alpha
        alpha = ALPHA_MAX - (ALPHA_MAX - ALPHA_MIN) * scores     # (M',)

        # 年龄预热
        if track_ages is not None:
            ages = torch.tensor(
                [track_ages.get(tid, warmup_frames) for tid in ids_kept],
                device=device, dtype=torch.float32,
            )
            age_factor = (ages / max(warmup_frames, 1)).clamp(0.0, 1.0)
            warm = self.warm_alpha_min + (alpha - self.warm_alpha_min) * age_factor
            alpha = warm

        # 槽位选择
        filled = self._slot_filled[rows_t]                       # (M', K)
        slots = self._proto[rows_t]                              # (M', K, d)
        sims = torch.einsum("md,mkd->mk", feats, slots)          # (M', K)
        sims = sims.masked_fill(~filled, float("-inf"))

        any_filled = filled.any(dim=1)                           # (M',)
        nearest_sim, nearest_idx = sims.max(dim=1)               # (M',)
        has_empty = (~filled).any(dim=1)                         # (M',)
        first_empty = torch.argmax((~filled).to(torch.uint8), dim=1)  # (M',)

        is_novel = (~any_filled) | (nearest_sim < self.novelty_thresh)
        use_empty = has_empty & is_novel                         # (M',)
        chosen = torch.where(use_empty, first_empty, nearest_idx)  # (M',)

        # EMA 更新并 L2 归一化
        gathered = slots.gather(
            1, chosen.view(-1, 1, 1).expand(-1, 1, self.d_model)
        ).squeeze(1)                                             # (M', d)
        ema = F.normalize(
            alpha.unsqueeze(1) * gathered + (1.0 - alpha).unsqueeze(1) * feats,
            dim=-1,
        )                                                        # (M', d)
        new_vec = torch.where(use_empty.unsqueeze(1), feats, ema)

        self._proto[rows_t, chosen] = new_vec
        self._slot_filled[rows_t, chosen] = True
        self._last_update[rows_t] = self._current_frame

    # ──────────────────────────────────────────────────────────────────
    # 原型库访问接口
    # ──────────────────────────────────────────────────────────────────

    def get_bank(
        self, apply_staleness: bool = True, max_gap: int = 10
    ) -> Tuple[Optional[torch.Tensor], List[int], Optional[torch.Tensor]]:
        """
        返回 (feats, ids, freshness)，供 sim-decoder 的原型 Cross-Attention 使用。

            feats     : (S, d_model)，S = 所有已填充槽位总数。
            ids       : List[int]，长度 S，每个槽位对应的 track id。
            freshness : (S,) in [0, 1]，或 None（apply_staleness=False 时）。

        建议用法：
            logits = logits + torch.log(freshness + 1e-6)   # additive bias
        """
        if not self._row2id:
            return None, [], None

        device = self._proto.device
        occ_rows = list(self._row2id.keys())
        rows_t = torch.tensor(occ_rows, device=device)
        fmask = self._slot_filled[rows_t]                        # (R, K)
        if not bool(fmask.any()):
            return None, [], None

        feats = self._proto[rows_t][fmask]                       # (S, d)
        counts = fmask.sum(dim=1)                                # (R,)
        ids = [
            self._row2id[r]
            for r, c in zip(occ_rows, counts.tolist())
            for _ in range(c)
        ]

        freshness = None
        if apply_staleness:
            gap = (self._current_frame - self._last_update[rows_t]).clamp(min=0)
            fresh_row = (1.0 - gap.float() / max_gap).clamp(0.0, 1.0)  # (R,)
            freshness = fresh_row.repeat_interleave(counts)      # (S,)
        return feats, ids, freshness

    def get_bank_tensor(self, device=None) -> Optional[torch.Tensor]:
        """向后兼容接口：只返回 (S, d) 特征张量。"""
        feats, _, _ = self.get_bank(apply_staleness=False)
        if feats is None:
            return None
        return feats if device is None else feats.to(device)

    def get_bank_ids(self) -> List[int]:
        """与 get_bank() / get_bank_tensor() 对齐的轨迹 ID 列表。"""
        _, ids, _ = self.get_bank(apply_staleness=False)
        return ids

    def get_staleness(self, track_id: int, max_gap: int = 10) -> float:
        """
        返回指定轨迹的新鲜度系数 [0, 1]。
            gap == 0       -> 1.0  （刚更新，完全信任）
            gap >= max_gap -> 0.0  （陈旧，几乎不贡献）
        """
        if track_id not in self._id2row:
            return 0.0
        row = self._id2row[track_id]
        last = int(self._last_update[row].item())
        if last < 0:
            return 0.0
        gap = self._current_frame - last
        return float(max(0.0, 1.0 - max(gap, 0) / max_gap))

    # ──────────────────────────────────────────────────────────────────
    # IoU / GIoU 工具函数
    # ──────────────────────────────────────────────────────────────────

    @staticmethod
    def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
        """[cx, cy, w, h] → [x1, y1, x2, y2]。支持 (..., 4) 任意前置维度。"""
        cx, cy, w, h = boxes.unbind(-1)
        return torch.stack(
            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1
        )

    @staticmethod
    def _iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """
        逐元素 IoU，输入为 xyxy 格式。
        boxes1, boxes2: (N, 4) → 返回 (N,) in [0, 1]。
        """
        x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1 + area2 - inter + 1e-6
        return inter / union

    @staticmethod
    def _giou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """
        逐元素 GIoU，输入为 xyxy 格式。
        boxes1, boxes2: (N, 4) → 返回 (N,) in [-1, 1]。
        GIoU 对框不重叠时比 IoU 更敏感，适合快速运动场景。
        """
        x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1 + area2 - inter + 1e-6
        iou = inter / union

        # 最小外接框
        enc_x1 = torch.min(boxes1[:, 0], boxes2[:, 0])
        enc_y1 = torch.min(boxes1[:, 1], boxes2[:, 1])
        enc_x2 = torch.max(boxes1[:, 2], boxes2[:, 2])
        enc_y2 = torch.max(boxes1[:, 3], boxes2[:, 3])
        enc_area = (enc_x2 - enc_x1).clamp(0) * (enc_y2 - enc_y1).clamp(0) + 1e-6

        return iou - (enc_area - union) / enc_area

    # ──────────────────────────────────────────────────────────────────
    # 工具
    # ──────────────────────────────────────────────────────────────────

    def num_tracks(self) -> int:
        return len(self._row2id)

    def __len__(self):
        return int(self._slot_filled.sum().item())

    def __repr__(self):
        return (
            f"PrototypeMemoryBank(d_model={self.d_model}, alpha={self.alpha}, "
            f"K={self.K}, max_tracks={self.max_tracks}, "
            f"motion_alpha={self.motion_alpha}, "
            f"tracks={self.num_tracks()}, slots={len(self)})"
        )