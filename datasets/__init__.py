# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-research. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

# 移除TAO的直接导入，改为延迟导入（lazy import）
# from .tao_dataset import build as build_tao  # <-- 删除这行

from .dancetrack_dataset import build as build_dancetrack
from .sportsmot_dataset import build as build_sportsmot
from .mot17_dataset import build as build_mot17  


def build_dataset(image_set, args):
    if args.dataset_file == 'tao':
        # TAO使用延迟导入，只在需要时才导入
        try:
            from .tao_dataset import build as build_tao
            return build_tao(image_set, args)
        except ImportError as e:
            raise ImportError(
                f"TAO dataset requires 'tao' package. "
                f"Install it with: pip install git+https://github.com/TAO-Dataset/tao.git\n"
                f"Original error: {e}"
            )
    elif args.dataset_file == 'dancetrack':
        return build_dancetrack(image_set, args)
    elif args.dataset_file == 'sportsmot':
        return build_sportsmot(image_set, args)
    elif args.dataset_file == 'mot17':                   # ← 新增
        return build_mot17(image_set, args)              # ← 新增
    else:
        raise ValueError(f'dataset {args.dataset_file} not supported')