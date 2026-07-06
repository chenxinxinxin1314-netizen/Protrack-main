#!/usr/bin/env python3
"""
将 10 列的 gt.txt 转换为标准 9 列格式
删除最后一列（-1）
"""

import os
from pathlib import Path

def convert_gt_file(gt_path):
    """转换单个 gt.txt 文件"""
    lines = []
    converted = 0
    
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 10:
                # 只保留前9列
                new_line = ','.join(parts[:9])
                lines.append(new_line + '\n')
                converted += 1
            elif len(parts) == 9:
                # 已经是9列了
                lines.append(line)
            else:
                print(f"  ⚠️  异常行（{len(parts)}列）: {line.strip()}")
                lines.append(line)
    
    # 写回文件
    with open(gt_path, 'w') as f:
        f.writelines(lines)
    
    return converted

def main():
    base_path = Path("/data1/cx/Protrack-main/data/SportsMOT/dataset")
    
    for split in ['train', 'val', 'test']:
        split_path = base_path / split
        if not split_path.exists():
            print(f"跳过 {split}（不存在）")
            continue
        
        print(f"\n{'='*60}")
        print(f"处理 {split} 集")
        print(f"{'='*60}")
        
        video_folders = sorted([d for d in split_path.iterdir() if d.is_dir()])
        total_converted = 0
        
        for video_folder in video_folders:
            gt_file = video_folder / "gt" / "gt.txt"
            
            if not gt_file.exists():
                print(f"  ⚠️  {video_folder.name}: 缺少 gt.txt")
                continue
            
            converted = convert_gt_file(gt_file)
            if converted > 0:
                print(f"  ✅ {video_folder.name}: 转换了 {converted} 行")
                total_converted += converted
        
        print(f"\n{split} 集总计转换: {total_converted} 行")
    
    print(f"\n{'='*60}")
    print("✅ 全部完成！")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
