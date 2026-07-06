#!/usr/bin/env python3
"""Draw MOT-format tracking or detection boxes on MOT-style datasets.

SportsMOT example:
  python tools/visualize_tracking_results.py \
    --dataset sportsmot --split val \
    --tracks baseline=exps/sportsmot_infer_results/infer14val/result_txt \
             method=exps/sportsmot_infer_results/infer1val/result_txt \
    --seqs v_00HRwkvvjtQ_c003 \
    --frames 1,100,200,300 \
    --out-dir exps/visualizations/sportsmot_val_compare

DanceTrack example:
  python tools/visualize_tracking_results.py \
    --dataset dancetrack --split val \
    --tracks baseline=exps/dancetrack_infer_results/infer1val/result_txt \
             method=exps/dancetrack_infer_results/infer2val/result_txt \
    --seqs dancetrack0001 \
    --num-frames 8 \
    --out-dir exps/visualizations/dancetrack_val_compare
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageFont


Track = Tuple[int, float, float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("sportsmot", "dancetrack"),
        default=None,
        help="Dataset preset. If set, --data-root can be omitted.",
    )
    parser.add_argument("--split", default="val", help="Dataset split used with --dataset, e.g. train, val, test.")
    parser.add_argument(
        "--data-root",
        default=None,
        help="MOT-style split root. Overrides --dataset/--split if provided.",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        required=True,
        help="One or more NAME=RESULT_TXT_DIR entries.",
    )
    parser.add_argument(
        "--seqs",
        nargs="+",
        default=None,
        help="Sequence names to visualize. If omitted, use sequences found in the first result dir.",
    )
    parser.add_argument(
        "--frames",
        default="",
        help="Comma-separated frames or ranges, e.g. 1,50,100-120. If empty, sample frames automatically.",
    )
    parser.add_argument("--num-frames", type=int, default=8, help="Auto-sampled frames per sequence.")
    parser.add_argument("--score-thresh", type=float, default=0.0)
    parser.add_argument("--max-tracks", type=int, default=80, help="Maximum boxes per frame.")
    parser.add_argument("--resize-width", type=int, default=960, help="Panel width before montage; 0 keeps original.")
    parser.add_argument("--line-width", type=int, default=4)
    parser.add_argument(
        "--mode",
        choices=("tracking", "detection"),
        default="tracking",
        help="tracking: colored boxes with ID labels; detection: uniform boxes with score labels.",
    )
    parser.add_argument("--hide-labels", action="store_true")
    parser.add_argument("--no-trim", action="store_true", help="Do not crop uniform outer borders from saved images.")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def default_data_root(dataset: Optional[str], split: str) -> Path:
    if dataset == "sportsmot":
        return Path("data/SportsMOT/dataset") / split
    if dataset == "dancetrack":
        return Path("data/DanceTrack") / split
    raise ValueError("Set either --data-root or --dataset.")


def parse_track_specs(specs: Iterable[str]) -> List[Tuple[str, Path]]:
    parsed = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--tracks entry must be NAME=DIR, got: {spec}")
        name, path = spec.split("=", 1)
        parsed.append((name, Path(path)))
    return parsed


def read_seqinfo(seq_dir: Path) -> Tuple[str, int]:
    cfg = configparser.ConfigParser()
    cfg.read(seq_dir / "seqinfo.ini")
    ext = cfg.get("Sequence", "imExt", fallback="")
    length = cfg.getint("Sequence", "seqLength", fallback=0)
    image_dir = seq_dir / "img1"
    if not ext:
        first_image = next(iter(sorted(image_dir.glob("*.*"))), None)
        ext = first_image.suffix if first_image else ".jpg"
    if length <= 0:
        length = len(list(image_dir.glob(f"*{ext}")))
    return ext, length


def parse_frames(frame_arg: str) -> List[int]:
    frames = []
    for part in frame_arg.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            frames.extend(range(int(start), int(end) + 1))
        else:
            frames.append(int(part))
    return sorted(set(frames))


def resolve_result_file(track_path: Path, seq: str) -> Path:
    if track_path.is_file():
        return track_path
    seq_file = track_path / f"{seq}.txt"
    if seq_file.exists():
        return seq_file
    gt_file = track_path / "gt.txt"
    if gt_file.exists():
        return gt_file
    return seq_file


def load_tracks(result_file: Path, score_thresh: float) -> Dict[int, List[Track]]:
    by_frame: Dict[int, List[Track]] = {}
    if not result_file.exists():
        return by_frame
    with result_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = [float(v) for v in parts[2:6]]
            score = float(parts[6])
            if score < score_thresh:
                continue
            by_frame.setdefault(frame, []).append((track_id, x, y, w, h, score))
    return by_frame


def infer_sequences(track_dir: Path, data_root: Path) -> List[str]:
    seqs = []
    ignored = {"pedestrian_summary", "pedestrian_detailed"}
    for result_file in sorted(track_dir.glob("*.txt")):
        if result_file.stem in ignored:
            continue
        seq = result_file.stem
        if (data_root / seq / "img1").exists():
            seqs.append(seq)
    return seqs


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    digest = hashlib.md5(str(track_id).encode("ascii")).digest()
    return 40 + digest[0] % 180, 40 + digest[1] % 180, 40 + digest[2] % 180


def font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ):
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_panel(
    image_path: Path,
    tracks: List[Track],
    title: str,
    line_width: int,
    max_tracks: int,
    resize_width: int,
    mode: str,
    hide_labels: bool,
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    if resize_width > 0 and image.width != resize_width:
        scale = resize_width / image.width
        image = image.resize((resize_width, int(round(image.height * scale))), Image.Resampling.LANCZOS)
    else:
        scale = 1.0

    draw = ImageDraw.Draw(image)
    title_font = font(max(20, image.width // 42))
    label_font = font(max(16, image.width // 58))

    title_pad = 10
    bbox = draw.textbbox((0, 0), title, font=title_font)
    draw.rectangle(
        (0, 0, bbox[2] - bbox[0] + title_pad * 2, bbox[3] - bbox[1] + title_pad * 2),
        fill=(0, 0, 0),
    )
    draw.text((title_pad, title_pad - 2), title, fill=(255, 255, 255), font=title_font)

    for track_id, x, y, w, h, score in tracks[:max_tracks]:
        x1, y1, x2, y2 = [v * scale for v in (x, y, x + w, y + h)]
        color = color_for_id(track_id) if mode == "tracking" else (220, 54, 54)
        for offset in range(line_width):
            draw.rectangle((x1 - offset, y1 - offset, x2 + offset, y2 + offset), outline=color)
        if not hide_labels:
            label = f"ID {track_id}" if mode == "tracking" else f"{score:.2f}"
            lb = draw.textbbox((0, 0), label, font=label_font)
            label_h = lb[3] - lb[1] + 6
            label_w = lb[2] - lb[0] + 8
            y_text = max(0, y1 - label_h)
            draw.rectangle((x1, y_text, x1 + label_w, y_text + label_h), fill=color)
            draw.text((x1 + 4, y_text + 2), label, fill=(255, 255, 255), font=label_font)
    return image


def make_montage(panels: List[Image.Image]) -> Image.Image:
    width = sum(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), panels[0].getpixel((0, 0)))
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    return canvas


def trim_uniform_border(image: Image.Image) -> Image.Image:
    bg = Image.new(image.mode, image.size, image.getpixel((0, 0)))
    diff = ImageChops.difference(image, bg)
    bbox = diff.getbbox()
    return image.crop(bbox) if bbox else image


def auto_frames(track_maps: List[Dict[int, List[Track]]], seq_len: int, num_frames: int) -> List[int]:
    candidate_frames = sorted(set().union(*(m.keys() for m in track_maps)))
    if not candidate_frames and seq_len > 0:
        candidate_frames = list(range(1, seq_len + 1))
    if len(candidate_frames) <= num_frames:
        return candidate_frames
    step = (len(candidate_frames) - 1) / max(1, num_frames - 1)
    return [candidate_frames[round(i * step)] for i in range(num_frames)]


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root) if args.data_root else default_data_root(args.dataset, args.split)
    out_dir = Path(args.out_dir)
    track_specs = parse_track_specs(args.tracks)
    seqs = args.seqs or infer_sequences(track_specs[0][1], data_root)
    requested_frames = parse_frames(args.frames)

    if not seqs:
        print("No sequences found. Pass --seqs explicitly or check --tracks/--data-root.", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for seq in seqs:
        seq_dir = data_root / seq
        if not (seq_dir / "img1").exists():
            print(f"Skip {seq}: missing image directory {seq_dir / 'img1'}", file=sys.stderr)
            continue
        ext, seq_len = read_seqinfo(seq_dir)
        image_dir = seq_dir / "img1"
        track_maps = [
            (name, load_tracks(resolve_result_file(path, seq), args.score_thresh))
            for name, path in track_specs
        ]
        frames = requested_frames or auto_frames([m for _name, m in track_maps], seq_len, args.num_frames)

        seq_out = out_dir / seq
        seq_out.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            image_path = image_dir / f"{frame:08d}{ext}"
            if not image_path.exists():
                image_path = image_dir / f"{frame:06d}{ext}"
            if not image_path.exists():
                print(f"Skip {seq} frame {frame}: missing image", file=sys.stderr)
                continue
            panels = []
            for name, track_map in track_maps:
                title = f"{name}  {seq}  frame {frame}"
                panels.append(
                    draw_panel(
                        image_path=image_path,
                        tracks=track_map.get(frame, []),
                        title=title,
                        line_width=args.line_width,
                        max_tracks=args.max_tracks,
                        resize_width=args.resize_width,
                        mode=args.mode,
                        hide_labels=args.hide_labels,
                    )
                )
            montage = make_montage(panels)
            if not args.no_trim:
                montage = trim_uniform_border(montage)
            montage.save(seq_out / f"{seq}_f{frame:06d}.jpg", quality=95)
            saved += 1

    print(f"Saved {saved} visualization images to: {out_dir}")


if __name__ == "__main__":
    main()
