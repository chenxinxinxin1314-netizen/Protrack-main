# ProMoTrack: Prototype Memory-Augmented Tracking via Global Trajectory Association

[![arXiv](https://img.shields.io/badge/arXiv-2409.09293-red.svg)](https://arxiv.org/abs/2409.09293)

This repository contains the implementation of **ProMoTrack**, a query-based multi-object tracking framework with prototype memory and motion-aware association for robust global trajectory association.

## Abstract

Multi-object tracking (MOT) hinges on robust data association, yet the cues available to prevailing methods are drawn from short-lived signals and a single similarity channel. Temporal evidence is typically confined to the preceding frame or to a continuously overwritten query state, so that the appearance information a track accumulates across its lifetime is left unused. Association scores, computed from appearance or motion in isolation, then lose discriminative power precisely where it is most needed: visually alike targets render appearance similarity uninformative, fragmenting trajectories and inducing identity switches, whereas fast and irregular movement breaks the continuity that motion priors presuppose. What association requires instead is an explicit per-track memory outliving single-frame matching, together with a mechanism for fusing complementary cues. Motivated by this, we propose ProMoTrack, a query-based tracking framework built upon a sim-decoder backbone. A Multi-Prototype Memory Bank encodes each identity as a compact set of online-updated appearance prototypes supervised by a progressively weighted cross-clip loss, while a Motion-Aware Association branch supplies a complementary geometry-based similarity. Combined with the temporal channel, these cues enable global trajectory association, whereby each assignment is informed by identity evidence accumulated over a trajectory's observed lifetime rather than by the preceding frame alone. Tracking proceeds online, requiring neither future frames nor offline sequence-level optimization. On DanceTrack and SportsMOT, where uniform appearance and nonlinear motion undermine single-cue association, consistent gains over strong baselines are obtained. 
## Highlights

- Multi-Prototype Memory Bank for online identity-level appearance memory.
- Progressive cross-clip supervision for long-range association learning.
- Motion-aware association branch for complementary geometric matching.
- Training, inference, evaluation, and visualization support for SportsMOT and DanceTrack.

## Requirements

```bash
conda create -n promotrack python=3.8
conda activate promotrack

# Install PyTorch according to your CUDA version.
# Example for CUDA 11.3:
conda install pytorch==1.10.1 torchvision==0.11.2 cudatoolkit=11.3 -c pytorch -c conda-forge

pip install -r requirements.txt
```

Build MultiScaleDeformableAttention:

```bash
cd <ProMoTrack_HOME>/models/ops
sh ./make.sh
```

## Dataset Preparation

Download the datasets from their official repositories:

- [SportsMOT](https://github.com/MCG-NJU/SportsMOT)
- [DanceTrack](https://github.com/DanceTrack/DanceTrack)

The expected structure is:

```text
<ProMoTrack_HOME>
├── configs
│   ├── dancetrack.args
│   ├── sportsmot.args
│   └── tao.args
├── data
│   ├── DanceTrack
│   │   ├── train
│   │   ├── val
│   │   └── test
│   ├── SportsMOT
│   │   ├── dataset
│   │   │   ├── train
│   │   │   ├── val
│   │   │   └── test
│   │   └── splits_txt
│   └── detections
└── pretrained
```

## Training

Download the COCO-pretrained Deformable DETR weight with iterative box refinement and place it under `pretrained/`. Make sure the absolute paths in the config files are correct, especially `--pretrained`, `--mot_path`, `--train_det_path`, and `--val_det_path`.

```bash
cd <ProMoTrack_HOME>

# SportsMOT
bash tools/train_sportsmot.sh configs/sportsmot.args 0

# DanceTrack
bash tools/train_dancetrack.sh configs/dancetrack.args 1
```

Training outputs are saved under `exps/[dataset_name]/run*`.

## Inference

```bash
cd <ProMoTrack_HOME>

# SportsMOT
bash tools/inference_sportsmot.sh <checkpoint_path> configs/sportsmot.args val 0
bash tools/inference_sportsmot.sh <checkpoint_path> configs/sportsmot.args test 0

# DanceTrack
bash tools/inference_dancetrack.sh <checkpoint_path> configs/dancetrack.args val 1
bash tools/inference_dancetrack.sh <checkpoint_path> configs/dancetrack.args test 1
```

Inference outputs are saved under `exps/[dataset_name]_infer_results/infer*`.

## Evaluation

Validation-set evaluation uses TrackEval-style scripts:

```bash
cd <ProMoTrack_HOME>

bash tools/eval_sportsmot.sh \
  ./data/SportsMOT/dataset/val \
  ./data/SportsMOT/splits_txt/val.txt \
  exps/sportsmot_infer_results/<infer_dir>/result_txt \
  exps/sportsmot_infer_results/<infer_dir>

bash tools/eval_dancetrack.sh \
  ./data/DanceTrack/val \
  ./data/DanceTrack/val_seqmap.txt \
  exps/dancetrack_infer_results/<infer_dir>/result_txt \
  exps/dancetrack_infer_results/<infer_dir>
```

## Test Submission

Compress the generated tracking result text files before uploading to the official evaluation server:

```bash
cd <ProMoTrack_HOME>/exps/sportsmot_infer_results/<infer_test_dir>/result_txt
zip -r sportsmot_test_submit.zip *.txt

cd <ProMoTrack_HOME>/exps/dancetrack_infer_results/<infer_test_dir>/result_txt
zip -r dancetrack_test_submit.zip *.txt
```

## Visualization

Use `tools/visualize_tracking_results.py` to generate qualitative tracking figures with detection boxes and identity labels:

```bash
cd <ProMoTrack_HOME>
python tools/visualize_tracking_results.py --dataset sportsmot --result_txt <result_txt_dir> --output_dir <output_dir>
python tools/visualize_tracking_results.py --dataset dancetrack --result_txt <result_txt_dir> --output_dir <output_dir>
```

## Acknowledgements

This codebase builds on [MOTRv2](https://github.com/megvii-research/MOTRv2) and related tracking-by-detection projects. We sincerely thank the authors of MOTRv2, Deformable DETR, SportsMOT, DanceTrack, GroundingDINO, and TrackEval for their open-source contributions.
