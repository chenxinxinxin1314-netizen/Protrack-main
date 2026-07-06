# ProtoTrack: Prototype Memory-Augmented Tracking via Global Trajectory Association
[![arXiv](https://img.shields.io/badge/arXiv-2409.09293-red.svg)](https://arxiv.org/abs/2409.09293)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/associate-everything-detected-facilitating/multi-object-tracking-on-tao)](https://paperswithcode.com/sota/multi-object-tracking-on-tao?p=associate-everything-detected-facilitating)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/associate-everything-detected-facilitating/multi-object-tracking-on-sportsmot)](https://paperswithcode.com/sota/multi-object-tracking-on-sportsmot?p=associate-everything-detected-facilitating)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/associate-everything-detected-facilitating/multi-object-tracking-on-dancetrack)](https://paperswithcode.com/sota/multi-object-tracking-on-dancetrack?p=associate-everything-detected-facilitating)

This repository is an official implementation of the paper [Protrack: Facilitating Tracking-by-Detection to the Unknown](https://arxiv.org/abs/2409.09293).

This repository is still under development, and feel free to raise any issues at any time.

## Abstract
Multi-object tracking (MOT) emerges as a pivotal and highly promising branch in the field of computer vision. Classical closed-vocabulary MOT (CV-MOT) methods aim to track objects of predefined categories. Recently, some open-vocabulary MOT (OV-MOT) methods have successfully addressed the problem of tracking unknown categories. However, we found that the CV-MOT and OV-MOT methods each struggle to excel in the tasks of the other. In this paper, we present a unified framework, Protrack, that simultaneously tackles CV-MOT and OV-MOT by integrating with any off-the-shelf detector and supports unknown categories. Different from existing tracking-by-detection MOT methods, Protrack gets rid of prior knowledge (e.g. motion cues) and relies solely on highly robust feature learning to handle complex trajectories in OV-MOT tasks while keeping excellent performance in CV-MOT tasks. Specifically, we model the association task as a similarity decoding problem and propose a sim-decoder with an association-centric learning mechanism. The sim-decoder calculates similarities in three aspects: spatial, temporal, and cross-clip. Subsequently, association-centric learning leverages these threefold similarities to ensure that the extracted features are appropriate for continuous tracking and robust enough to generalize to unknown categories. Compared with existing powerful OV-MOT and CV-MOT methods, Protrack achieves superior performance on TAO, SportsMOT, and DanceTrack without any prior knowledge.


### Requirements
* Install pytorch using conda (optional), PyTorch>=1.5.1, torchvision>=0.6.1
```bash
conda create -n protrack python=3.8
conda activate protrack
# pytorch installation please refer to https://pytorch.org/get-started/previous-versions/
# e.g. for cuda 11.3
conda install pytorch==1.10.1 torchvision==0.11.2 cudatoolkit=11.3 -c pytorch -c conda-forge
```
* Other Requirements
```bash
pip install -r requirements.txt
```
* Build MultiScaleDeformableAttention
```bash
cd <AED_HOME>
cd ./models/ops
sh ./make.sh
```
## Dataset preparation
### SportsMOT Dataset
Pleases download SportsMOT from [SportsMOT](https://github.com/MCG-NJU/SportsMOT).
### DanceTrack Dataset
Pleases download DanceTrack from [DanceTrack](https://github.com/DanceTrack/DanceTrack).

**When the downloads are complete, the folder structure should follow:**
```
├── configs
│   ├── dancetrack.args
│   ├── sportsmot.args
│   └── tao.args
├── data
│   ├── DanceTrack
│   │   ├── dancetrack_url.xlsx
│   │   ├── test
│   │   │   ├── dancetrack0003
│   │   │   └── ...
│   │   ├── train
│   │   │   ├── dancetrack0001
│   │   │   └── ...
│   │   └── val
│   │       ├── dancetrack0004
│   │       └── ...
│   ├── detections
│   │   ├── TAO_Co-DETR_test.json
│   │   └── ...
│   ├── SportsMOT
│   │   ├── dataset
│   │   │   ├── annotations
│   │   │   ├── test
│   │   │   ├── train
│   │   │   └── val
│   │   └── splits_txt
│   │       ├── basketball.txt
│   │       ├── football.txt
│   │       ├── test.txt
│   │       ├── train.txt
│   │       ├── val.txt
│   │       └── volleyball.txt
└──...
   
