# ProtoTrack: Prototype Memory-Augmented Tracking via Global Trajectory Association
[![arXiv](https://img.shields.io/badge/arXiv-2409.09293-red.svg)](https://arxiv.org/abs/2409.09293)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/associate-everything-detected-facilitating/multi-object-tracking-on-tao)](https://paperswithcode.com/sota/multi-object-tracking-on-tao?p=associate-everything-detected-facilitating)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/associate-everything-detected-facilitating/multi-object-tracking-on-sportsmot)](https://paperswithcode.com/sota/multi-object-tracking-on-sportsmot?p=associate-everything-detected-facilitating)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/associate-everything-detected-facilitating/multi-object-tracking-on-dancetrack)](https://paperswithcode.com/sota/multi-object-tracking-on-dancetrack?p=associate-everything-detected-facilitating)


## Abstract
Multi-object tracking (MOT) hinges on robust data association, yet prevailing methods draw their association cues from short-lived signals and a single similarity channel. The temporal cue is typically taken from the immediately preceding frame or held in a continuously overwritten query state, so the appearance evidence that a track accumulates over its lifetime is left unused. The association score itself is usually derived from appearance or motion alone, whose discriminative power collapses precisely where it is most needed, as appearance similarity fails among visually similar targets, and motion priors falter under fast, irregular movement. Robust association instead calls for explicit per-track memory that outlives single-frame matching, together with a mechanism for fusing complementary cues. To this end, we propose ProtoTrack, a query-based tracking framework built on a sim-decoder backbone. A Multi-Prototype Memory Bank encodes each identity as a compact set of online-updated appearance prototypes supervised by a progressively weighted cross-clip loss, providing a stable basis for global trajectory association. A Motion-Aware Association branch contributes a geometry-based similarity fused with the temporal and appearance channels at inference. On DanceTrack and SportsMOT, where uniform appearance and fast non-linear motion render single-cue association unreliable, ProtoTrack delivers consistent gains over strong baselines.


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
cd <Protrack_HOME>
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
   
