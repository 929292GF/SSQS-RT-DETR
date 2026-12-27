# SSQS-RT-DETR: Feature Enhancement and Scale-Wise Query Allocation in RT-DETR

Official implementation, training configurations, and public-dataset evaluation scripts accompanying the manuscript:

> **Investigating Feature Enhancement and Scale-Wise Query Allocation in RT-DETR for Cotton Apical-Bud Detection**  
> Fei Gao, Mingda Li, and Jian Zhang (School of Mechanical Engineering, Tongji University)

## Overview

This repository provides:
- **Scale-Stratified Query Selection (SSQS)** (`rtdetrv2_mods/src/zoo/rtdetr/rtdetrv2_decoder.py`): a parameter-free query selection rule that ranks encoder candidates independently within each feature level ($X_3, X_4, X_5$) and selects prescribed scale quotas $(K_3, K_4, K_5)$ summing to 300 initial matching queries, together with inference-time selection switching (`eval_query_select_method`) and per-level query-count logging for fixed-checkpoint and global-probe diagnostics.
- **Small Object Enhancement Pyramid (SOEP)** integration (`rtdetrv2_mods/src/zoo/rtdetr/soep_modules.py` and `hybrid_encoder.py`): high-resolution feature enhancement in the RT-DETR-R18 hybrid encoder.
- **Exact patch** (`patches/rtdetrv2_ssqs_soep.patch`) over the official [`lyuwenyu/RT-DETR`](https://github.com/lyuwenyu/RT-DETR) (`rtdetrv2_pytorch`) codebase.
- **Reproducible configurations** for all cotton apical-bud models (`configs/cotton/`) and the VisDrone2019-DET $2\times2$ cross-dataset experiments (`configs/visdrone/`).
- **Public VisDrone2019-DET scripts** (`scripts/visdrone/`): COCO-format conversion and official ignore-aware evaluation (`dropObjectsInIgr`, $\mathrm{IoA}\ge 0.50$, `maxDets=500`).

## Repository Structure

```text
SSQS-RT-DETR/
├── patches/
│   └── rtdetrv2_ssqs_soep.patch        # Unified git diff over official rtdetrv2_pytorch
├── rtdetrv2_mods/
│   └── src/                            # Drop-in modified/added RT-DETR source files
│       ├── zoo/rtdetr/
│       │   ├── soep_modules.py         # SOEP high-resolution enhancement modules
│       │   ├── hybrid_encoder.py       # HybridEncoder with optional SOEP branch
│       │   ├── rtdetrv2_decoder.py     # SSQS selection & Global Top-300 probe logging
│       │   └── rtdetrv2_criterion.py
│       ├── solver/                     # Training & evaluation solver hooks
│       └── data/                       # COCO dataset & transform utilities
├── configs/
│   ├── cotton/                         # Core 2x2, 5-point SSQS quotas, MixedQuery, RT-DETRv2
│   └── visdrone/                       # Complete 2x2 factorial on VisDrone2019-DET
├── scripts/
│   └── visdrone/
│       ├── prepare_visdrone_coco.py    # VisDrone-to-COCO conversion (retaining ignored regions)
│       └── eval_visdrone_official.py   # Official VisDrone ignore-aware evaluation
├── requirements.txt
└── README.md
```

## Setup

### 1. Environment
Experiments were conducted using Python 3.12, PyTorch 2.x (CUDA), and `pycocotools`. Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Integrate with Official `rtdetrv2_pytorch`
Clone the official [RT-DETR](https://github.com/lyuwenyu/RT-DETR) repository and copy the modified source files and configurations:
```bash
git clone https://github.com/lyuwenyu/RT-DETR.git
cp -r rtdetrv2_mods/src/* RT-DETR/rtdetrv2_pytorch/src/
cp -r configs/cotton RT-DETR/rtdetrv2_pytorch/configs/cotton_v2
cp -r configs/visdrone RT-DETR/rtdetrv2_pytorch/configs/visdrone
```

Download the official COCO-pretrained RT-DETR-R18 checkpoint (`rtdetr_r18vd_dec3_6x_coco_from_paddle.pth`) from the official RT-DETR release.

## Training & Evaluation Examples

Replace `<COTTON_DATASET_ROOT>` or `<VISDRONE_DATASET_ROOT>` in `include/*_dataset.yml` with your local dataset path.

### Cotton Apical-Bud Configurations (80 epochs, batch size 16, 640×640)
```bash
cd RT-DETR/rtdetrv2_pytorch

# RT-DETR-R18 baseline
python tools/train.py -c configs/cotton_v2/rtdetr_r18_baseline.yml \
  -t /path/to/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth --seed 0 --use-amp

# R18 + SOEP (Global Top-300)
python tools/train.py -c configs/cotton_v2/rtdetr_r18_soep.yml \
  -t /path/to/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth --seed 0 --use-amp

# R18 + SOEP + SSQS (210, 75, 15)
python tools/train.py -c configs/cotton_v2/rtdetr_r18_soep_ssqs_q210_75_15.yml \
  -t /path/to/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth --seed 0 --use-amp
```
All evaluated SSQS quotas (`100/100/100`, `150/90/60`, `195/90/15`, `210/75/15`, `240/45/15`), `rtdetr_r18_ssqs_q210_75_15.yml`, `rtdetr_r18_soep_mixed_query.yml`, and `rtdetrv2_r18_baseline.yml` are included under `configs/cotton/`.

### VisDrone2019-DET Cross-Dataset Evaluation (Official Ignore-Aware Protocol)
Download [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), convert annotations to COCO format while preserving ignored regions, train any of the four `configs/visdrone/vd_*.yml` configurations, and evaluate with the official ignore-aware protocol (`dropObjectsInIgr`, `maxDets=500`):
```bash
python scripts/visdrone/prepare_visdrone_coco.py \
  --visdrone-root ./VisDrone2019-DET --out-dir ./annotations/visdrone

python scripts/visdrone/eval_visdrone_official.py --help
```

## Data Availability

The proprietary cotton apical-bud field image dataset is not included in this repository due to institutional/proprietary restrictions and is available from the corresponding author upon reasonable request. All model implementations, configuration files, and public VisDrone2019-DET conversion and evaluation scripts are provided here to support independent verification.

## License

`rtdetrv2_mods/` builds upon [`lyuwenyu/RT-DETR`](https://github.com/lyuwenyu/RT-DETR) (Apache-2.0 License). All newly added modules and scripts in this repository are released under the Apache-2.0 License.
