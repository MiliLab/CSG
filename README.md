<div align="center">

# Compression, Selection, and Gating: Towards Efficient Medical Image De-annotation

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-b31b1b.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg)](#news)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c.svg)](#installation)
[![License](https://img.shields.io/badge/License-Research%20Only-green.svg)](#license)

**Tao Huang**<sup>1</sup>,
**Zhiwei Wang**<sup>1</sup>,
**Wentao Jiang**<sup>1</sup>,
**Zihan Wang**<sup>1</sup>,
**Haimei Zhao**<sup>2</sup>,
**Sihan Ma**<sup>3</sup>,
**Zengmao Wang**<sup>1</sup>,
**Jing Zhang**<sup>1\*</sup>

<sup>1</sup>School of Computer Science, Wuhan University &nbsp;&nbsp;
<sup>2</sup>School of Biomedical Engineering, The University of Sydney &nbsp;&nbsp;
<sup>3</sup>College of Computing and Data Science, Nanyang Technological University

<sup>\*</sup>Corresponding author: `jingzhang.cv@gmail.com`

</div>

---

## News & Release Status

- **[2026.12]** Our paper **CSG** has been accepted to **AAAI 2027**!
- **Release checklist:**
  - [ ] Core training & evaluation code (`src/`, `scripts/`, `tests/`)
  - [ ] Synthetic multimodal annotation generation pipeline (`annotation_generation/`)
  - [ ] Pretrained checkpoints (domain-adapted MAE encoder, RAE decoder, segmentation head, Channel Gate, sparse DDT)
  - [ ] arXiv extended version (main paper + supplementary material)

---

## Overview

Clinical annotations (e.g., caliper markers, measurement lines, and text overlays) in medical images obscure underlying anatomy and induce spurious shortcuts in downstream models. **CSG** (*Compression, Selection, and Gating*) is a redundancy-aware latent diffusion framework for high-resolution (`1024 × 1024`) multimodal medical image de-annotation that requires **no annotation mask at inference**:

- **Compression (C):** Projects high-dimensional domain-adapted MAE encoder tokens ($d = 768 \rightarrow d' = 384$) via an orthogonal linear projector to remove channel redundancy while preserving fine anatomical detail.
- **Selection (S):** Uses a lightweight latent segmentation head (augmented by the Channel Gate) to select only annotation-relevant target tokens $\mathcal{T}$ and a local context ring $\mathcal{C}$, avoiding full-grid denoising on clean background.
- **Gating (G):** Allocates channel-wise adaptive noise strength across selected tokens so the sparse Decoupled Diffusion Transformer (DDT) focuses restoration capacity on annotation-corrupted channels while preserving surrounding anatomy.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="CSG Framework Overview">
</p>

### Key Highlights

- **Strong restoration fidelity without inference masks:** Achieves **30.62 dB** PSNR<sub>ROI</sub> / **0.891** SSIM<sub>ROI</sub> / **0.101** LPIPS<sub>ROI</sub> on real clinical ultrasound, and leads across CT, MRI, and X-ray benchmarks.
- **Orders-of-magnitude compute savings on 1024px inputs:** Relative to the full-grid `Plain` baseline, CSG cuts per-step DDT compute by **98%** (`387.75 → 6.40 GFLOPs/step`), full 50-step trajectory FLOPs by **87%** (`21.41 → 2.69 TFLOPs`), and peak training memory by **47%** (`7.48 → 3.98 GB`).

---

## Installation

Our reference environment uses **Ubuntu 22.04**, **Python 3.11**, **PyTorch 2.8.0+cu128**, and **CUDA 12.8**.

```bash
git clone https://github.com/MiliLab/CSG.git
cd CSG

conda create -n csg python=3.11 -y
conda activate csg

# Install PyTorch (adjust CUDA index URL to match your driver)
pip install torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install -r requirements.txt
```

---

## Data Preparation

### 1. Real Clinical Ultrasound
The real clinical ultrasound benchmark (25,594 train / 400 val / 1,000 test paired scans with authentic in-device annotations across GE, Philips, Mindray, and Siemens scanners) consists of hospital clinical data and **cannot be publicly redistributed** due to patient privacy and institutional regulations.

### 2. Multimodal Synthetic Benchmark (CT, MRI, X-ray)
To support public reproducibility, we evaluate on public datasets with controlled synthetic clinical annotations (32,383 train / 6,258 val / 3,000 test pairs):

| Modality | Public Source Datasets |
| --- | --- |
| **CT** | [LiTS](https://competitions.codalab.org/competitions/17094), [CHAOS](https://chaos.grand-challenge.org/), [COVID-19-CT](https://zenodo.org/record/3757476) |
| **MRI** | [TotalSegmentator MRI](https://github.com/wasserth/TotalSegmentator) |
| **X-ray** | [SIIM-ACR Pneumothorax](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation) |

Synthetic annotation generation scripts will be provided under `annotation_generation/`.

### 3. Expected Directory Layout

Training and validation loaders expect paired `clean/` and `marked/` directories with matching filenames:

```text
/path/to/dataset/
├── train/
│   ├── clean/
│   │   ├── sample_0001.png
│   │   └── ...
│   └── marked/
│       ├── sample_0001.png
│       └── ...
└── val/
    ├── clean/
    └── marked/
```

---

## Training Pipeline

CSG follows a four-stage training pipeline orchestrated by `scripts/paper/run_paper_pipeline.sh`:

1. **Stage 1 — RAE Decoder & Latent Projector (`decoder`):** Fine-tunes the ViT-B RAE decoder and orthogonal projector ($d=768 \rightarrow d'=384$) on frozen domain-adapted MAE features (`50` epochs, `bf16`, lr `1e-4`).
2. **Stage 2 — Latent Segmentation Head (`seg`):** Trains the lightweight segmentation head on frozen encoder features to localize annotation tokens (`50` epochs, `fp16`, lr `2e-4`).
3. **Stage 3 — Channel Gate (`gate`):** Pretrains the per-channel adaptive noise gate under additive noise (`50` epochs, `fp16`, lr `2e-4`).
4. **Stage 4 — Sparse DDT Denoiser (`dit`):** Trains the sparse DDT denoiser (`ViT-B` encoder + wide DDT head) with `dit_channel_gate_ultrasound_sigma_t_context_gate.yaml` (`2` GPUs via `torchrun`, noise floor $g_{\min}=0$).

```bash
# Stage 1: RAE Decoder & Projector
bash scripts/paper/run_paper_pipeline.sh decoder \
    --train-data-roots /path/to/dataset/train \
    --val-clean /path/to/dataset/val/clean \
    --val-marked /path/to/dataset/val/marked \
    --mae-encoder-path /path/to/mae_encoder.pth \
    --output-dir outputs/decoder

# Stage 2: Latent Segmentation Head
bash scripts/paper/run_paper_pipeline.sh seg \
    --data-root /path/to/dataset/train \
    --val-clean /path/to/dataset/val/clean \
    --val-marked /path/to/dataset/val/marked \
    --encoder-pretrained-path /path/to/mae_encoder.pth \
    --output-dir outputs/seg

# Stage 3: Channel Gate
bash scripts/paper/run_paper_pipeline.sh gate \
    --train-data-roots /path/to/dataset/train \
    --val-clean /path/to/dataset/val/clean \
    --val-marked /path/to/dataset/val/marked \
    --encoder-pretrained-path /path/to/mae_encoder.pth \
    --seg-weight-path outputs/seg/seg_head_best.pt \
    --dit-projector-w-path outputs/decoder/projector_W_best.pt \
    --output-dir outputs/gate

# Stage 4: Sparse DDT Denoiser (2 GPUs)
bash scripts/paper/run_paper_pipeline.sh dit \
    --output-dir outputs/dit
```

Before launching Stage 4, update the data and checkpoint paths in `src/configs/model_cfg/dit_channel_gate_ultrasound_sigma_t_context_gate.yaml` (or pass them via CLI flags).

### Unit Tests

```bash
pytest tests/
```

---

## Pretrained Models & Inference

> **Coming soon:** Pretrained checkpoints and a standalone single-image / directory inference script will be released here upon publication.

---

## Main Results

### Real Clinical Ultrasound (Table 1)

| Method | PSNR<sub>ROI</sub> ↑ | SSIM<sub>ROI</sub> ↑ | LPIPS<sub>ROI</sub> ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AMIR | 18.10 | 0.427 | 0.585 | 36.62 | 0.983 | 0.032 |
| MI-GAN | 23.44 | 0.661 | 0.300 | 41.38 | 0.987 | 0.019 |
| pix2pix | 19.37 | 0.549 | 0.514 | 27.19 | 0.897 | 0.235 |
| SD1.5 | 20.47 | 0.695 | 0.207 | 29.11 | 0.902 | 0.056 |
| SD2 | 19.50 | 0.591 | 0.253 | 29.59 | 0.867 | 0.043 |
| TMIM | 25.51 | 0.649 | 0.214 | 39.56 | 0.989 | 0.016 |
| ViTEraser | 28.46 | 0.800 | 0.187 | 31.87 | 0.966 | 0.062 |
| **CSG (Ours)** | **30.62** | **0.891** | **0.101** | **44.75** | **0.989** | **0.013** |

*(Cross-modal results on CT, MRI, and X-ray are reported in the paper.)*

### Efficiency–Fidelity Trade-off & Computational Cost

<p align="center">
  <img src="assets/efficiency_tradeoff.png" width="65%" alt="Efficiency-Fidelity Trade-off on Clinical Ultrasound">
</p>

| Variant | DDT GFLOPs/step ↓ | Full Trajectory TFLOPs ↓ | Peak Memory (GB) ↓ | Throughput (img/s, BS=8) ↑ |
| --- | ---: | ---: | ---: | ---: |
| Plain | 387.754 | 21.413 | 7.484 | 2.275 |
| +C | 380.695 | 21.065 | 7.190 | 2.499 |
| +C+S | **4.224** | **2.598** | 4.022 | **7.276** |
| **+C+S+G (CSG)** | 6.398 | 2.687 | **3.978** | 6.692 |

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{huang2027csg,
  title     = {Compression, Selection, and Gating: Towards Efficient Medical Image De-annotation},
  author    = {Huang, Tao and Wang, Zhiwei and Jiang, Wentao and Wang, Zihan and Zhao, Haimei and Ma, Sihan and Wang, Zengmao and Zhang, Jing},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## Acknowledgements

This codebase builds upon [RAE](https://github.com/bytetriper/RAE) (MIT License), [RAEv2](https://github.com/nanovisionx/RAEv2) (CC BY-NC 4.0), [DDT](https://github.com/MCG-NJU/DDT), [MAE](https://github.com/facebookresearch/mae), and [DINOv3](https://github.com/facebookresearch/dinov3). We thank the authors for releasing their implementations and pretrained models.

---

## License

Unless otherwise noted, the original code in this repository is intended for academic research use. Please note that bundled third-party components retain their respective upstream licenses (including `third_party/RAE` under MIT and `third_party/RAEv2` under CC BY-NC 4.0).
