# SPAD: Eliminating Context and Timestep Redundancy from Autoregressive Video Diffusion (ICLR 2027)

[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://refkxh.github.io/SPAD_Webpage/) [![Paper](https://img.shields.io/badge/Paper-ICLR%202027-b31b1b)](https://openreview.net/pdf?id=2b0M6Vi88P) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SPAD-yellow)](https://huggingface.co/refkxh/SPAD) [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Official implementation of **SPAD** (**S**tatic **P**runing and **A**daptive **D**enoising), accepted at ICLR 2027.

[**Xianghao Kong**](https://refkxh.github.io/)<sup>1</sup>, [Shengju Qian](https://thesouthfrog.com/)<sup>2</sup>, [Zhuoran Zhao](https://alicezrzhao.github.io/)<sup>1,3</sup>, [Songchun Zhang](https://franklinz233.github.io/)<sup>1</sup>, [Junchao Huang](https://junchao-cs.github.io/)<sup>4</sup>, [Songlin Yang](https://songlin1998.github.io/)<sup>1</sup>, [Xin Wang](https://scholar.google.com/citations?user=2Z1GJ50AAAAJ&inst=1381320739207392350)<sup>2</sup>, [Anyi Rao](https://anyirao.com/)<sup>1</sup>

<sup>1</sup> HKUST &nbsp; <sup>2</sup> LightSpeed &nbsp; <sup>3</sup> HKUST (GZ) &nbsp; <sup>4</sup> CUHK-SZ

<p align="center"><img src="assets/motivation.webp" width="900"/></p>

## 👁️ Introduction

Few-step autoregressive video diffusion keeps full temporal attention in every DiT layer and a fixed denoising budget for every latent block. SPAD removes two recurring kinds of redundancy:

- **Temporal-context redundancy.** A consistent set of DiT layers attends little to historical context across training stages, datasets, samples and DMD timesteps. We identify these weak-temporal layers from offline attention profiles and remove their historical cross-block attention with one fixed mask shared by AR training, CD initialization, DMD and inference. No online attention ranking is needed.
- **Timestep redundancy.** Latent frames within a video differ in denoising difficulty. A lightweight confidence head estimates proximity to the clean endpoint from the current trajectory state and decides how many denoising passes each block receives. During DMD, probabilistic timestep subsampling exposes the generator to variable-span transitions so it can follow the skipped trajectories at inference.

SPAD accelerates both training and inference and reduces long-horizon degradation on 5-second and 30-second generation.

## 🛠️ Installation

The environment follows Causal Forcing.

```bash
conda create -n spad python=3.10 -y
conda activate spad
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
pip install flash-attn --no-build-isolation
python setup.py develop
```

Download the base models:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
hf download Wan-AI/Wan2.1-T2V-14B --local-dir wan_models/Wan2.1-T2V-14B
```

## 📦 Checkpoints

Checkpoints are available at [refkxh/SPAD](https://huggingface.co/refkxh/SPAD):

```bash
hf download refkxh/SPAD --local-dir checkpoints
```

This places them under `checkpoints/` as follows:

| Setting | Stage 1: AR diffusion | Stage 2: Causal CD | Stage 3: SPAD (DMD) |
| --- | --- | --- | --- |
| Frame-wise (`num_frame_per_block: 1`) | `checkpoints/framewise/ar_diffusion.pt` | `checkpoints/framewise/causal_cd.pt` | `checkpoints/framewise/spad.pt` |
| Chunk-wise (`num_frame_per_block: 3`) | `checkpoints/chunkwise/ar_diffusion.pt` | `checkpoints/chunkwise/causal_cd.pt` | `checkpoints/chunkwise/spad.pt` |

## 🔑 Inference

Frame-wise 5-second generation with SPAD:

```bash
python inference.py \
  --config_path configs/framewise/stage3_dmd.yaml \
  --output_folder output/framewise_spad \
  --checkpoint_path checkpoints/framewise/spad.pt \
  --data_path prompts/demos.txt \
  --use_ema
```

Chunk-wise:

```bash
python inference.py \
  --config_path configs/chunkwise/stage3_dmd.yaml \
  --output_folder output/chunkwise_spad \
  --checkpoint_path checkpoints/chunkwise/spad.pt \
  --data_path prompts/demos.txt \
  --use_ema
```

### Configuration

`stage3_dmd.yaml` uses the default setting (`adaptive_denoising.alpha = 1.0` and the 10-layer mask `restricted_layers: [1, 2, 3, 5, 8, 12, 20, 21, 27, 28]`). Both values can be edited in place: larger `alpha` skips denoising steps more aggressively, and `restricted_layers` lists the zero-based DiT layers whose historical cross-block attention is removed.

### Baseline

`baseline_causal_forcing.yaml` reproduces the Causal Forcing baseline without static pruning or adaptive denoising.

## 💻 Training

SPAD applies the same static mask across all three stages. The mask is already set in every config under `configs/{framewise,chunkwise}/`.

### Stage 1: Autoregressive diffusion

Download the training data:

```bash
hf download zhuhz22/Causal-Forcing-data --local-dir dataset
python utils/merge_and_get_clean.py
```

```bash
torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=29501 \
  train.py \
  --config_path configs/framewise/stage1_ar.yaml \
  --logdir logs/ar_diffusion_framewise

# chunk-wise: configs/chunkwise/stage1_ar.yaml
```

### Stage 2: Causal consistency distillation initialization

```bash
torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=29501 \
  train.py \
  --config_path configs/framewise/stage2_cd.yaml \
  --logdir logs/causal_cd_framewise

# chunk-wise: configs/chunkwise/stage2_cd.yaml
```

### Stage 3: Distribution matching distillation with SPAD

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=29501 \
  train.py \
  --config_path configs/framewise/stage3_dmd.yaml \
  --logdir logs/spad_framewise

# chunk-wise: configs/chunkwise/stage3_dmd.yaml
```

Training-time options (`adaptive_denoising`, `conf_loss`, `restricted_layers`, `restricted_window`) are documented inline in the configs. Set `wandb_key` / `wandb_entity` or pass `--disable-wandb`.

## 📁 Repository layout

```
configs/
  framewise/        frame-wise (d = 1) configs for all three stages and the Causal Forcing baseline
  chunkwise/        chunk-wise (d = 3) configs for all three stages and the Causal Forcing baseline
  default_config.yaml
model/              DMD and base model wrappers (ConfHead lives in utils/wan_wrapper.py)
pipeline/           causal training and inference pipelines
trainer/            diffusion, consistency distillation and DMD trainers
utils/              Wan wrappers, datasets, schedulers and losses
wan/                Wan2.1 backbone with causal temporal attention and mask support
checkpoints/        released stage checkpoints (see above)
prompts/            demo prompts
```

## 📝 Citation

```bibtex
@inproceedings{kong2027spad,
  title     = {Eliminating Context and Timestep Redundancy from Autoregressive Video Diffusion},
  author    = {Kong, Xianghao and Qian, Shengju and Zhao, Zhuoran and Zhang, Songchun and Huang, Junchao and Yang, Songlin and Wang, Xin and Rao, Anyi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

This codebase builds on [Causal Forcing](https://github.com/thu-ml/Causal-Forcing) and [Wan2.1](https://github.com/Wan-Video/Wan2.1). We thank the authors for releasing their code and models.

## 📄 License

This repository is released under the [Apache License 2.0](LICENSE). The same responsible-use considerations as in the paper apply: generated content should respect consent, privacy and provenance requirements.
