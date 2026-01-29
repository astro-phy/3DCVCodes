# 3D Semantic Understanding


## Project Overview

This project combines three powerful frameworks for 3D scene understanding:

1. **LangSplatV2 (Modified)** - High-dimensional 3D Language Gaussian Splatting with 450+ FPS
2. **SceneSplat** - Gaussian Splatting-based Scene Understanding with Vision-Language Pretraining
3. **Splat Renderer** - Real-time local WebGL-based 3DGS visualization




### LangSplatV2Mod
[![arXiv](https://img.shields.io/badge/arXiv-2507.07136-b31b1b)](https://arxiv.org/abs/2507.07136)
[![Project Page](https://img.shields.io/badge/Project_Page-LangSplat_v2-green)](https://langsplat-v2.github.io/)
[![Google Drive](https://img.shields.io/badge/Google_Drive-Model_Weights-blue)](https://drive.google.com/drive/folders/1bHzv8e69NHseEj-3Qe0k0GqTmDYMGg-K?usp=sharing)

**Enhanced with SAMv2 upgrades and different VLM model variants.**

#### Key Modifications:
  - OpenCLIP (original) + Large + Huge
  - **SigLIP2** (base: 768-dim, large: 1024-dim, giant: 1536-dim)
  - **DINO v2** (txt: 2048-dim)
  
- **SAMv2 Upgrade**: 
  - SAMv2 preprocessing for mask generation
  - Segment-anything (v1) and sam2 integration via submodule
  
- **Variable Model Dimensionality**:
  - Gaussian model refactored to handle different feature dimensions
  - See [DIM_CHANGES_README.md](DIM_CHANGES_README.md) for changes

#### Pipeline:
0. Train 3DGS scene normally (using LangSplatV2)
1. **Preprocess** language features from images (options: preprocess_siglip2.py or preprocess_dino.py or preprocess_samv2.py or preprocess.py for OpenCLIP)
2. **Train** a global semantic codebook + sparse coefficient field
3. **Evaluate** on benchmark datasets (LERF, 3D-OVS, Mip-NeRF360)

#### Preprocess:

```bash
DATASETS=("ramen" "teatime" "figurines" "waldo_kitchen")

DATASET_ROOT="../3dovs/"
SAM_CKPT="../samckpts/sam_vit_h_4b8939.pth"

for DATASET in "${DATASETS[@]}"; do
    echo "Processing dataset: $DATASET"
    python preprocess_siglip2.py \
        --dataset_path="${DATASET_ROOT}/${DATASET}/" \
        --sam_ckpt_path="${SAM_CKPT}"
done

```

This will save the language features and segmentation masks in the dataset folder in ./language_features

#### Training:

```python
python train.py \
    -s $DATASET_ROOT_PATH/$DATASET_NAME \
    -m output/${DATASET_NAME}_${INDEX} \
    --vq_layer_num 1 \
    --codebook_size 64 \
    --iterations 30000 \
```

Remember to set `include_feature` to false in arguments.

Once you have the RGB trained model, you can train the global semantic codebook and sparse coefficient field using the preprocessed language features.

```bash
DATASET_ROOT_PATH=$1
DATASET_NAME=$2
INDEX=$3
TOPK=4

for level in 1 2 3
do
    python train.py \
        -s $DATASET_ROOT_PATH/$DATASET_NAME \
        -m output/${DATASET_NAME}_${INDEX} \
        --feature_level ${level} \
        --vq_layer_num 1 \
        --codebook_size 64 \
        --cos_loss \
        --topk $TOPK \
        --include_feature True \
        --start_checkpoint /output/chkpnt30000.pth
done
```

This will save the checkpoints for each level in `output/DATASET_NAME_INDEX_LEVEL/` along with logs and 3DGS point clouds.

#### Evaluation

After you have the checkpoints for each level, you can evaluate easily on the labels using

```bash
#!/bin/bash
DATASET_NAME=$1
INDEX=$2
CHECKPOINT=$3
TOPK=4

# path to lerf_ovs/label
DATASET_ROOT_PATH=../lerf_dataset/lerf_ovs
gt_folder=../lerf_dataset/lerf_ovs/label

ROOT_PATH="../lerf_dataset/lerf_ovs/${DATASET_NAME}"

python eval_lerf.py \
    -s ${DATASET_ROOT_PATH}/${DATASET_NAME} \
    -m "${DATASET_ROOT_PATH}/${DATASET_NAME}/output/${DATASET_NAME}_${INDEX}_1" \
    --dataset_name ${DATASET_NAME} \
    --index ${INDEX} \
    --ckpt_root_path ${ROOT_PATH}/output \
    --output_dir ${ROOT_PATH}/eval_result \
    --mask_thresh 0.4 \
    --json_folder ${gt_folder} \
    --checkpoint ${CHECKPOINT} \
    --include_feature \
    --topk ${TOPK} \
    --quick_render
```



### [SceneSplat](https://github.com/unique1i/SceneSplat)

[![arXiv](https://img.shields.io/badge/arXiv-2503.18052-blue?logo=arxiv&color=%23B31B1B)](https://arxiv.org/abs/2503.18052)
[![GitHub](https://img.shields.io/badge/GitHub-Webpage-blue?logo=github)](https://unique1i.github.io/SceneSplat_webpage/)
[![🤗 HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/GaussianWorld/scene_splat_7k)

**Gaussian Splatting-based Scene Understanding with Vision-Language Pretraining**

#### Key Features:
- Operates directly on 3DGS inputs
- Open-vocabulary semantic understanding
- Generalizable across diverse scenes, scene agnostic
- Vision-language pretraining + self-supervised learning
- Support for multiple datasets: ScanNet, ScanNet++, Matterport3D

#### Preprocessing Pipeline:


Step 1: Convert 3DGS PLY to numpy arrays
```python
python scripts/preprocess_gs.py \
    --input /path/to/point_cloud.ply \
    --output /path/to/preprocessed_output/
```



**Output Structure:**
```
├── color.npy
├── coord.npy
├── opacity.npy
├── quat.npy
├── scale.npy
└── lang_feat.npy
```



Step 2: Extract language features (requires pretrained model)

- Download the model from [Hugging Face](https://huggingface.co/GaussianWorld/SceneSplat_checkpoint/tree/main)
- SceneSplat7K dataset: [Hugging Face](https://huggingface.co/datasets/GaussianWorld/scene_splat_7k)

```python
PYTHONPATH=. python tools/lang_inference.py \
    --config configs/inference/lang-pretrain-pt-v3m1-3dgs.py \
    --checkpoint ckpts/model_best.pth \
    --input-root /path/to/a/preprocessed/3dgs/npy/folder \
    --output-dir /output/path
```

or

```bash
DATASETS=("ramen" "teatime" "waldo_kitchen" "figurines" "lawn" "counter")

for DATASET in "${DATASETS[@]}"; do
  echo "Processing dataset: $DATASET"
  PYTHONPATH=. python tools/lang_inference.py \
      --config configs/inference/lang-pretrain-pt-v3m1-3dgs.py \
      --checkpoint lang-pretrain-concat-scan-ppv2-matt-mcmc-wo-normal-contrastive.pth \
      --input-root ../scenesplatoutputs/$DATASET \
      --output-dir ../scenesplatoutputs/$DATASET
done
```

Language features are stored as `{dataset_name}_feat.npy`



### [Splat Renderer](https://github.com/antimatter15/splat)

**Real-time local WebGL-based 3DGS visualization.**


```bash
cd splat

# Convert PLY to splat format
python convert.py <input.ply> <output.splat>

# Serve locally
python -m http.server 8888
```

You can also directly supply .ply files by modifying the main.js file at line 747.


See the original repository for more details.



## Overview

### Installation

```bash
git clone <repo_urls>

# For LangSplatV2
cd LangSplatV2Mod
conda env create -f environment.yml
conda activate langsplat_v2

# For SceneSplat
cd SceneSplat
conda env create -f env.yaml
conda activate scene_splat

```

### Minimal Example: End-to-End 3DGS Semantic Embedding

Given a trained 3DGS scene (PLY file + cameras):

```bash
# 1. Preprocess the 3DGS
cd SceneSplat
python scripts/preprocess_gs.py \
    --input /path/to/point_cloud.ply \
    --output ./preprocessed_scene/

# 2. Run SceneSplat inference to get language features
PYTHONPATH=. python tools/lang_inference.py \
    --config configs/inference/lang-pretrain-pt-v3m1-3dgs.py \
      --checkpoint lang-pretrain-concat-scan-ppv2-matt-mcmc-wo-normal-contrastive.pth \
    --input-root ./preprocessed_scene \
    --output-dir ./semantic_output

# Visualize semantic map (for ScanNet type scenes with pre-existing labels)
python semantic_map.py \
    ./semantic_output/lang_feat.pt \
    ./path/to/point_cloud.ply

# Without labels
python semantic_clustering.py \
    ./semantic_output/lang_feat.pt \
    ./path/to/point_cloud.ply \

# For a particular query
python query_sim.py \
    ./semantic_output/lang_feat.pt \
    ./path/to/point_cloud.ply \
    --query "a wooden chair"
```

### 3D Visualization

Interactive 3DGS visualization with multiple options:

**Option 1: WebGL Renderer**
```bash
cd splat
python convert.py ../point_cloud.ply output.splat
python -m http.server 8888
```

**Option 2: Python Rendering**
```bash
python render_rgb.py 
```

### Evaluation & Metrics

**Semantic IoU Evaluation**:
```bash
python eval_semantic_iou.py
```

**2D Feature Evaluation (SAM + Different VLMs)**:
- Using SigLIP2: eval_2d_siglip2.ipynb
- Using DINO: eval_2d_dino.ipynb
- Using CLIP: eval_2d.ipynb


**LangSplatV2 Benchmarks**:
```bash
cd LangSplatV2Mod

# format
bash eval_lerf.sh <dataset_name> <index> <checkpoint>

bash eval_lerf.sh teatime 0 10000

```

### Enroot Container Setup

```bash
enroot import -o /tmp/example.sqsh 'docker://pytorch/pytorch:2.9.0-cuda13.0-cudnn9-devel'

enroot create --force --name example /tmp/example.sqsh

enroot start --root --rw --mount /mnt:mnt --mount /tmp:tmp example


git clone <repo_url>

cd LangSplatV2Mod && conda env create -f environment.yml &&


cd SceneSplat && conda env create -f env.yaml &&

# Install additional dependencies
pip install gsplat plyfile pillow opencv-python matplotlib scipy scikit-learn
```

## File Reference

### Utility Scripts

| File | Purpose |
|------|---------|
| `semantic_map.py` | Semantic segmentation pipeline with visualization |
| `semantic_clustering.py` | Semantic segmentation based on clustering |
| `eval_semantic_iou.py` | IoU evaluation metrics |
| `siglip2.py` | SigLIP2 encoding utilities |
| `dinotxt.py` | DINO text embedding utilities |
| `render_rgb.py` | Rasterization |
| `query_sim.py` | Visualize a particular query similarity |

### Notebooks

| Notebook | Purpose |
|----------|---------|
| `eval_2d.ipynb` | 2D CLIP evaluation |
| `eval_2d_siglip2.ipynb` | 2D SigLIP2 evaluation |
| `eval_2d_dino.ipynb` | 2D DINO evaluation |

### Shell Scripts

| Script | Purpose |
|--------|---------|
| `preprocess_scenesplat.sh` | Batch preprocessing for multiple datasets |
| `run_scenesplat_inference.sh` | End-to-end semantic inference |
| `setup_container.sh` | Docker/container setup |


### Configuration Examples

| File | Purpose |
|------|---------|
| `example_cameras.json` | Sample camera configuration format |
| `example_GT_label_frame_00002.json` | Sample ground truth labels |
| `DIM_CHANGES_README.md` | Model dimension specifications |



### Model Dimensionality

Different vision-language models produce embeddings of different dimensions:

- **OpenCLIP**: 512 for base
- **SigLIP2**: 
  - base: 768-dim
  - large: 1024-dim
  - giant: 1536-dim
- **DINO v2**: 2048-dim


### Some Examples

Room scene from 3DGS dataset, semantics inferred end-to-endfrom SceneSplat, tested on 'plant' query:

![Image](./assets/scenesplat.png)

SAMv1 generated masks at different levels:

![Image](./assets/sam_masks.png)

Query 'apple' on teatime scene:

![Image](./assets/apple.png)