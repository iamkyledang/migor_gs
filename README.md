<div align="center">

# MIGOR-GS

**M**ulti-Plane **I**nterface-Guided **O**ptical **R**eflection **G**aussian **S**platting

Gaussian splatting for scenes seen through glass: separate what is behind the window from what is reflected on it.

<p>
  <a href="docs/framework.pdf"><img src="https://img.shields.io/badge/Framework-PDF-blue?style=for-the-badge" alt="Framework"></a>
  <a href="docs/implementation_details.md"><img src="https://img.shields.io/badge/Docs-Implementation-green?style=for-the-badge" alt="Docs"></a>
  <a href="https://drive.google.com/drive/folders/1thS1PoyecCjGfBxT7oafLEO5rteyJL3j?usp=sharing"><img src="https://img.shields.io/badge/Results-Google%20Drive-orange?style=for-the-badge&logo=googledrive&logoColor=white" alt="Results"></a>
  <img src="https://img.shields.io/badge/Python-3.10-yellow?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-red?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<img src="pipeline_figure/pipeline.png" alt="MIGOR-GS pipeline" width="100%">

</div>

## Overview

A window shows two things at once: the scene behind it (transmission) and a mirrored copy of the scene in front of it (reflection). MIGOR-GS models them as two Gaussian fields and composites them with a physics-guided blend.

- **Interface field.** 3D Gaussians with a flattened glass layer (occupancy × opacity), rendered with gsplat. It fits the original images; no reflection-removed images are needed.
- **Reflection field.** A separate 3D field behind the fixed glass planes (voted multi-plane supports), seen straight through the glass by the real camera. There is no virtual camera.
- **Composition.** `Î = (1 − α) · B + α · R`, with the view-dependent weight `α = s_k · w · σ(logit F_k(θ) + h_ψ)`: a Fresnel term, a learned correction and a learned gate per glass plane.
- **Training order.** Phase I (interface), glass planes, Phase II (reflection), then a joint stage that trains both fields.

This is the main run and the default of `train.py`.

## Quickstart

Requirements: Python 3.10, PyTorch with CUDA, gsplat 1.5.3, and `submodules/simple-knn`.

```bash
# 1. Install
pip install -r requirements.txt
pip install --no-build-isolation gsplat==1.5.3
pip install submodules/simple-knn

# 2. Train end to end (the main run), render, and compute metrics
python train.py -s data/datasets/datasets/3D-FRONT-T/scene_1 -m output/3dfront -r 1 \
  --plane_min_coverage 0 --plane_min_precision 0
```

The command above trains the main run (Phase I 30k, Phase II 30k, joint stage 9k iterations). Only 3D-FRONT-T needs the two `--plane_min_*` flags. The other two scenes of the main run:

```bash
python train.py -s data/datasets/datasets/VSGD/0758 -m output/vsgd -r 1
python train.py -s data/datasets/datasets/WayveScene101/scene_001 -m output/wayve -r 2
```

Interrupted runs continue with the same command. `setup_local.sh` automates the install.

### Step by step

```bash
python train_interface.py -s <scene> -m <model> -r 2
python extract_glass.py -m <model>          # or --glass_geometry patches.json for known glass
python train_reflection.py -m <model>
python train_joint.py -m <model>            # joint stage
python render.py -m <model> --skip_train --components
python metrics.py -m <model>
```

### Ablations

```bash
python run_ablations.py -s <scene> --root output/<scene>_ablations   # writes <root>/summary.csv
```

Use `-r 1` for VSGD / 3D-FRONT-T and `-r 2` for Wayve.

## Data

Each scene uses the layout read by `scene/dataset_readers.py`:

| path | content |
|---|---|
| `colmap/images` | input frames |
| `colmap/sparse/0` | COLMAP reconstruction |
| `colmap/frames.json` | time, split, sequence |
| `colmap/masks` | glass masks |

Masks made on distorted source images are warped onto the COLMAP grid once with `undistort_sources.py`.

## Results

The experiment files are too large for this repository. The evaluation scores, rendered images, trained checkpoints, and training logs of MIGOR-GS and the seven baselines are in this [Google Drive folder](https://drive.google.com/drive/folders/1thS1PoyecCjGfBxT7oafLEO5rteyJL3j?usp=sharing).

## Layout

- `train.py`, `train_interface.py`, `train_reflection.py`, `train_joint.py`: training stages
- `extract_glass.py`: glass planes
- `render.py`, `metrics.py`: rendering and evaluation
- `run_ablations.py`: ablation suite
- `gaussian_renderer/`, `scene/`, `submodules/`: renderers, data readers, simple-knn
- `docs/`: [framework](docs/framework.pdf), [implementation details](docs/implementation_details.md), [ablations](docs/ablations.md)

## Tests

```bash
python -m pytest                # synthetic glass scene; GPU tests are skipped without CUDA
python -m pytest -m "not slow"
```

## License

See [LICENSE](LICENSE).
