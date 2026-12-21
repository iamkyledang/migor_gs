<div align="center">

# MIGOR-GS

**M**ulti-Plane **I**nterface-Guided **O**ptical **R**eflection **G**aussian **S**platting

Gaussian splatting for scenes seen through glass: separate what is behind the window from what is reflected on it.

<p>
  <a href="docs/framework.pdf"><img src="https://img.shields.io/badge/Framework-PDF-blue?style=for-the-badge" alt="Framework"></a>
  <a href="docs/implementation_details.md"><img src="https://img.shields.io/badge/Docs-Implementation-green?style=for-the-badge" alt="Docs"></a>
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

This is the main run, trained with `--separation residual --ablate_virtual_camera --lambda_sep 0` (see Quickstart). The defaults of `train.py` add a plane sweep and mirror the reflection field across the glass.

Revision 1 (2D disks, reflection-removed images, a frozen interface, a custom reflected-ray kernel) is kept for models trained with it.

## Quickstart

Requirements: Python 3.10, PyTorch with CUDA, gsplat 1.5.3, and the two extensions in `submodules/`.

```bash
# 1. Install
pip install -r requirements.txt
pip install --no-build-isolation gsplat==1.5.3
pip install submodules/simple-knn

# 2. Build the 2DGS rasterizer (rm -rf build after editing any CUDA source or header)
cd submodules/diff-surfel-anych && rm -rf build \
  && TORCH_CUDA_ARCH_LIST=8.6 python setup.py build_ext --inplace && cd ../..

# 3. Train end to end (Revision 2), render, and compute metrics
python train.py -s data/datasets/datasets/3D-FRONT-T/scene_1 -m output/3dfront -r 1
```

The main run (Phase I 30k, Phase II 30k, joint stage 9k iterations):

```bash
python train.py -s <scene> -m <model> -r <1 or 2> \
  --separation residual --ablate_virtual_camera --lambda_sep 0 --max_tile_entries 2000000000
# 3D-FRONT-T: also --plane_min_coverage 0 --plane_min_precision 0
```

Interrupted runs continue with the same command. `setup_local.sh` automates the install.

### Step by step

```bash
python train_interface.py -s <scene> -m <model> -r 2
python extract_glass.py -m <model>          # or --glass_geometry patches.json for known glass
python sweep.py -m <model>                  # plane sweep, then train_interface.py --resume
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
| `colmap/clean_image` | reflection-removed images (Revision 1 only) |

Masks made on distorted source images are warped onto the COLMAP grid once with `undistort_sources.py`.

## Layout

- `train.py`, `train_interface.py`, `train_reflection.py`, `train_joint.py`: training stages
- `extract_glass.py`, `sweep.py`: glass planes and plane sweep
- `render.py`, `metrics.py`: rendering and evaluation
- `run_ablations.py`: ablation suite
- `gaussian_renderer/`, `scene/`, `submodules/`: renderers, data readers, CUDA extensions
- `docs/`: [framework](docs/framework.pdf), [implementation details](docs/implementation_details.md), [ablations](docs/ablations.md)

## Tests

```bash
python -m pytest                # synthetic glass scene; GPU tests are skipped without CUDA
python -m pytest -m "not slow"
```

## License

See [LICENSE](LICENSE).
