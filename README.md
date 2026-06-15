# SA-SRIC — Semantic-Aware Super-Resolved Infrared Colorization

**Infrared Image Colorization and Enhancement for Improved Object Interpretation**

Convert single-channel infrared/thermal satellite images into sharpened, semantically consistent RGB images using deep learning.

---

## Overview

SA-SRIC is an end-to-end deep learning pipeline that:

1. **Fetches paired data** from Landsat 8/9 Collection 2 Level-2 via the Planetary Computer STAC API
2. **Trains a baseline U-Net** for IR → RGB translation
3. **Trains an advanced GAN** with:
   - RGB colorization branch
   - IR enhancement/sharpening branch
   - Semantic land-cover segmentation branch
   - PatchGAN discriminator
4. **Evaluates** with PSNR, SSIM, FID, inference time, and downstream YOLO object detection
5. **Produces inference demos** for single tiles or full scenes

## Project Structure

```
sa-sric/
├── README.md
├── requirements.txt
├── configs/
│   ├── data_config.yaml          # AOI, Landsat settings, tiling
│   ├── train_baseline.yaml       # U-Net baseline hyperparams
│   └── train_gan.yaml            # SA-SRIC GAN hyperparams
│
├── src/
│   ├── data/
│   │   ├── fetch_landsat.py      # STAC search & download
│   │   ├── preprocess_landsat.py # Scaling, QA masks, semantic masks
│   │   ├── tile_landsat.py       # Scene → 256x256 tiles
│   │   └── dataset.py            # PyTorch Dataset
│   │
│   ├── models/
│   │   ├── blocks.py             # ConvBlock, ResidualBlock
│   │   ├── unet.py               # UNetIR2RGB (configurable activation)
│   │   ├── discriminator.py      # PatchGAN discriminator
│   │   └── sasric_model.py       # Multi-head SA-SRIC model
│   │
│   ├── training/
│   │   ├── losses.py             # EdgeLoss, GANLoss
│   │   ├── utils.py              # Config, seeding, CSV logging, debug data
│   │   ├── train_baseline.py     # Baseline training script
│   │   └── train_gan.py          # GAN training script
│   │
│   ├── evaluation/
│   │   ├── image_metrics.py      # PSNR, SSIM
│   │   ├── fid_metric.py         # FID via TorchMetrics
│   │   ├── inference_time.py     # Timing benchmark
│   │   └── roboflow_yolo_eval.py # Downstream YOLO eval (standalone)
│   │
│   └── inference/
│       ├── predict_tile.py       # Single-tile inference + comparison grid
│       └── reconstruct_scene.py  # Full-scene tiled reconstruction
│
├── data/                         # Landsat data (gitignored)
├── roboflow_data/                # Roboflow downloads (gitignored)
├── checkpoints/                  # Model weights (gitignored)
├── outputs/                      # Predictions, grids, YOLO results
├── metrics/                      # CSV training logs
└── notebooks/                    # Jupyter notebooks (created later)
```

## Quick Start

### Colab Quick Start with Git LFS

1. Open `notebooks/SA_SRIC_GitLFS_Colab_HighData_GAN.ipynb` in Colab.
2. Enable GPU (Runtime -> Change runtime type -> GPU).
3. Run all cells.
4. The checkpoint is downloaded using Git LFS automatically.
5. Dataset is generated in Colab.
6. Final outputs are saved to Google Drive.

*Note: If Git LFS quota fails, manually upload `unet_baseline_best.pth` to Colab or Google Drive.*


### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Colab:**
```python
!pip install -q torch torchvision torchaudio
!pip install -q numpy pandas matplotlib opencv-python rasterio scikit-image albumentations tqdm pyyaml pillow
!pip install -q pystac-client planetary-computer stackstac xarray rioxarray
!pip install -q torchmetrics[image] torch-fidelity
!pip install -q roboflow ultralytics
```

**Kaggle:**
```python
!pip install -q rasterio pystac-client planetary-computer stackstac rioxarray
!pip install -q torchmetrics[image] torch-fidelity roboflow ultralytics
```

### 2. Debug Smoke Test (No GPU, No Data Required)

```bash
# Baseline training (2 epochs, synthetic data)
python -m src.training.train_baseline --config configs/train_baseline.yaml --debug

# Inference test
python -m src.inference.predict_tile --debug

# Metrics test
python -m src.evaluation.image_metrics --debug
```

### 3. Real Landsat Data Pipeline

Fetch STAC items:
```bash
python -m src.data.fetch_landsat --bbox 79.55 12.70 80.35 13.25 --datetime "2022-01-01/2025-12-31"
```

Preprocess scenes (IR scaling, RGB scaling, semantic masks):
```bash
python -m src.data.preprocess_landsat --config configs/data_config.yaml
```

Tile scenes into train/valid/test datasets:
```bash
python -m src.data.tile_landsat --config configs/data_config.yaml
```

*(Note: Generated datasets, checkpoints, metrics, and outputs are not included in the GitHub repository)*

### 4. Train Baseline

```bash
python -m src.training.train_baseline --config configs/train_baseline.yaml
```

### 5. Train GAN

```bash
python -m src.training.train_gan --config configs/train_gan.yaml
```

### 6. Inference

```bash
python -m src.inference.predict_tile \
  --checkpoint checkpoints/unet_baseline_best.pth \
  --input data/tiles/test/ir/example.npy \
  --output outputs/predictions/example_rgb.png
```

### 7. Downstream YOLO Evaluation (Optional, GPU Required)

```bash
python -m src.evaluation.roboflow_yolo_eval \
  --workspace YOUR_WORKSPACE \
  --project YOUR_PROJECT \
  --version 1 \
  --train-yolo \
  --epochs 50
```

## CLI Reference

All scripts support `--help` for full argument documentation:

```bash
python -m src.training.train_baseline --help
python -m src.training.train_gan --help
python -m src.inference.predict_tile --help
python -m src.evaluation.image_metrics --help
python -m src.evaluation.roboflow_yolo_eval --help
```

### Common Flags

| Flag | Description |
|------|-------------|
| `--config` | Path to YAML config file |
| `--debug` | Run with synthetic data (2 epochs, no internet) |
| `--epochs N` | Override number of epochs |
| `--batch-size N` | Override batch size |
| `--lr F` | Override learning rate |
| `--device DEVICE` | Force device (cuda/cpu) |
| `--seed N` | Random seed |

## Semantic Classes

| ID | Class | Index Source |
|----|-------|-------------|
| 0 | Background/Unknown | Default |
| 1 | Water | NDWI > 0.25 |
| 2 | Vegetation | NDVI > 0.35 |
| 3 | Built-up | NDBI > 0.10, NDVI < 0.35 |
| 4 | Bare/Soil | NDVI < 0.20, NDWI < 0.10 |

## Data Pipeline

- **Input IR**: Landsat `ST_B10` thermal surface temperature → percentile-normalized to [0, 1]
- **Target RGB**: Landsat `SR_B4/B3/B2` surface reflectance → scaled via `DN × 0.0000275 - 0.2`, clipped to [0, 1]
- **Tiles**: 256 × 256 px, saved as `.npy` files (CHW format)

## Training Logs

CSV logs are saved per-epoch to `metrics/`:

- `metrics/baseline_training_log.csv` — Baseline U-Net
- `metrics/gan_training_log.csv` — SA-SRIC GAN
- `metrics/debug_*` — Debug mode logs (dummy data)

## Recommended Workflow

| Environment | Use For |
|-------------|---------|
| **Local (CPU)** | Coding, debugging, `--debug` smoke tests |
| **Google Colab / Kaggle (GPU)** | Landsat data fetch, real training, YOLO eval |

## Key Limitations

1. A single thermal/IR channel cannot perfectly reconstruct true RGB color
2. Thermal signatures depend on time, season, material, and weather
3. Landsat thermal bands (100m native) are coarser than optical (30m) — generated detail is learned enhancement
4. Model outputs should be validated for hallucinations via visual inspection and downstream metrics
5. Night-time IR → RGB generalization requires domain adaptation

## License

This project is for research and educational purposes.
