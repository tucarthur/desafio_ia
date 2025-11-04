
# Desafio IA — Vegetation Segmentation

Lightweight utilities and training/inference scripts for binary vegetation segmentation on orthomosaic/tiles.

This repository contains small scripts for:

- extracting tiles from large orthomosaics (`src/divide_orthomosaic.py`)
- generating vegetation masks using ExG + morphological ops (`src/binarize_images.py`)
- training a DeepLabV3-ResNet50 binary segmentation model (`src/train_model.py`)
- running inference with a fine-tuned model (`src/model_inference.py`)

## Quick start

1. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install Python requirements:

```bash
pip install -r requirements.txt
```

Notes:
- If you plan to use GPU, install a CUDA-enabled `torch` build following https://pytorch.org to match your CUDA version.
- `rasterio` typically requires system GDAL headers. On Debian/Ubuntu run:

```bash
sudo apt update
sudo apt install -y gdal-bin libgdal-dev
```

Then re-run `pip install -r requirements.txt`.

## Files / Scripts

- `src/divide_orthomosaic.py`
  - Splits a large GeoTIFF orthomosaic into 1024×1024 tiles (default overlap 64 px).
  - Example:
    ```bash
    python src/divide_orthomosaic.py --input /path/to/orthomosaic.tif --output /path/to/tiles --overlap 64
    ```

- `src/binarize_images.py`
  - Produces vegetation masks using Excess Green (ExG) + Otsu thresholding and morphological cleaning.
  - Example:
    ```bash
    python src/binarize_images.py --input /path/to/tiles --output /path/to/masks
    ```

- `src/train_model.py`
  - Fine-tunes a DeepLabV3-ResNet50 model for binary segmentation (vegetation vs background).
  - Example (train locally on GPU if available):
    ```bash
    python src/train_model.py --rgb_dir /path/to/tiles --mask_dir /path/to/masks --output /path/to/model.pth \
      --epochs 20 --batch_size 2 --device cuda
    ```

- `src/model_inference.py`
  - Run inference with a saved model on a single image.
  - Example:
    ```bash
    python src/model_inference.py --rgb /path/to/image.png --modelpath /path/to/model.pth --output /path/to/mask.png
    ```

## Notebook / SegFormer (optional)

There is a notebook in the workspace that demonstrates using Hugging Face SegFormer (`nvidia/segformer-b0-finetuned-ade-512-512`). If you want to use that instead of DeepLab:

- Install the Hugging Face extras (already listed in `requirements.txt`): `transformers` and `timm`.
- If imports like `SegformerForSemanticSegmentation` fail, prefer `AutoModelForSemanticSegmentation` and `AutoFeatureExtractor` which will load the model architecture automatically.

Example snippet used in the notebook:

```python
from transformers import AutoModelForSemanticSegmentation, AutoFeatureExtractor
model = AutoModelForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
feature_extractor = AutoFeatureExtractor.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
```

## System / performance notes

- For training on large datasets use a GPU and a proper PyTorch build matching your CUDA version.
- Keep an eye on RAM when generating tiles from very large orthomosaics.

## Troubleshooting

- `ImportError` for SegFormer classes: upgrade `transformers` to >=4.30.0 and `timm` >=0.9.12 and restart your environment. If the issue persists, use the AutoModel/AutoFeatureExtractor pattern described above.
- `rasterio` installation errors: install system GDAL first (see notes above).

## License & Contributing

This is a small utility repo — add a LICENSE file if you plan to share it publicly. Contributions welcome: open an issue or PR with a short description.

## Contact

If you want help getting the environment running, tell me which OS and Python version you're using and whether you'll use GPU (CUDA) or CPU-only.
#README