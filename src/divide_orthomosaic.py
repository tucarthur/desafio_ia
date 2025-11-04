import argparse
from pathlib import Path
import rasterio
from rasterio.windows import Window
import numpy as np
from PIL import Image

def divide_orthomosaic(input_path, output_dir, overlap=64):
    """Split a large orthomosaic (.tif) into 1024x1024 tiles for SAM-style models."""
    TILE_SIZE = 1024  # SAM’s native resolution

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        width, height = src.width, src.height
        print(f"Image size: {width}x{height}")

        # Slide a 1024x1024 window across the image with given overlap
        for y in range(0, height, TILE_SIZE - overlap):
            for x in range(0, width, TILE_SIZE - overlap):
                window = Window(x, y, TILE_SIZE, TILE_SIZE)
                img = src.read([1, 2, 3], window=window, boundless=True, fill_value=0)

                # Move channels last (H, W, C)
                img = np.moveaxis(img, 0, -1)

                # Normalize and cast to uint8
                if img.max() > 0:
                    img = (img / img.max() * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)

                tile_name = f"tile_{x}_{y}.png"
                Image.fromarray(img).save(output_dir / tile_name)

    print(f"✅ Done! 1024x1024 tiles saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Divide orthomosaic into 1024x1024 SAM-style tiles.")
    parser.add_argument("--input", required=True, help="Path to input .tif orthomosaic")
    parser.add_argument("--output", required=True, help="Path to output directory")
    parser.add_argument("--overlap", type=int, default=64, help="Tile overlap in pixels (default: 64)")
    args = parser.parse_args()

    divide_orthomosaic(args.input, args.output, args.overlap)
