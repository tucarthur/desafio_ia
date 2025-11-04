import argparse
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm


def compute_exg(image, black_threshold=15):
    """Compute Excess Green Index (ExG), ignoring near-black padded pixels."""
    image = image.astype(np.float32)
    R, G, B = image[:, :, 0], image[:, :, 1], image[:, :, 2]

    # Create initial mask for black pixels
    black_mask = (R <= black_threshold) & (G <= black_threshold) & (B <= black_threshold)
    
    # Invert the mask to get valid pixels (non-black)
    valid_mask = ~black_mask
    
    # Initialize ExG with zeros
    exg = np.zeros_like(G)
    
    # Compute ExG only for valid pixels
    exg[valid_mask] = 2 * G[valid_mask] - R[valid_mask] - B[valid_mask]

    # Normalize only non-black area
    if np.any(valid_mask):
        exg_masked = exg[valid_mask]
        exg_norm = (exg - exg_masked.min()) / (exg_masked.max() - exg_masked.min() + 1e-6)
        exg = (exg_norm * 255).astype(np.uint8)
        # Apply black mask to ensure black regions stay black
        exg[black_mask] = 0
    else:
        exg[:] = 0

    return exg


def binarize_exg(image, kernel_size=5):
    """Compute vegetation mask using ExG + Otsu threshold + morphological cleaning."""
    exg = compute_exg(image)

    # Skip almost-empty (mostly black) tiles
    valid_fraction = np.count_nonzero(exg) / exg.size
    if valid_fraction < 0.1:
        return np.zeros_like(exg)

    blurred = cv2.GaussianBlur(exg, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    
    # Create final black mask and apply it
    black_mask = (image[:,:,0] <= 15) & (image[:,:,1] <= 15) & (image[:,:,2] <= 15)
    clean[black_mask] = 0
    
    return clean


def binarize_folder(input_dir, output_dir):
    """Binarize all RGB images in a folder using ExG + morphological refinement."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpg"))
    if not image_paths:
        print("⚠️ No images found in input directory.")
        return

    for img_path in tqdm(image_paths, desc="Binarizing images"):
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        mask = binarize_exg(image)

        # Save mask as grayscale (0–255)
        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), mask)

    print(f"✅ Done! Masks saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate vegetation masks using ExG + morphological cleaning.")
    parser.add_argument("--input", required=True, help="Path to folder with RGB tiles")
    parser.add_argument("--output", required=True, help="Path to output folder for masks")
    args = parser.parse_args()

    binarize_folder(args.input, args.output)
