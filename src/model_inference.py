import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
from pathlib import Path
import argparse


def load_model(model_path, device="cuda"):
    # Load DeepLabV3 pretrained backbone
    model = models.segmentation.deeplabv3_resnet50(weights=None)
    model.classifier[-1] = torch.nn.Conv2d(256, 1, kernel_size=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def segment_image(model, img_path, output_path, device="cuda", threshold=0.5, image_size=512):
    # Preprocessing
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    img = Image.open(img_path).convert("RGB")
    img_tensor = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor)["out"]
        pred = torch.sigmoid(pred)
        mask = (pred > threshold).float().cpu().numpy()[0, 0]

    # Convert mask to 8-bit image
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_img = mask_img.resize(img.size, Image.NEAREST)  # match original size
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    mask_img.save(output_path)

    print(f"✅ Segmentation saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run inference with a fine-tuned DeepLabV3 model on a single image."
    )
    parser.add_argument("--rgb", required=True, help="Path to input RGB image (.png)")
    parser.add_argument("--modelpath", required=True, help="Path to trained model (.pth)")
    parser.add_argument("--output", required=True, help="Path to save segmented mask (.png)")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to run inference")
    parser.add_argument("--image_size", type=int, default=512, help="Resize image before inference (default: 512)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for mask (default: 0.5)")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    model = load_model(args.modelpath, device)
    segment_image(model, args.rgb, args.output, device, args.threshold, args.image_size)
