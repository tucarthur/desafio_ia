import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import argparse


# ---------------------------
# Dataset
# ---------------------------
class VegetationDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=512):
        self.imgs = sorted(Path(img_dir).glob("*.png"))
        self.masks = sorted(Path(mask_dir).glob("*.png"))
        assert len(self.imgs) == len(self.masks), \
            f"Image/mask count mismatch: {len(self.imgs)} vs {len(self.masks)}"

        self.tf_img = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        self.tf_mask = transforms.Compose([
            transforms.Resize((size, size), interpolation=Image.NEAREST)
        ])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = Image.open(self.imgs[idx]).convert("RGB")
        mask = Image.open(self.masks[idx]).convert("L")

        img = self.tf_img(img)
        mask = torch.from_numpy(
            (np.array(self.tf_mask(mask)) > 127).astype(np.float32)
        ).unsqueeze(0)

        return img, mask


# ---------------------------
# Training Function
# ---------------------------
def train_deeplab(rgb_dir, mask_dir, output,
                  epochs=20, lr=1e-4, batch_size=2,
                  device="cuda", image_size=512):
    device = "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"
    print(f"🖥️  Using device: {device}")

    # Load pretrained DeepLabV3-ResNet50
    model = models.segmentation.deeplabv3_resnet50(weights="DEFAULT")
    model.classifier[-1] = nn.Conv2d(256, 1, kernel_size=1)
    model.to(device)

    # Dataset + loader
    ds = VegetationDataset(rgb_dir, mask_dir, size=image_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    print(f"🚀 Starting training for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for imgs, masks in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()

            out = model(imgs)["out"]
            loss = criterion(out, masks)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}: avg loss = {avg_loss:.4f}")

    # Save model
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"✅ Model saved to {output_path.absolute()}")


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune DeepLabV3-ResNet50 for binary segmentation (vegetation masks)."
    )
    parser.add_argument("--rgb_dir", required=True, help="Path to folder with input RGB tiles (.png)")
    parser.add_argument("--mask_dir", required=True, help="Path to folder with binary masks (.png)")
    parser.add_argument("--output", required=True, help="Path to save trained model (.pth)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to train on")
    parser.add_argument("--image_size", type=int, default=512, help="Image resize dimension")

    args = parser.parse_args()

    train_deeplab(
        rgb_dir=args.rgb_dir,
        mask_dir=args.mask_dir,
        output=args.output,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=args.device,
        image_size=args.image_size
    )
