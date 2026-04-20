import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 1. Setup Path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from ai_models.unet_model import UNet

# Cấu hình đường dẫn
DATA_DIR = Path(root_dir) / "data" / "processed" / "tumor"
CHECKPOINT_DIR = Path(root_dir) / "checkpoints"

# ĐỔI TÊN Ở ĐÂY: File bạn vừa train xong
CONTINUE_FROM = "tumor_model_final.pth"
# File lưu kết quả cuối cùng
SAVE_PATH = CHECKPOINT_DIR / "tumor_model_end.pth"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# 2. Loss chuyên dụng cho Khối U (An toàn cho autocast)
class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=3):
        super(FocalDiceLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        inputs_flatten = inputs.view(-1)
        targets_flatten = targets.view(-1)

        # Sử dụng with_logits để an toàn cho Mixed Precision (FP16)
        BCE = F.binary_cross_entropy_with_logits(inputs_flatten, targets_flatten, reduction='none')
        probs = torch.sigmoid(inputs_flatten)
        pt = torch.where(targets_flatten == 1, probs, 1 - probs)

        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE

        intersection = (probs * targets_flatten).sum()
        dice_loss = 1 - (2. * intersection + 1e-6) / (probs.sum() + targets_flatten.sum() + 1e-6)

        return focal_loss.mean() + dice_loss


# 3. Dataset Class với 3 Kênh (Ảnh + X + Y)
class TumorDataset(Dataset):
    def __init__(self, img_path, msk_path):
        self.images = np.load(img_path)
        self.masks = np.load(msk_path)
        h, w = 256, 256
        x_map = np.linspace(0, 1, w)
        y_map = np.linspace(0, 1, h)
        self.x_mesh, self.y_mesh = np.meshgrid(x_map, y_map)
        print(f"📊 Dataset Tumor Loaded: {len(self.images)} slices.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        mask = self.masks[idx]
        img_3ch = np.stack([img, self.x_mesh, self.y_mesh], axis=0)
        return torch.from_numpy(img_3ch).float(), torch.from_numpy(mask).float().unsqueeze(0)


def train_tumor_expert():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False

    model = UNet(in_channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    criterion = FocalDiceLoss().to(device)
    scaler = torch.amp.GradScaler('cuda')

    # --- LOGIC NẠP CHECKPOINT ĐỂ CHẠY TIẾP ---
    start_epoch = 0
    full_ckpt_path = CHECKPOINT_DIR / CONTINUE_FROM

    if full_ckpt_path.exists():
        print(f"♻️  Nạp checkpoint: {CONTINUE_FROM} để chạy tiếp...")
        checkpoint = torch.load(full_ckpt_path, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # Nạp lại epoch để range() chạy đúng
        start_epoch = checkpoint.get('epoch', 0)
        print(f"🚀 Sẵn sàng! Tiếp tục từ Epoch {start_epoch + 1}")
    else:
        print("🆕 Không tìm thấy checkpoint cũ, bắt đầu train mới từ Epoch 1.")

    # --- HUẤN LUYỆN ---
    train_ds = TumorDataset(DATA_DIR / "tumor_images.npy", DATA_DIR / "tumor_masks.npy")
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)

    total_epochs = 50  # Mục tiêu cuối cùng
    print(f"🔬 Đích đến: {total_epochs} Epochs | GPU: {torch.cuda.get_device_name(0)}")
    print("-" * 65)

    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"⏳ Epoch {epoch + 1:02d}/{total_epochs}", ncols=110)

        for imgs, msks in pbar:
            imgs, msks = imgs.to(device), msks.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                outputs = model(imgs)
                loss = criterion(outputs, msks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_loss)
        curr_lr = optimizer.param_groups[0]['lr']

        tqdm.write(f"✅ Epoch {epoch + 1:02d} hoàn tất | Loss: {avg_loss:.4f} | LR: {curr_lr:.2e}")

        # Luôn lưu vào SAVE_PATH để cập nhật trạng thái mới nhất
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, SAVE_PATH)

    print("-" * 65)
    print(f"✨ HOÀN TẤT! Model tumor cuối cùng lưu tại: {SAVE_PATH.name}")


if __name__ == "__main__":
    train_tumor_expert()