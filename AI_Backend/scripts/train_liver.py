import sys
import os
import torch
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

# 1. Cấu hình đường dẫn hệ thống
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from ai_models.unet_model import UNet
from scripts.data_loader import LiverDataset
from scripts.dice_loss import HybridLoss

PROCESSED_DIR = Path(root_dir) / "data" / "processed" / "liver"
CHECKPOINT_DIR = Path(root_dir) / "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def train_model():
    # --- CẤU HÌNH THỦ CÔNG TẠI ĐÂY ---
    # Nếu muốn chạy tiếp, hãy điền tên file vào đây, ví dụ: "liver_epoch_7.pth"
    # Nếu muốn train mới từ đầu, hãy để: CONTINUE_FROM = None
    CONTINUE_FROM = "liver_epoch_20.pth"
    # --------------------------------

    torch.cuda.empty_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False

    # --- CHUẨN BỊ DỮ LIỆU ---
    print("⏳ Đang nạp dữ liệu vào RAM...")
    dataset = LiverDataset(PROCESSED_DIR / "images.npy", PROCESSED_DIR / "masks.npy")
    train_loader = DataLoader(
        dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=False
    )

    # --- KHỞI TẠO MÔ HÌNH ---
    model = UNet(in_channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    criterion = HybridLoss(weight_bce=0.3).to(device)
    scaler = torch.amp.GradScaler('cuda')

    # --- KIỂM TRA IMPORT THỦ CÔNG ---
    start_epoch = 0
    if CONTINUE_FROM:
        full_path = CHECKPOINT_DIR / CONTINUE_FROM
        if full_path.exists():
            print(f"♻️  Đang nạp checkpoint thủ công: {CONTINUE_FROM}")
            checkpoint = torch.load(full_path, map_location=device, weights_only=False)

            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            start_epoch = checkpoint['epoch']
            print(f"🚀 Nạp thành công! Chạy tiếp từ Epoch {start_epoch + 1}")
        else:
            print(f"⚠️ Không tìm thấy file {CONTINUE_FROM}. Sẽ train mới từ đầu.")
    else:
        print("🆕 Chế độ: Train mới hoàn toàn.")

    epochs = 20
    print(f"🖥️  GPU: {torch.cuda.get_device_name(0)}")
    print("-" * 65)

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"⏳ Epoch {epoch + 1:02d}/{epochs}", ncols=110)

        for X_batch, Y_batch in pbar:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(X_batch)
                loss = criterion(outputs, Y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

        avg_loss = epoch_loss / len(train_loader)
        scheduler.step(avg_loss)

        # --- LƯU CHECKPOINT ---
        save_path = CHECKPOINT_DIR / f"liver_epoch_{epoch + 1}.pth"
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': avg_loss,
        }, save_path)

        tqdm.write(f"✅ Epoch {epoch + 1:02d} xong | Loss: {avg_loss:.4f} | Đã lưu: {save_path.name}")

    print("-" * 65)
    print("✨ QUÁ TRÌNH HOÀN TẤT.")


if __name__ == "__main__":
    train_model()