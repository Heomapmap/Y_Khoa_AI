import torch
import numpy as np
from torch.utils.data import Dataset


class LiverDataset(Dataset):
    def __init__(self, images_path, masks_path):
        # Nạp toàn bộ vào RAM một lần duy nhất (Khoảng 5-6GB cho 6413 samples)
        print(f"🔄 Đang nạp dữ liệu vào RAM...")
        self.X = np.load(images_path).astype(np.float32)
        self.Y = np.load(masks_path).astype(np.float32)

        # Đảm bảo nhãn là Binary (0 hoặc 1)
        self.Y = (self.Y > 0).astype(np.float32)
        print(f"✅ Đã nạp xong {len(self.X)} mẫu vào bộ nhớ.")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # Chuyển định dạng (H, W, C) -> (C, H, W) và đưa thành Tensor
        img = torch.from_numpy(self.X[idx]).permute(2, 0, 1)
        mask = torch.from_numpy(self.Y[idx]).permute(2, 0, 1)
        return img, mask