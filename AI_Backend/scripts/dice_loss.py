import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridLoss(nn.Module):
    def __init__(self, weight_bce=0.3, smooth=1.0):
        super(HybridLoss, self).__init__()
        self.weight_bce = weight_bce
        self.smooth = smooth
        # Sử dụng WithLogitsLoss để ổn định hơn về mặt số học (không cần Sigmoid ở cuối model)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predict, target):
        # 1. Tính BCE Loss
        bce_loss = self.bce(predict, target)

        # 2. Tính Dice Loss
        # Áp dụng sigmoid để đưa predict về [0, 1] trước khi tính Dice
        predict = torch.sigmoid(predict)

        predict_f = predict.view(-1)
        target_f = target.view(-1)

        intersection = (predict_f * target_f).sum()
        dice_score = (2. * intersection + self.smooth) / (predict_f.sum() + target_f.sum() + self.smooth)
        dice_loss = 1 - dice_score

        # 3. Tổng hợp (Ưu tiên Dice hơn cho ảnh y tế)
        return self.weight_bce * bce_loss + (1 - self.weight_bce) * dice_loss