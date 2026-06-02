import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, outputs, targets):

        # outputs: [B, C, H, W]
        probs = F.softmax(outputs, dim=1)

        # targets: [B, H, W]
        targets = F.one_hot(
            targets.long(),
            num_classes=outputs.shape[1]
        )

        # [B, H, W, C] -> [B, C, H, W]
        targets = targets.permute(0, 3, 1, 2).float()

        intersection = (probs * targets).sum(dim=(2, 3))

        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))

        dice = (2.0 * intersection + self.smooth) / (
            union + self.smooth
        )

        loss = 1.0 - dice.mean()

        return loss