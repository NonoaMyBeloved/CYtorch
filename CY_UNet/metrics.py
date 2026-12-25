import torch


class SegmentationMetrics:

    def __init__(self, num_classes=3, device="cpu"):
        self.num_classes = num_classes

        self.intersection = torch.zeros(
            num_classes,
            dtype=torch.long,
            device=device
        )

        self.total = torch.zeros_like(self.intersection)

    def reset(self):
        self.intersection.zero_()
        self.total.zero_()

    @torch.no_grad()
    def update(self, logits, target):
        if logits.ndim != 4 or logits.size(1) != self.num_classes:
            raise ValueError("Expected logits of shape [N, num_classes, H, W]")

        pred = logits.argmax(dim=1)

        if pred.shape != target.shape:
            raise ValueError("Expected target of shape [N, H, W] matching logits")

        for c in range(self.num_classes):
            p = pred == c
            t = target == c

            self.intersection[c] += (p & t).sum()
            self.total[c] += p.sum() + t.sum()

    def compute(self):
        union = self.total - self.intersection

        iou = self.intersection / union
        dice = 2 * self.intersection / self.total

        return {
            "iou": iou,
            "dice": dice,
            "miou": iou.nanmean().item(),
            "mean_dice": dice.nanmean().item()
        }