from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from dataset import PetDataSet
from metrics import SegmentationMetrics
from unet import UNet


SIZE = 256
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-4
SEED = 42


def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, metrics, device):

    model.eval()
    metrics.reset()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += loss.item() * images.size(0)

        metrics.update(logits, masks)

    return total_loss / len(loader.dataset), metrics.compute()


def main():

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device: ", device)

    # Load dataset
    dataset = PetDataSet(
        split="trainval",
        size=SIZE,
        download=True
    )

    # Split dataset
    n_train = int(0.8 * len(dataset))

    train_set, val_set = random_split(
        dataset,
        [n_train, len(dataset) - n_train],
        generator=torch.Generator().manual_seed(SEED)
    )

    # DataLoader
    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Initialize model
    model = UNet(
        in_channels=3,
        num_classes=3
    ).to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    # Evaluation metrics
    metrics = SegmentationMetrics(
        num_classes=3,
        device=device
    )

    # Checkpoint directory
    save_dir = Path("checkpoints")
    save_dir.mkdir(exist_ok=True)

    best_miou = -1.0

    # Training loop
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, scores = validate(
            model,
            val_loader,
            criterion,
            metrics,
            device
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"mIoU {scores['miou']:.4f} | "
            f"Dice {scores['mean_dice']:.4f}"
        )

        # Save the best model
        if scores["miou"] > best_miou:
            best_miou = scores["miou"]

            torch.save(
                model.state_dict(),
                save_dir / "best_unet.pth"
            )

            print("Saved best_unet.pth")


if __name__ == "__main__":
    main()