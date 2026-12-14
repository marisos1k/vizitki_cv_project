from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from model import CardModel
from dataset import get_loaders


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    # В замороженных блоках не обновляем статистики BatchNorm.
    model.model.bn1.eval()
    model.model.layer1.eval()
    model.model.layer2.eval()

    total_loss = 0
    count = 0
    for step, (images, targets) in enumerate(loader, 1):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, targets)
        if not torch.isfinite(loss):
            raise ValueError(f"Некорректная ошибка обучения на шаге {step}")
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        count += len(images)
        if step == 1 or step % 25 == 0 or step == len(loader):
            print(f"  Батч {step}/{len(loader)} | loss {total_loss / count:.6f}", flush=True)

    return total_loss / count


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    count = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        output = model(images)
        loss = criterion(output, targets)
        if not torch.isfinite(loss):
            raise ValueError("Некорректная ошибка валидации")
        total_loss += loss.item() * len(images)
        count += len(images)

    return total_loss / count


def train(model, train_loader, val_loader, criterion, optimizer, device, epochs, run_dir):
    run_dir.mkdir(parents=True, exist_ok=False)
    print("Устройство:", device)
    print("Результаты:", run_dir)
    best_loss = float("inf")

    with open(run_dir / "history.csv", "w", encoding="utf-8") as file:
        print("epoch,train_loss,val_loss", file=file)
        for epoch in range(1, epochs + 1):
            print(f"\nЭпоха {epoch}/{epochs}", flush=True)
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss = validate(model, val_loader, criterion, device)

            print(f"Train loss: {train_loss:.6f} | Val loss: {val_loss:.6f}")
            print(f"{epoch},{train_loss},{val_loss}", file=file, flush=True)

            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), run_dir / "best_model.tmp")
                (run_dir / "best_model.tmp").replace(run_dir / "best_model.pth")
                print("Лучшая модель сохранена", flush=True)

    print(f"Лучшая эпоха: {best_epoch} | Val loss: {best_loss:.6f}")


if __name__ == "__main__":
    batch_size = 8
    epochs = 30
    learning_rate = 0.0003
    weight_decay = 0.0001
    seed = 42

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_loaders(batch_size, seed)

    model = CardModel()
    model.to(device)

    criterion = nn.SmoothL1Loss(beta=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    run_dir = Path(__file__).resolve().parent / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    train(model, train_loader, val_loader, criterion, optimizer, device, epochs, run_dir)
