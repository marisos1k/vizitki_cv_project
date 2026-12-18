"""Обучение обеих моделей: python model_module/ocr/train_ocr.py"""
import argparse
import random
from copy import deepcopy
from itertools import count

import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__:
    from .ocr import CRNN, DEFAULT_THRESHOLD, TextClassifier, WEIGHTS, decode
    from .ocr_data import CHAR_ID, FIELDS, PHOTOS, LineDataset
else:
    from ocr import CRNN, DEFAULT_THRESHOLD, TextClassifier, WEIGHTS, decode
    from ocr_data import CHAR_ID, FIELDS, PHOTOS, LineDataset


def ctc_loss(logits, texts):
    # CTC сам сопоставляет символы с шагами LSTM. Рамки отдельных букв не нужны.
    targets = [CHAR_ID[char] for text in texts for char in text]
    target_lengths = [len(text) for text in texts]
    steps = logits.size(0)
    input_lengths = [steps] * len(texts)
    return nn.functional.ctc_loss(
        logits.log_softmax(dim=2),
        torch.tensor(targets, device=logits.device),
        input_lengths,
        target_lengths,
        blank=0,
    )


def reader_batch(model, batch, device):
    images, texts, _ = batch
    logits = model(images.to(device))
    loss = ctc_loss(logits, texts)
    if model.training:
        return loss
    correct = sum(a == b for a, b in zip(decode(logits), texts))
    return loss.item() * len(texts), correct


def classifier_batch(model, batch, device):
    texts, labels = batch
    logits = model(texts)
    loss = nn.functional.cross_entropy(logits, labels.to(device))
    if model.training:
        return loss
    correct = (logits.argmax(dim=1).cpu() == labels).sum().item()
    return loss.item() * len(texts), correct


def train_stage(model, batch_step, train_loader, val_loader, device, lr, metric,
                epochs, eps, patience):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_score = float("-inf")
    reference = float("-inf")
    stale = 0
    for epoch in (count(1) if eps is not None else range(1, epochs + 1)):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss = batch_step(model, batch, device)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss = 0
        correct = 0
        with torch.no_grad():
            for batch in val_loader:
                loss_sum, hits = batch_step(model, batch, device)
                total_loss += loss_sum
                correct += hits
        accuracy = correct / len(val_loader.dataset)
        val_loss = total_loss / len(val_loader.dataset)
        print(f"Эпоха {epoch} | {metric} {accuracy:.2%} | val_loss {val_loss:.4f}")
        if eps is None:
            continue

        # До первого точного совпадения OCR оцениваем прогресс по снижению CTC.
        score = -val_loss if batch_step is reader_batch and accuracy == 0 else accuracy
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        if score >= reference + eps:
            reference = score
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            model.load_state_dict(best_weights)
            print(f"Лучшая эпоха {best_epoch}")
            break


@torch.no_grad()
def field_accuracy(reader, classifier, loader, device):
    correct = 0
    for images, _, labels in loader:
        texts = decode(reader(images.to(device)))
        classes = classifier.predict(texts)
        correct += sum(name == FIELDS[i] for name, i in zip(classes, labels.tolist()))
    return correct / len(loader.dataset)


def train(epochs=20, batch_size=32, *, eps=None, patience=5, threshold=DEFAULT_THRESHOLD):
    if eps is None and epochs < 1:
        raise ValueError("Число эпох должно быть положительным")
    if eps is not None and (not 0 < eps <= 1 or patience < 1):
        raise ValueError("Нужно 0 < eps <= 1 и patience >= 1")
    photos = sorted(PHOTOS.glob("*.jpg"))
    if len(photos) < 2:
        raise ValueError("Для обучения и проверки нужны хотя бы две фотографии")
    random.Random(42).shuffle(photos)
    split = int(len(photos) * 0.9)
    train_data = LineDataset(photos[:split])
    val_data = LineDataset(photos[split:])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Этап 1/2 — распознавание текста")
    reader = CRNN().to(device)
    train_images = DataLoader(train_data, batch_size, shuffle=True)
    val_images = DataLoader(val_data, batch_size)
    train_stage(reader, reader_batch, train_images, val_images, device, 0.001,
                "text_acc", epochs, eps, patience)

    print("Этап 2/2 — классификация эталонных строк")
    classifier = TextClassifier(threshold).to(device)
    train_texts = DataLoader(train_data.text_samples(), batch_size, shuffle=True)
    val_texts = DataLoader(val_data.text_samples(), batch_size)
    train_stage(classifier, classifier_batch, train_texts, val_texts, device, 0.01,
                "classifier_acc", epochs, eps, patience)

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = WEIGHTS.with_suffix(".tmp")
    torch.save({"reader": reader.state_dict(), "classifier": classifier.state_dict()}, temporary)
    temporary.replace(WEIGHTS)
    print(f"Итоговая field_acc {field_accuracy(reader, classifier, val_images, device):.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение OCR и классификатора полей")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--epochs", type=int, default=20, help="Число эпох каждого этапа (по умолчанию 20)")
    mode.add_argument("--eps", type=float, help="Независимая остановка по text_acc и classifier_acc (0.001 = 0.1 п.п.)")
    parser.add_argument("--patience", type=int, help="Сколько эпох ждать улучшения (по умолчанию 5)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Порог уверенности для валидации")
    args = parser.parse_args()
    if args.patience is not None and args.eps is None:
        parser.error("--patience используется вместе с --eps")
    train(args.epochs, eps=args.eps, patience=5 if args.patience is None else args.patience,
          threshold=args.threshold)
