"""Сегментация строк визитки. Команды запуска приведены в UNET.md."""
import argparse
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2 as cv
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from ..predict import card_matrix, load_model, predict
else:
    import sys
    sys.path.insert(0, str(ROOT))
    from predict import card_matrix, load_model, predict

SIZE = (640, 384)  # ширина, высота
WEIGHTS = ROOT / "runs" / "unet2.pth"


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = block(3, 16)
        self.encoder2 = block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.center = block(32, 64)
        self.up = nn.Upsample(scale_factor=2)
        self.decoder2 = block(64 + 32, 32)
        self.decoder1 = block(32 + 16, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        first = self.encoder1(image)
        second = self.encoder2(self.pool(first))
        center = self.center(self.pool(second))
        # Возвращаем детали границ из соответствующих слоёв энкодера.
        decoded = self.decoder2(torch.cat([self.up(center), second], dim=1))
        decoded = self.decoder1(torch.cat([self.up(decoded), first], dim=1))
        return self.output(decoded)


def card_tensor(image, matrix):
    card = cv.warpPerspective(np.asarray(image), matrix, SIZE, flags=cv.INTER_CUBIC)
    return torch.from_numpy(card).permute(2, 0, 1).float() / 255


class MaskDataset(Dataset):
    def __init__(self, photos, predicted_corners=None):
        self.photos = photos
        self.predicted_corners = predicted_corners or {}

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, index):
        path = self.photos[index]
        data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        corners = self.predicted_corners.get(path, data["corners"])
        matrix = card_matrix(np.float32(corners), *SIZE)
        with Image.open(path) as image:
            card = card_tensor(image.convert("RGB"), matrix)

        # Фото и все границы строк переводим в одну систему координат.
        mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        for field in data["fields"].values():
            points = np.float32([field["polygon"]])
            polygon = cv.perspectiveTransform(points, matrix)[0]
            cv.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 1)
        return card, torch.from_numpy(mask).unsqueeze(0).float()


def dice(prediction, target):
    axes = (1, 2, 3)
    intersection = (prediction * target).sum(dim=axes)
    area = prediction.sum(dim=axes) + target.sum(dim=axes)
    return ((2 * intersection + 1e-6) / (area + 1e-6)).mean()


def mask_loss(logits, target):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    return bce + 1 - dice(logits.sigmoid(), target)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total = 0
    for images, masks in loader:
        predicted = model(images.to(device)).sigmoid() >= 0.5
        total += dice(predicted, masks.to(device)).item() * len(images)
    return total / len(loader.dataset)


def prepare_datasets(paths):
    paths = sorted(paths)
    random.Random(42).shuffle(paths)
    split = int(len(paths) * 0.9)
    predicted_count = round(split * 0.8)
    # Один проход ResNet до обучения. На валидации используем только её предсказания.
    model = load_model(ROOT / "best_model.pth")
    corners = {}
    for path in paths[:predicted_count] + paths[split:]:
        with Image.open(path) as image:
            corners[path] = predict(model, image.convert("RGB"))
    print(f"Обучение: ResNet {predicted_count}, JSON {split - predicted_count}. "
          f"Валидация: ResNet {len(paths) - split}", flush=True)
    return MaskDataset(paths[:split], corners), MaskDataset(paths[split:], corners)


def train(photos, epochs, batch_size, device, initial=None, output=WEIGHTS):
    paths = sorted(photos.glob("*.jpg"))
    if len(paths) < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("Нужны хотя бы два JPG, epochs >= 1 и batch-size >= 1")
    train_data, val_data = prepare_datasets(paths)
    train_loader = DataLoader(train_data, batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size)
    model = UNet()
    if initial is not None:
        model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00015 if initial else 0.001)
    best = -1
    output.parent.mkdir(parents=True, exist_ok=True)
    if initial is not None:
        print(f"Исходный val_dice {validate(model, val_loader, device):.5f}", flush=True)
    print(f"Устройство {device}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for step, (images, masks) in enumerate(train_loader, 1):
            optimizer.zero_grad()
            loss = mask_loss(model(images.to(device)), masks.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Некорректная ошибка обучения U-Net")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
            if step == 1 or step % 100 == 0:
                print(f"Эпоха {epoch} | Батч {step}/{len(train_loader)} | loss {loss.item():.4f}", flush=True)
        score = validate(model, val_loader, device)
        print(f"Эпоха {epoch} | train_loss {total / len(train_data):.4f} | val_dice {score:.4f}", flush=True)
        if score > best:
            with NamedTemporaryFile(dir=output.parent, delete=False) as file:
                torch.save({key: value.cpu() for key, value in model.state_dict().items()}, file)
            Path(file.name).replace(output)
            best = score


def load_unet(weights=WEIGHTS):
    if not weights.is_file():
        raise FileNotFoundError(f"Нет весов U-Net {weights}. Сначала выполните команду train.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def segment_card(photo, weights=WEIGHTS, threshold=0.5, aligned=False,
                 corner_weights=ROOT / "best_model.pth", model=None, corner_model=None):
    """Возвращает фото, матрицу выравнивания и маску выровненной карточки."""
    if not 0 < threshold < 1:
        raise ValueError("Порог должен быть между 0 и 1")
    if model is None:
        model = load_unet(weights)
    device = next(model.parameters()).device
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    if aligned:
        corners = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    else:
        if corner_model is None:
            corner_model = load_model(corner_weights)
        corners = predict(corner_model, image)
    matrix = card_matrix(corners, *SIZE)
    tensor = card_tensor(image, matrix).unsqueeze(0).to(device)
    probability = model(tensor).sigmoid()[0, 0].cpu().numpy()
    mask = (probability >= threshold).astype(np.uint8) * 255
    return image, matrix, mask


def predict_mask(photo, weights=WEIGHTS, threshold=0.5, aligned=False,
                 corner_weights=ROOT / "best_model.pth"):
    image, matrix, mask = segment_card(photo, weights, threshold, aligned, corner_weights)
    return cv.warpPerspective(mask, matrix, image.size, flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)


def detect_lines(photo, aligned=False, *, model=None, corner_model=None):
    image, matrix, mask = segment_card(photo, aligned=aligned, model=model, corner_model=corner_model)
    return np.asarray(image.convert("L")), line_polygons(matrix, mask)


def line_polygons(matrix, mask):
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    boxes = sorted(map(cv.boundingRect, contours), key=lambda box: (box[1], box[0]))
    inverse = np.linalg.inv(matrix)
    polygons = []
    for x, y, w, h in boxes:
        if h < 4 or w < 4:
            continue
        # Возвращаем углы строки на исходное фото, чтобы сохранить детализацию букв.
        right, bottom = x + w - 1, y + h - 1
        rect = np.float32([[[x, y], [right, y], [right, bottom], [x, bottom]]])
        polygons.append(cv.perspectiveTransform(rect, inverse)[0])
    return polygons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Поиск текстовых строк на визитке")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--photos", type=Path, default=ROOT.parent / "photos")
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--directml", type=int, metavar="INDEX", help="Номер видеокарты DirectML")
    training.add_argument("--initial", type=Path, help="Начальные веса U-Net")
    training.add_argument("--output", type=Path, default=WEIGHTS)
    inference = commands.add_parser("predict")
    inference.add_argument("photo", type=Path)
    inference.add_argument("--weights", type=Path, default=WEIGHTS)
    inference.add_argument("--corner-weights", type=Path, default=ROOT / "best_model.pth")
    inference.add_argument("--threshold", type=float, default=0.5)
    inference.add_argument("--aligned", action="store_true")
    inference.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        if args.directml is not None:
            import torch_directml

            device = torch_directml.device(args.directml)
            print(torch_directml.device_name(args.directml), flush=True)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train(args.photos, args.epochs, args.batch_size, device, args.initial, args.output)
    else:
        out = args.out or args.photo.with_name(args.photo.stem + "_mask.png")
        if out.suffix.lower() != ".png" or out.resolve() == args.photo.resolve():
            parser.error("Для маски нужен отдельный файл PNG")
        mask = predict_mask(args.photo, args.weights, args.threshold, args.aligned, args.corner_weights)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(out)
        print(out)
