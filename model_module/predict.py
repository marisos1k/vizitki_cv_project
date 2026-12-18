import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

if __package__:
    from .dataset import get_loaders
    from .model import CardModel
else:
    from dataset import get_loaders
    from model import CardModel

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "20261214_124244" / "best_model.pth"

# такие же преобразования как при обучении
transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(weights=WEIGHTS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CardModel()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict(model, image):
    device = next(model.parameters()).device
    x = transform(image).unsqueeze(0).to(device)
    points = model(x)[0].reshape(4, 2).cpu().numpy()
    return points * np.float32(image.size)


def card_matrix(points, width, height):
    if not cv.isContourConvex(points) or cv.contourArea(points, oriented=True) < 1:
        raise ValueError("Углы не образуют корректный четырёхугольник")
    dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    return cv.getPerspectiveTransform(points, dst)


def straighten(image, points):
    width, height = 1260, 756
    matrix = card_matrix(points, width, height)
    result = cv.warpPerspective(np.asarray(image), matrix, (width, height),
                                flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return Image.fromarray(result)


def process_photo(model, path, out):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    points = predict(model, image)
    preview = np.array(image)
    thickness = max(2, round(min(image.size) / 300))

    # Разметка нужна только для сравнения после предсказания.
    label = path.with_suffix(".json")
    if label.exists():
        truth = json.loads(label.read_text(encoding="utf-8")).get("corners")
        if truth is not None:
            cv.polylines(preview, [np.rint(truth).astype(np.int32)], True,
                         (0, 195, 55), thickness * 2, cv.LINE_AA)
    cv.polylines(preview, [np.rint(points).astype(np.int32)], True,
                 (245, 35, 40), thickness, cv.LINE_AA)

    name = path.stem
    Image.fromarray(preview).save(out / f"{name}_outline.jpg", quality=96)
    data = dict(source=path.name, width=image.width, height=image.height,
                corners=points.tolist())
    (out / f"{name}_prediction.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    card = straighten(image, points)
    card.save(out / f"{name}_aligned.png")
    print(path.name, points.round(1).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Определение углов и выравнивание визитки")
    parser.add_argument("photo", nargs="?", type=Path, help="Путь к фотографии")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--count", type=int, default=5, help="Число тестовых примеров")
    args = parser.parse_args()

    if args.photo:
        if not args.photo.is_file():
            parser.error(f"Нет файла {args.photo}")
        paths = [args.photo]
    else:
        _, _, test_loader = get_loaders(seed=42)
        test = test_loader.dataset
        if not 1 <= args.count <= len(test):
            parser.error(f"Укажи --count от 1 до {len(test)}")
        paths = [test.dataset.images[i] for i in test.indices[:args.count]]

    model = load_model(args.weights)
    out = ROOT / "predictions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    for path in paths:
        process_photo(model, path, out)
    print("Результаты:", out)
