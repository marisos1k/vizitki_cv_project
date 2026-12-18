"""После обучения: python model_module/ocr/ocr.py photos/card_0003.jpg"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .contacts import contact_type
    from .ocr_data import ALPHABET, CHAR_ID, FIELDS, crop_line
else:
    from contacts import contact_type
    from ocr_data import ALPHABET, CHAR_ID, FIELDS, crop_line


WEIGHTS = Path(__file__).resolve().parents[1] / "runs" / "ocr2.pth"
DEFAULT_THRESHOLD = 0.6


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.rnn = nn.LSTM(32 * 8, 64, bidirectional=True)
        self.output = nn.Linear(128, len(ALPHABET) + 1)

    def forward(self, images):
        features = self.cnn(images)  # [батч, 32 канала, высота 8, ширина 96]
        # Каждый столбец карты признаков становится шагом LSTM.
        columns = features.flatten(1, 2).permute(2, 0, 1)
        sequence, _ = self.rnn(columns)
        return self.output(sequence)  # [96 шагов, батч, символы + blank]


def decode(logits):
    """CTC: сначала склеиваем повторы, потом убираем blank."""
    texts = []
    for row in logits.argmax(dim=2).T.cpu():
        ids = torch.unique_consecutive(row).tolist()
        texts.append("".join(ALPHABET[i - 1] for i in ids if i != 0))
    return texts


class TextClassifier(nn.Module):
    """Линейный классификатор по количеству вхождений каждого символа."""

    def __init__(self, threshold=DEFAULT_THRESHOLD):
        super().__init__()
        if not 0 <= threshold <= 1:
            raise ValueError("threshold должен быть от 0 до 1")
        self.threshold = threshold
        self.linear = nn.Linear(len(ALPHABET), len(FIELDS))

    def forward(self, texts):
        counts = torch.zeros(len(texts), len(ALPHABET))
        for row, text in enumerate(texts):
            for char in text:
                counts[row, CHAR_ID[char] - 1] += 1
        return self.linear(counts.to(self.linear.weight.device))

    def predict(self, texts):
        confidence, labels = self(texts).softmax(dim=1).max(dim=1)
        results = []
        for text, score, label in zip(texts, confidence.tolist(), labels.tolist()):
            if not text.strip():
                results.append("other")
                continue
            field = contact_type(text)
            if field is None:
                field = FIELDS[label] if score >= self.threshold else "other"
            results.append(field)
        return results


@torch.no_grad()
def recognize_card(photo, weights=WEIGHTS, threshold=DEFAULT_THRESHOLD):
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from model_module.line_detection.unet import detect_lines

    state = torch.load(weights, map_location="cpu", weights_only=True)
    reader = CRNN()
    classifier = TextClassifier(threshold)
    # В старой семиклассовой модели последний выход отвечал за other.
    if state["classifier"]["linear.weight"].size(0) == len(FIELDS) + 1:
        for key in ("linear.weight", "linear.bias"):
            state["classifier"][key] = state["classifier"][key][:-1]
    reader.load_state_dict(state["reader"])
    classifier.load_state_dict(state["classifier"])
    reader.eval()
    classifier.eval()

    image, polygons = detect_lines(photo)
    lines = [crop_line(image, polygon) for polygon in polygons]
    if not lines:
        return []
    images = torch.stack([torch.from_numpy(line) for line in lines])
    texts = decode(reader(images))
    return list(zip(classifier.predict(texts), texts))


def card_result(photo, weights=WEIGHTS, threshold=DEFAULT_THRESHOLD):
    """Группируем поля, сохраняя порядок строк сверху вниз."""
    result = {name: [] for name in FIELDS}
    result["other"] = []
    lines = []
    for name, text in recognize_card(Path(photo), weights, threshold):
        if text.strip():
            result[name].append(text)
            lines.append(text)
    result["fullText"] = "\n".join(lines)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    result = card_result(args.photo, args.weights, args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))
