import json
import string
from pathlib import Path

import cv2 as cv
import numpy as np


PHOTOS = Path(__file__).resolve().parents[2] / "photos"
FIELDS = ("company", "name", "position", "email", "website", "phone")
RUSSIAN = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
BASE_ALPHABET = RUSSIAN + RUSSIAN.upper() + string.ascii_letters + string.digits + " ()+-./@"
ALPHABET = BASE_ALPHABET + '«»,"'
# индекс 0 зарезервирован для пустого символа CTC
CHAR_ID = {char: i for i, char in enumerate(ALPHABET, start=1)}


def crop_line(image, polygon, padding=0.0):
    """Выпрямляем строку с фотографии и дополняем её справа до 384 пикселей"""
    points = np.float32(polygon)

    # вычисляет евклидову длину вектора.
    width = np.linalg.norm(points[1] - points[0])
    height = np.linalg.norm(points[3] - points[0])
    if width < 1 or height < 1:
        raise ValueError(f"Слишком маленькая область текста: {polygon}")

    # Расширяем вдоль строки с учётом наклона и высоты букв.
    if padding:
        margin = padding * height / width
        top = (points[1] - points[0]) * margin
        bottom = (points[2] - points[3]) * margin
        points = points + np.array([-top, top, bottom, -bottom])
        width += 2 * padding * height

    # Перспективное преобразование
    right = min(381, 2 + round(27 * width / height))
    target = np.float32([[2, 2], [right, 2], [right, 29], [2, 29]])
    matrix = cv.getPerspectiveTransform(points, target)
    line = cv.warpPerspective(image, matrix, (right + 3, 32), borderMode=cv.BORDER_REPLICATE)

    # на тёмных и светлых визитках приводим фон к одному виду.
    if np.median(line) > 127:
        line = 255 - line
    result = np.zeros((1, 32, 384), dtype=np.float32)
    result[0, :, :line.shape[1]] = line / 255.0
    return result


def read_fields(photo):
    data = json.loads(photo.with_suffix(".json").read_text(encoding="utf-8"))
    return data["fields"]


def read_photo(photo):
    image = cv.imread(str(photo), cv.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Не удалось прочитать {photo}")
    return image


class LineDataset:

    def __init__(self, photos):
        self.samples = []
        for photo in photos:
            for name, field in read_fields(photo).items():
                if name == "other":
                    continue
                self.samples.append((photo, field, FIELDS.index(name)))

    def text_samples(self):
        return [(field["text"], label) for _, field, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        photo, field, label = self.samples[index]
        line = crop_line(read_photo(photo), field["polygon"])
        return line, field["text"], label
