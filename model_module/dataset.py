import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


from PIL import Image


class CardDataset(Dataset):
    
    def __init__(self, photos_dir, transform=None):
        self.photos_dir = Path(photos_dir)
        self.images = sorted(self.photos_dir.glob("*.jpg"))
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        json_path = image_path.with_suffix(".json")
        image = Image.open(image_path).convert("RGB")
        
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)
            
        corners = data["corners"]
        
        w, h = image.size
        norm_corners = [[c[0]/w,c[1]/h] for c in corners]
        target = torch.tensor(norm_corners, dtype=torch.float32).flatten()
        
        if self.transform:
            image = self.transform(image)    
        
        return image, target


def get_loaders(batch_size=8, seed=42):
    """Создаёт загрузчики для обучения, валидации и тестирования."""
    photos_dir = Path(__file__).resolve().parent.parent / "photos"
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    dataset = CardDataset(photos_dir, transform=transform)

    # Фиксируем состав выборок при повторных запусках.
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [0.8, 0.1, 0.1], generator=generator
    )

    # Перемешиваем только обучающую выборку.
    options = dict(batch_size=batch_size, num_workers=0, pin_memory=True, drop_last=False)
    train_loader = DataLoader(train_dataset, shuffle=True, **options)
    val_loader = DataLoader(val_dataset, shuffle=False, **options)
    test_loader = DataLoader(test_dataset, shuffle=False, **options)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_loaders()
    for name, loader in [("Train", train_loader), ("Validation", val_loader), ("Test", test_loader)]:
        print(f"{name}: {len(loader.dataset)} изображений, {len(loader)} батчей")

    images, targets = next(iter(train_loader))
    print("Images shape:", images.shape)
    print("Targets shape:", targets.shape)
