import torch
import torch.nn as nn
from torchvision import models


class CardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = models.ResNet18_Weights.DEFAULT
        self.model = models.resnet18(weights=self.weights)
        self.model.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.model.fc = nn.Sequential(
            nn.Linear(512 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 8),
            nn.Sigmoid(),
        )
        self.model.conv1.requires_grad_(False)
        self.model.layer1.requires_grad_(False)
        self.model.layer2.requires_grad_(False)
        self.model.bn1.requires_grad_(False)
        
    
    def forward(self, x):
        return self.model(x)
    

if __name__ == "__main__":
    from dataset import get_loaders
    model = CardModel() 

    train_loader, val_loader, test_loader  = get_loaders(8,42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    #извлекаем следующий батч и кладем его на гпу
    images, targets = next(iter(train_loader))
    images = images.to(device)
    targets = targets.to(device)
    
    model.eval()

    with torch.no_grad():
        output = model(images)
        
    print("Изображения:", images.device, images.shape)
    print("Разметка:", targets.device, targets.shape)
    print("Предсказания:", output.device, output.shape)

    print("\nПредсказанные углы первой визитки:")
    print(output[0].reshape(4, 2).cpu())
    print("\nПравильные углы первой визитки:")
    print(targets[0].reshape(4, 2).cpu())
