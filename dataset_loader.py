import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder("dataset/train",transform=transform)
val_dataset = datasets.ImageFolder("dataset/val",transform=transform)

train_loader = DataLoader(
    train_dataset,batch_size=16,shuffle=True
)
val_loader = DataLoader(
    val_dataset,batch_size=16,shuffle=False
)