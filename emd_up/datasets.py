from typing import List, Tuple
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import random


class AddGaussianNoise:
    def __init__(self, mean=0.0, std=0.05):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.std + self.mean
        return torch.clamp(tensor + noise, 0.0, 1.0)


def _view_transform(seed_offset: int) -> transforms.Compose:
    random.seed(seed_offset)
    return transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.RandomRotation(10),
        transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
        AddGaussianNoise(std=0.05),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


class MultiViewCIFAR10(Dataset):
    def __init__(self, views: int = 2, train: bool = True):
        assert views >= 2, "At least 2 views needed"
        self.views = views
        
        self.data = datasets.CIFAR10(root="data", train=train, download=True, transform=None)

        self.view_transforms = [
            transforms.Compose([
                transforms.RandomResizedCrop(32, scale=(0.2, 1.0)), # Stronger augmentation
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                # 添加 RandomErasing (Cutout)
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False),
            ])
            for _ in range(views)
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], int]:
        img, label = self.data[idx]
        views = [vt(img) for vt in self.view_transforms]
        return views, label


class MultiViewMNIST(Dataset):
    def __init__(self, views: int = 2, train: bool = True):
        assert views >= 2, "至少需要两个视图"
        self.views = views
        # 不在基础MNIST中做ToTensor，保持PIL，视图管线内再做ToTensor
        self.mnist = datasets.MNIST(root="data", train=train, download=True, transform=None)

        # 每个视图的独立增强管线（PIL增强→ToTensor→噪声→归一化）
        self.view_transforms = [
            transforms.Compose([
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                AddGaussianNoise(std=0.05),
                transforms.Normalize((0.1307,), (0.3081,)),
            ])
            for _ in range(views)
        ]

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], int]:
        img, label = self.mnist[idx]
        # 将PIL图像喂给每个视图的增强（ToTensor在管线内）
        views = [vt(img) for vt in self.view_transforms]
        return views, label