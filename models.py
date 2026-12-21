import torch
import torch.nn as nn
import torch.nn.functional as F


from torchvision.models import resnet18

class ViewEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128, in_channels: int = 1):
        super().__init__()
        
        # 如果是 3 通道 (CIFAR/Caltech)，使用 ResNet18 (针对小图优化)
        if in_channels == 3:
            self.backbone = resnet18(pretrained=False)
            # 修改第一层卷积适应小尺寸图像 (CIFAR-10 32x32)
            # 原版: 7x7 conv, stride 2, padding 3 -> 针对 224x224
            # 修改版: 3x3 conv, stride 1, padding 1 -> 保持分辨率
            self.backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            # 移除 maxpool，避免信息丢失过快
            self.backbone.maxpool = nn.Identity()
            # 修改为 MLP 投影头 (Linear-BN-ReLU-Linear) 以提升对比学习效果
            self.backbone.fc = nn.Sequential(
                nn.Linear(512, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Linear(512, embed_dim)
            )
            self.use_resnet = True
        else:
            # MNIST (1通道) 继续使用简单 CNN
            self.use_resnet = False
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 14x14 (if 28x28)
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 7x7 (if 28x28)
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.fc = nn.Sequential(
                nn.Linear(128, embed_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_resnet:
            z = self.backbone(x)
        else:
            h = self.conv(x)
            h = h.view(h.size(0), -1)
            z = self.fc(h)
        z = F.normalize(z, dim=1)
        return z


class ResNet18Backbone(nn.Module):
    """32x32 适配版共享 ResNet-18 主干，输出 512 维语义表征 h（L2 归一化）。"""

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.out_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return F.normalize(h, dim=1)


class SharedViewEncoder(nn.Module):
    """共享视觉主干 + 视图独立 MLP 投影头：
    - h (512维): 用于 K-Means 聚类、原型学习与证据学习；
    - z (embed_dim维): 用于跨视图对比学习。
    """

    def __init__(self, backbone: ResNet18Backbone, embed_dim: int = 128):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = backbone.out_dim
        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.BatchNorm1d(self.feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feat_dim, embed_dim),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        h = self.backbone(x)
        z = F.normalize(self.projector(h), dim=1)
        if return_feat:
            return h, z
        return z


class EvidenceHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 10):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, num_classes),
        )
        self.softplus = nn.Softplus()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        e = self.mlp(z)
        e = self.softplus(e) + 1e-6  # 保证证据为正
        return e