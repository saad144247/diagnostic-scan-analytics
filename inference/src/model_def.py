import torch
import torch.nn as nn
import torch.nn.functional as F


MODALITY_CLASSES: dict[str, list[str]] = {
    "chest_xray": [
        "Normal Lung Parenchyma",
        "Pneumonia / Consolidation",
        "Pleural Effusion / Opacity",
    ],
    "brain_mri": [
        "Normal Brain Parenchyma",
        "Focal Lesion / Mass Pattern",
        "White Matter / Edema Signal",
    ],
}


class DepthwiseSeparableBlock(nn.Module):
    """Lightweight residual block designed for fast CPU/ONNX medical scan inference."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.dw_conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.pw_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.dw_bn(self.dw_conv(x)))
        out = self.pw_bn(self.pw_conv(out))
        out = out + self.shortcut(x)
        return F.silu(out)


class DiagnosticScanNet(nn.Module):
    """
    Compact CNN backbone with an explicit target spatial feature map (`target_features`)
    so Grad-CAM gradients can be computed cleanly in PyTorch and paired with ONNX Runtime.
    """

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableBlock(64, 128, stride=2),
            DepthwiseSeparableBlock(128, 128, stride=1),
        )
        # Last spatial feature stage used as Grad-CAM target layer (14x14 at 224x224 input)
        self.target_stage = nn.Sequential(
            DepthwiseSeparableBlock(128, 192, stride=2),
            DepthwiseSeparableBlock(192, 192, stride=1),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=0.15),
            nn.Linear(192, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        features = self.target_stage(x)
        logits = self.classifier(features)
        return logits, features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits