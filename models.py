"""
models.py — 模型架構定義模組
Model Architecture Definition Module

本模組定義所有用於表徵分析的深度學習模型架構：
This module defines all deep learning model architectures for representation analysis:
  1. BaselineCNN   — 簡單 CNN 基準模型 (Simple CNN baseline)
  2. VGG16         — 預訓練 VGG16 遷移學習 (Pretrained VGG16 transfer learning)
  3. ResNet18      — 預訓練 ResNet18 遷移學習 (Pretrained ResNet18 transfer learning)
  4. ResNet50      — 預訓練 ResNet50 遷移學習 (Pretrained ResNet50 transfer learning)

所有預訓練模型使用 ImageNet-1K 權重，僅替換最終分類層。
All pretrained models use ImageNet-1K weights with only the final classifier replaced.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    VGG16_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    MobileNet_V2_Weights,
)


# ============================================================================
# 基準 CNN 模型 (Baseline CNN Model)
# ============================================================================

class BaselineCNN(nn.Module):
    """
    簡單的三層 CNN 基準模型，用於與預訓練模型進行對比。
    A simple 3-layer CNN baseline model for comparison with pretrained models.

    架構 (Architecture):
        Conv2d(3→32) → BatchNorm → ReLU → MaxPool(2)
        Conv2d(32→64) → BatchNorm → ReLU → MaxPool(2)
        Conv2d(64→128) → BatchNorm → ReLU → AdaptiveAvgPool(1)
        Flatten → Linear(128 → num_classes)

    此模型從頭開始訓練，不使用任何預訓練權重。
    This model is trained from scratch without any pretrained weights.
    """

    def __init__(self, num_classes: int = 10):
        """
        初始化 BaselineCNN。
        Initialize BaselineCNN.

        Args:
            num_classes: 分類類別數 (Number of output classes)
        """
        super(BaselineCNN, self).__init__()

        # 第一層卷積區塊 (First convolutional block)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 3 通道輸入 → 32 通道 (3ch input → 32ch)
            nn.BatchNorm2d(32),                             # 批次正規化 (Batch normalization)
            nn.ReLU(inplace=True),                          # ReLU 激活函數 (ReLU activation)
            nn.MaxPool2d(kernel_size=2, stride=2),          # 下取樣 2× (Downsample 2×)
        )

        # 第二層卷積區塊 (Second convolutional block)
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 32 → 64 通道 (32 → 64 channels)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # 第三層卷積區塊 (Third convolutional block)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 64 → 128 通道 (64 → 128 channels)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),                        # 全域平均池化 (Global average pooling)
        )

        # 分類頭 (Classification head)
        self.classifier = nn.Sequential(
            nn.Flatten(),                                   # 展平 (Flatten)
            nn.Linear(128, num_classes),                    # 全連接分類層 (Fully connected classifier)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向傳播。
        Forward pass.

        Args:
            x: 輸入影像張量，形狀 (B, 3, H, W) (Input image tensor, shape (B, 3, H, W))

        Returns:
            分類 logits，形狀 (B, num_classes) (Classification logits, shape (B, num_classes))
        """
        x = self.conv1(x)    # (B, 32, H/2, W/2)
        x = self.conv2(x)    # (B, 64, H/4, W/4)
        x = self.conv3(x)    # (B, 128, 1, 1)
        x = self.classifier(x)  # (B, num_classes)
        return x


# ============================================================================
# VGG16 預訓練模型 (Pretrained VGG16 Model)
# ============================================================================

def get_vgg16(num_classes: int) -> nn.Module:
    """
    載入預訓練 VGG16 模型並替換最終分類層。
    Load pretrained VGG16 model and replace the final classification layer.

    使用 ImageNet-1K 預訓練權重，僅修改 classifier 的最後一層
    以適應目標類別數。
    Uses ImageNet-1K pretrained weights; only the last layer of the classifier
    is modified to match the target number of classes.

    Args:
        num_classes: 目標分類類別數 (Target number of classes)

    Returns:
        修改後的 VGG16 模型 (Modified VGG16 model)
    """
    # 載入帶有 ImageNet-1K 預訓練權重的 VGG16
    # Load VGG16 with ImageNet-1K pretrained weights
    model = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)

    # 取得原始分類器最後一層的輸入特徵數
    # Get the input features of the original classifier's last layer
    in_features = model.classifier[-1].in_features  # 4096

    # 替換最後一層全連接層 (Replace the last fully connected layer)
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    print(f"[INFO] VGG16 已載入，分類層替換為 Linear({in_features}, {num_classes})")
    print(f"[INFO] VGG16 loaded, classifier replaced with Linear({in_features}, {num_classes})")

    return model


# ============================================================================
# ResNet18 預訓練模型 (Pretrained ResNet18 Model)
# ============================================================================

def get_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    載入 ResNet18 模型並替換全連接分類層。
    Load ResNet18 model and replace the fully connected classifier.

    ResNet18 的最終層 `fc` 原始輸出為 1000 類（ImageNet），
    此處替換為指定的目標類別數。
    ResNet18's original `fc` layer outputs 1000 classes (ImageNet);
    here it is replaced with the specified target number of classes.

    Args:
        num_classes: 目標分類類別數 (Target number of classes)
        pretrained: 是否載入 ImageNet 預訓練權重 (Whether to load ImageNet pretrained weights)

    Returns:
        修改後的 ResNet18 模型 (Modified ResNet18 model)
    """
    if pretrained:
        model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        weight_info = "ImageNet-1K Pretrained"
    else:
        model = models.resnet18(weights=None)
        weight_info = "Scratch"

    # 取得全連接層的輸入特徵數 (Get input features of the fc layer)
    in_features = model.fc.in_features  # 512

    # 替換全連接分類層 (Replace the fully connected classifier)
    model.fc = nn.Linear(in_features, num_classes)

    print(f"[INFO] ResNet18 ({weight_info}) 已載入，fc 層替換為 Linear({in_features}, {num_classes})")

    return model


# ============================================================================
# ResNet50 預訓練模型 (Pretrained ResNet50 Model)
# ============================================================================

def get_resnet50(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    載入 ResNet50 模型並替換全連接分類層。
    Load ResNet50 model and replace the fully connected classifier.

    ResNet50 使用瓶頸(Bottleneck)架構，最終 fc 層輸入維度為 2048。
    ResNet50 uses a Bottleneck architecture; the final fc layer has 2048 input features.

    Args:
        num_classes: 目標分類類別數 (Target number of classes)
        pretrained: 是否載入 ImageNet 預訓練權重 (Whether to load ImageNet pretrained weights)

    Returns:
        修改後的 ResNet50 模型 (Modified ResNet50 model)
    """
    if pretrained:
        model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        weight_info = "ImageNet-1K Pretrained"
    else:
        model = models.resnet50(weights=None)
        weight_info = "Scratch"

    # 取得全連接層的輸入特徵數 (Get input features of the fc layer)
    in_features = model.fc.in_features  # 2048

    # 替換全連接分類層 (Replace the fully connected classifier)
    model.fc = nn.Linear(in_features, num_classes)

    print(f"[INFO] ResNet50 ({weight_info}) 已載入，fc 層替換為 Linear({in_features}, {num_classes})")

    return model


# ============================================================================
# MobileNetV2 模型 (MobileNetV2 Model)
# ============================================================================

def get_mobilenet_v2(num_classes: int, pretrained: bool = True) -> nn.Module:
    """
    載入 MobileNetV2 模型並修改分類層。
    Load MobileNetV2 model and modify the classification layer.

    Args:
        num_classes: 目標分類類別數 (Target number of classes)
        pretrained: 是否使用 ImageNet 預訓練權重 (Whether to use ImageNet pretrained weights)

    Returns:
        修改後的 MobileNetV2 模型 (Modified MobileNetV2 model)
    """
    if pretrained:
        model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        weight_info = "ImageNet-1K Pretrained"
    else:
        model = models.mobilenet_v2(weights=None)
        weight_info = "Scratch"

    # MobileNetV2 的分類層是一個 Sequential, 包含 Dropout 和 Linear
    # The classifier in MobileNetV2 is a Sequential containing Dropout and Linear
    in_features = model.classifier[1].in_features  # 1280

    # 替換分類層 (Replace the classification layer)
    model.classifier[1] = nn.Linear(in_features, num_classes)

    print(f"[INFO] MobileNetV2 ({weight_info}) 已載入，classifier 層替換為 Linear({in_features}, {num_classes})")

    return model



# ============================================================================
# 統一模型取得函式 (Unified Model Retrieval Function)
# ============================================================================

def get_all_models(num_classes: int) -> OrderedDict:
    """
    取得所有模型架構的有序字典。
    Get an OrderedDict of all model architectures.

    回傳的模型順序：BaselineCNN → VGG16 → ResNet18 → ResNet50
    Returned model order: BaselineCNN → VGG16 → ResNet18 → ResNet50

    此函式方便在實驗中統一迭代所有模型。
    This function facilitates uniform iteration over all models in experiments.

    Args:
        num_classes: 目標分類類別數 (Target number of classes)

    Returns:
        OrderedDict，鍵為模型名稱，值為模型實例
        OrderedDict with model names as keys and model instances as values
    """
    print("=" * 60)
    print(f"正在建立所有模型 (num_classes={num_classes})")
    print(f"Building all models (num_classes={num_classes})")
    print("=" * 60)

    all_models = OrderedDict([
        ('BaselineCNN', BaselineCNN(num_classes)),
        ('VGG16', get_vgg16(num_classes)),
        ('MobileNetV2', get_mobilenet_v2(num_classes, pretrained=True)),
        ('ResNet18', get_resnet18(num_classes, pretrained=True)),
        ('ResNet18_Scratch', get_resnet18(num_classes, pretrained=False)),
        ('ResNet50', get_resnet50(num_classes, pretrained=True)),
        ('ResNet50_Scratch', get_resnet50(num_classes, pretrained=False)),
    ])

    # 列印各模型的參數量摘要 (Print parameter count summary for each model)
    print("\n" + "-" * 60)
    print("模型參數量摘要 (Model Parameter Summary)")
    print("-" * 60)
    total_all = 0
    for name, model in all_models.items():
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_all += total_params
        print(f"  {name:15s} | "
              f"總參數: {total_params:>12,} | "
              f"可訓練: {trainable_params:>12,} "
              f"(Total: {total_params:>12,} | Trainable: {trainable_params:>12,})")

    print(f"  {'合計 (Total)':15s} | {total_all:>12,} 參數 (parameters)")
    print("-" * 60)

    return all_models


# ============================================================================
# 模組測試 (Module Test)
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("模型架構測試 (Model Architecture Test)")
    print("=" * 60)

    num_classes = 10
    all_models = get_all_models(num_classes)

    # 使用隨機輸入驗證每個模型的前向傳播
    # Verify forward pass of each model with random input
    dummy_input = torch.randn(2, 3, 224, 224)  # 批次大小 2 (Batch size 2)

    print("\n前向傳播測試 (Forward Pass Test)")
    print("-" * 60)
    for name, model in all_models.items():
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        print(f"  {name:15s} | "
              f"輸入: {list(dummy_input.shape)} → "
              f"輸出: {list(output.shape)} "
              f"(Input: {list(dummy_input.shape)} → Output: {list(output.shape)})")
        assert output.shape == (2, num_classes), \
            f"輸出形狀錯誤 (Output shape mismatch): {output.shape} != (2, {num_classes})"

    print("\n✅ 所有模型前向傳播測試通過 (All model forward pass tests passed)")
