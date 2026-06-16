"""
feature_extractor.py - ResNet 中間層特徵擷取模組 / ResNet Intermediate Layer Feature Extraction Module

本模組利用 PyTorch 的 forward hook 機制，從 ResNet 模型的四個殘差區塊
（layer1–layer4）擷取中間表示，並透過全域平均池化（Global Average Pooling）
將特徵圖壓縮為一維特徵向量，以便後續進行降維分析與分類器評估。

This module uses PyTorch forward hooks to capture intermediate representations
from the four residual blocks (layer1–layer4) of a ResNet model. Features are
compressed via Global Average Pooling into 1-D vectors for downstream
dimensionality reduction and classifier evaluation.
"""

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


# ============================================================
# 模型特徵擷取器類別 / Model Feature Extractor Class
# ============================================================

class FeatureExtractor:
    """
    透過 forward hook 擷取 ResNet 各殘差區塊的中間特徵。
    Extracts intermediate features from ResNet residual blocks via forward hooks.

    Attributes
    ----------
    model : torch.nn.Module
        預訓練或已微調的 ResNet 模型 / Pre-trained or fine-tuned ResNet model.
    model_name : str
        模型名稱，用於記錄 / Model name for logging.
    features : dict[str, torch.Tensor]
        儲存各層 hook 擷取到的特徵 / Stores hooked feature tensors per layer.
    layer_names : list[str]
        目標殘差區塊名稱 / Target residual block names.
    hooks : list[torch.utils.hooks.RemovableHook]
        已註冊的 hook 列表 / List of registered hooks.
    """

    # 四個殘差區塊的對應名稱 / Names for the four residual blocks
    LAYER_NAMES = ['Layer1', 'Layer2', 'Layer3', 'Layer4']

    def __init__(self, model, model_name='ResNet50'):
        """
        初始化特徵擷取器並註冊 forward hooks。
        Initialize the feature extractor and register forward hooks.

        Parameters
        ----------
        model : torch.nn.Module
            ResNet 模型（需具有 layer1–layer4 屬性）。
            A ResNet model (must have layer1–layer4 attributes).
        model_name : str, optional
            模型名稱，預設為 'ResNet50' / Model name, default 'ResNet50'.
        """
        self.model = model
        self.model_name = model_name
        self.features: dict[str, torch.Tensor] = {}
        self.layer_names = self.LAYER_NAMES
        self.hooks = []

        # ---------- 識別目標殘差區塊 / Identify target layers based on model name ----------
        if 'ResNet' in model_name:
            target_layers = [
                model.layer1,
                model.layer2,
                model.layer3,
                model.layer4,
            ]
        elif 'VGG16' in model_name:
            # VGG16 features are in a Sequential. MaxPool outputs are at 4, 9, 16, 23
            target_layers = [
                model.features[4],
                model.features[9],
                model.features[16],
                model.features[23],
            ]
        elif 'MobileNetV2' in model_name:
            # MobileNetV2 features are in a Sequential. We pick blocks 3, 6, 13, 18
            target_layers = [
                model.features[3],
                model.features[6],
                model.features[13],
                model.features[18],
            ]
        else:
            # 預設回退使用 ResNet 的結構 (Fallback to ResNet structure)
            target_layers = [
                model.layer1,
                model.layer2,
                model.layer3,
                model.layer4,
            ]

        # ---------- 註冊 forward hooks / Register forward hooks ----------
        for name, layer in zip(self.layer_names, target_layers):
            hook = layer.register_forward_hook(self._make_hook(name))
            self.hooks.append(hook)

        print(
            f"🔗 已為 {model_name} 註冊 {len(self.hooks)} 個 hook / "
            f"Registered {len(self.hooks)} hooks for {model_name}: "
            f"{self.layer_names}"
        )

    # ------------------------------------------------------------------ #
    # 內部方法：建立 hook 函式 / Internal: create hook closure
    # ------------------------------------------------------------------ #

    def _make_hook(self, layer_name: str):
        """
        建立並回傳一個 hook 函式，將該層輸出存入 self.features。
        Create and return a hook function that stores the layer output.

        Parameters
        ----------
        layer_name : str
            層名稱 / Layer name key for self.features.

        Returns
        -------
        callable
            可供 register_forward_hook 使用的函式 /
            A callable compatible with register_forward_hook.
        """
        def hook_fn(module, input, output):
            # 儲存該層的輸出張量（detach 以避免梯度追蹤）
            # Store the layer output tensor (detach to avoid gradient tracking)
            self.features[layer_name] = output.detach()
        return hook_fn

    # ------------------------------------------------------------------ #
    # 特徵擷取 / Feature Extraction
    # ------------------------------------------------------------------ #

    def extract_features(self, data_loader, device, max_samples=2000):
        """
        從資料集中擷取各層特徵（經 Global Average Pooling 壓縮為 1-D）。
        Extract per-layer features from the dataset, compressed to 1-D via GAP.

        Parameters
        ----------
        data_loader : DataLoader
            資料載入器 / Data loader to iterate over.
        device : torch.device
            運算裝置 / Computation device.
        max_samples : int, optional
            最大取樣數量，預設為 2000 / Maximum number of samples, default 2000.

        Returns
        -------
        tuple[dict[str, np.ndarray], np.ndarray]
            - features_dict: {'Layer1': (N, C1), 'Layer2': (N, C2), ...}
              各層經 GAP 後的特徵向量 / Per-layer GAP-pooled feature vectors.
            - labels: (N,) 對應的標籤陣列 / Corresponding label array.
        """
        self.model.to(device)
        self.model.eval()

        # 各層的特徵暫存列表 / Temporary lists for each layer's features
        collected_features = {name: [] for name in self.layer_names}
        collected_labels = []
        total_collected = 0

        with torch.no_grad():
            for inputs, labels in tqdm(
                data_loader,
                desc=f"📦 擷取 {self.model_name} 特徵 / Extracting {self.model_name} features",
            ):
                batch_size = inputs.size(0)

                # 若已達上限則停止 / Stop if max_samples reached
                if total_collected >= max_samples:
                    break

                # 計算本批次實際需要的樣本數 / Determine how many samples to keep
                remaining = max_samples - total_collected
                if batch_size > remaining:
                    inputs = inputs[:remaining]
                    labels = labels[:remaining]
                    batch_size = remaining

                # 前向傳播（觸發 hooks） / Forward pass (triggers hooks)
                inputs = inputs.to(device)
                _ = self.model(inputs)

                # 對每層的特徵圖做 Global Average Pooling
                # Apply Global Average Pooling to each layer's feature map
                for name in self.layer_names:
                    feat = self.features[name]                         # (B, C, H, W)
                    feat_pooled = F.adaptive_avg_pool2d(feat, 1)       # (B, C, 1, 1)
                    feat_vec = feat_pooled.squeeze(-1).squeeze(-1)     # (B, C)
                    collected_features[name].append(feat_vec.cpu().numpy())

                collected_labels.append(labels.numpy())
                total_collected += batch_size

        # ---------- 合併結果 / Concatenate results ----------
        features_dict = {
            name: np.concatenate(collected_features[name], axis=0)
            for name in self.layer_names
        }
        labels_np = np.concatenate(collected_labels, axis=0)

        # 印出擷取摘要 / Print extraction summary
        print(f"\n✅ {self.model_name} 特徵擷取完成 / Feature extraction complete:")
        print(f"   總樣本數 / Total samples: {labels_np.shape[0]}")
        for name, feat in features_dict.items():
            print(f"   {name}: shape = {feat.shape}")

        return features_dict, labels_np

    # ------------------------------------------------------------------ #
    # 移除 hooks / Remove Hooks
    # ------------------------------------------------------------------ #

    def remove_hooks(self):
        """
        移除所有已註冊的 forward hooks，釋放資源。
        Remove all registered forward hooks to free resources.
        """
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.features.clear()
        print(f"🧹 已移除 {self.model_name} 的所有 hooks / All hooks removed for {self.model_name}")


# ============================================================
# 便捷函式 / Convenience Function
# ============================================================

def extract_all_layer_features(
    model,
    data_loader,
    device,
    model_name='ResNet50',
    max_samples=2000,
):
    """
    一站式擷取 ResNet 各層特徵的便捷函式。
    One-stop convenience function to extract features from all ResNet layers.

    此函式自動建立 ResNetFeatureExtractor、擷取特徵、並清理 hooks。
    Automatically creates a ResNetFeatureExtractor, extracts features,
    and cleans up hooks.

    Parameters
    ----------
    model : torch.nn.Module
        ResNet 模型 / ResNet model.
    data_loader : DataLoader
        資料載入器 / Data loader.
    device : torch.device
        運算裝置 / Computation device.
    model_name : str, optional
        模型名稱，預設為 'ResNet50' / Model name, default 'ResNet50'.
    max_samples : int, optional
        最大取樣數量，預設為 2000 / Maximum number of samples, default 2000.

    Returns
    -------
    tuple[dict[str, np.ndarray], np.ndarray]
        - features_dict: {'Layer1': (N, C1), ..., 'Layer4': (N, C4)}
        - labels: (N,)
    """
    extractor = FeatureExtractor(model, model_name=model_name)

    try:
        features_dict, labels = extractor.extract_features(
            data_loader, device, max_samples=max_samples
        )
    finally:
        # 確保 hooks 一定會被移除 / Ensure hooks are always removed
        extractor.remove_hooks()

    return features_dict, labels
