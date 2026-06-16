"""
dataset.py — PlantVillage 資料集載入模組
PlantVillage Dataset Loading Module

本模組負責載入 PlantVillage 植物病害影像資料集，支援兩種方式：
This module handles loading the PlantVillage plant disease image dataset via two approaches:
  1. 從 HuggingFace datasets 載入真實資料 (Primary: load from HuggingFace datasets)
  2. 若載入失敗則使用合成資料作為替代 (Fallback: synthetic/mock data)

主要功能 (Main Features):
  - 支援類別數限制與取樣比例控制 (Class count limiting & sampling fraction control)
  - 訓練/測試集分層抽樣分割 (Stratified train/test splitting)
  - 標準影像增強管線 (Standard image augmentation pipeline)
"""

import os
import warnings
import random
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from collections import defaultdict


# ============================================================================
# 影像前處理管線 (Image Preprocessing Pipelines)
# ============================================================================

class AddGaussianNoise(object):
    """加入高斯雜訊的 Transform"""
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean
        
    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


def get_train_transforms(image_size: int = 224, corruption: str = None) -> transforms.Compose:
    """
    取得訓練集的資料增強管線。
    Get the data augmentation pipeline for the training set.

    包含隨機水平翻轉和隨機旋轉以增加資料多樣性。
    Includes random horizontal flip and random rotation to increase data diversity.

    Args:
        image_size: 目標影像尺寸 (Target image size)
        corruption: 是否加入雜訊 ('noise', 'cutout')

    Returns:
        torchvision.transforms.Compose 組合變換
    """
    t = [
        transforms.Resize((image_size, image_size)),   # 調整至統一尺寸 (Resize to uniform dimensions)
        transforms.RandomHorizontalFlip(p=0.5),        # 隨機水平翻轉 (Random horizontal flip)
        transforms.RandomRotation(15),                  # 隨機旋轉 ±15 度 (Random rotation ±15 degrees)
        transforms.ToTensor(),                          # 轉換為張量 (Convert to tensor)
        transforms.Normalize(                           # ImageNet 標準化 (ImageNet normalization)
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ]
    if corruption == 'noise':
        t.append(AddGaussianNoise(0., 0.5))
    elif corruption == 'cutout':
        t.append(transforms.RandomErasing(p=1.0, scale=(0.1, 0.3), value=0))
        
    return transforms.Compose(t)


def get_test_transforms(image_size: int = 224, corruption: str = None) -> transforms.Compose:
    """
    取得測試集的前處理管線（不含資料增強）。
    Get the preprocessing pipeline for the test set (no augmentation).

    Args:
        image_size: 目標影像尺寸 (Target image size)
        corruption: 是否加入雜訊 ('noise', 'cutout')

    Returns:
        torchvision.transforms.Compose 組合變換
    """
    t = [
        transforms.Resize((image_size, image_size)),   # 調整至統一尺寸 (Resize to uniform dimensions)
        transforms.ToTensor(),                          # 轉換為張量 (Convert to tensor)
        transforms.Normalize(                           # ImageNet 標準化 (ImageNet normalization)
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ]
    if corruption == 'noise':
        t.append(AddGaussianNoise(0., 0.5))
    elif corruption == 'cutout':
        t.append(transforms.RandomErasing(p=1.0, scale=(0.1, 0.3), value=0))
        
    return transforms.Compose(t)


# ============================================================================
# HuggingFace 資料集包裝器 (HuggingFace Dataset Wrapper)
# ============================================================================

class HFPlantVillageDataset(Dataset):
    """
    HuggingFace PlantVillage 資料集的 PyTorch Dataset 包裝器。
    PyTorch Dataset wrapper for the HuggingFace PlantVillage dataset.

    將 HuggingFace datasets 格式的資料轉換為 PyTorch 可用的格式，
    並套用指定的影像變換。
    Converts HuggingFace datasets format to PyTorch-compatible format
    and applies specified image transforms.
    """

    def __init__(
        self,
        images: List,
        labels: List[int],
        transform: Optional[transforms.Compose] = None
    ):
        """
        初始化資料集。
        Initialize the dataset.

        Args:
            images:    PIL 影像列表 (List of PIL images)
            labels:    對應的類別標籤列表 (Corresponding class label list)
            transform: 影像變換管線 (Image transformation pipeline)
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        """回傳資料集大小 (Return dataset size)"""
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        取得單一樣本。
        Get a single sample.

        Args:
            idx: 樣本索引 (Sample index)

        Returns:
            (image_tensor, label) 元組
        """
        image = self.images[idx]
        label = self.labels[idx]

        # 確保影像為 RGB 格式 (Ensure image is in RGB format)
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.uint8(image))
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # 套用影像變換 (Apply image transforms)
        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ============================================================================
# 模擬資料集（後備方案）(Mock Dataset — Fallback)
# ============================================================================

class MockPlantVillageDataset(Dataset):
    """
    模擬 PlantVillage 資料集，用於在無法載入真實資料時進行測試。
    Mock PlantVillage dataset for testing when real data is unavailable.

    生成隨機 224×224 RGB 影像，共 10 個類別，每類 100 張。
    Generates random 224×224 RGB images with 10 classes, 100 samples per class.
    """

    # 模擬類別名稱 (Mock class names)
    MOCK_CLASS_NAMES = [
        'Apple___Apple_scab',
        'Apple___Black_rot',
        'Apple___Cedar_apple_rust',
        'Apple___healthy',
        'Corn___Cercospora_leaf_spot',
        'Corn___Common_rust',
        'Corn___Northern_Leaf_Blight',
        'Corn___healthy',
        'Grape___Black_rot',
        'Grape___healthy',
    ]

    def __init__(
        self,
        num_classes: int = 10,
        samples_per_class: int = 100,
        image_size: int = 224,
        transform: Optional[transforms.Compose] = None,
        seed: int = 42,
    ):
        """
        初始化模擬資料集。
        Initialize mock dataset.

        Args:
            num_classes:       類別數量 (Number of classes)
            samples_per_class: 每類樣本數 (Samples per class)
            image_size:        影像尺寸 (Image size)
            transform:         影像變換管線 (Image transformation pipeline)
            seed:              隨機種子，確保可重現性 (Random seed for reproducibility)
        """
        super().__init__()
        self.num_classes = min(num_classes, len(self.MOCK_CLASS_NAMES))
        self.samples_per_class = samples_per_class
        self.image_size = image_size
        self.transform = transform

        # 使用固定隨機種子生成合成影像 (Generate synthetic images with fixed seed)
        rng = np.random.RandomState(seed)
        self.images = []
        self.labels = []

        for cls_idx in range(self.num_classes):
            for _ in range(self.samples_per_class):
                # 為每個類別生成具有不同色調偏移的隨機影像
                # Generate random images with different hue offsets per class
                base_color = np.array([
                    (cls_idx * 25) % 256,
                    (cls_idx * 50 + 100) % 256,
                    (cls_idx * 75 + 50) % 256,
                ], dtype=np.uint8)
                noise = rng.randint(0, 60, (image_size, image_size, 3), dtype=np.uint8)
                img_array = np.clip(base_color + noise, 0, 255).astype(np.uint8)
                self.images.append(Image.fromarray(img_array))
                self.labels.append(cls_idx)

        self.class_names = self.MOCK_CLASS_NAMES[:self.num_classes]

    def __len__(self) -> int:
        """回傳資料集大小 (Return dataset size)"""
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        取得單一樣本。
        Get a single sample.

        Args:
            idx: 樣本索引 (Sample index)

        Returns:
            (image_tensor, label) 元組
        """
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ============================================================================
# 主要資料載入函式 (Main Data Loading Function)
# ============================================================================

def _load_from_huggingface(
    num_classes: Optional[int],
    sample_fraction: float,
    seed: int,
) -> Tuple[List, List[int], List[str]]:
    """
    從 HuggingFace datasets 載入 PlantVillage 資料集。
    Load PlantVillage dataset from HuggingFace datasets.

    Args:
        num_classes:     限制使用的類別數，None 表示使用所有類別
                         (Limit number of classes; None = use all)
        sample_fraction: 每類取樣比例，1.0 表示使用全部
                         (Sampling fraction per class; 1.0 = use all)
        seed:            隨機種子 (Random seed)

    Returns:
        (images, labels, class_names) 元組
    """
    from datasets import load_dataset

    print("[INFO] 正在從 HuggingFace 載入 PlantVillage 資料集...")
    print("[INFO] Loading PlantVillage dataset from HuggingFace...")

    ds = load_dataset('mohanty/PlantVillage', 'color')
    train_split = ds['train']

    # 取得類別名稱 (Get class names)
    all_class_names = train_split.features['label'].names
    print(f"[INFO] 資料集共有 {len(all_class_names)} 個類別 "
          f"(Dataset has {len(all_class_names)} classes)")

    # 限制類別數量 (Limit number of classes)
    if num_classes is not None and num_classes < len(all_class_names):
        selected_classes = list(range(num_classes))
        class_names = [all_class_names[i] for i in selected_classes]
        print(f"[INFO] 已選擇前 {num_classes} 個類別 "
              f"(Selected first {num_classes} classes)")
    else:
        selected_classes = None  # 使用所有類別 (Use all classes)
        class_names = list(all_class_names)

    # 按類別分組收集樣本 (Group samples by class)
    class_to_indices = defaultdict(list)
    for i in range(len(train_split)):
        label = train_split[i]['label']
        if selected_classes is None or label in selected_classes:
            class_to_indices[label].append(i)

    # 按比例取樣 (Subsample by fraction)
    rng = random.Random(seed)
    sampled_indices = []

    for cls_label, indices in sorted(class_to_indices.items()):
        if sample_fraction < 1.0:
            k = max(1, int(len(indices) * sample_fraction))
            sampled = rng.sample(indices, k)
        else:
            sampled = indices
        sampled_indices.extend(sampled)
        print(f"  類別 {cls_label} ({class_names[cls_label] if cls_label < len(class_names) else '?'}): "
              f"原始 {len(indices)} 張 → 取樣 {len(sampled)} 張 "
              f"(Original {len(indices)} → Sampled {len(sampled)})")

    # 建立重新映射的標籤（若限制了類別數）
    # Build remapped labels (if class count was limited)
    if selected_classes is not None:
        label_remap = {old: new for new, old in enumerate(selected_classes)}
    else:
        label_remap = None

    # 收集影像與標籤 (Collect images and labels)
    images = []
    labels = []
    for idx in sampled_indices:
        sample = train_split[idx]
        img = sample['image']
        lbl = sample['label']
        if label_remap is not None:
            lbl = label_remap[lbl]
        images.append(img)
        labels.append(lbl)

    print(f"[INFO] 共載入 {len(images)} 張影像 (Total loaded: {len(images)} images)")

    return images, labels, class_names


def _stratified_split(
    images: List,
    labels: List[int],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List, List[int], List, List[int]]:
    """
    對資料進行分層抽樣分割為訓練集和測試集。
    Perform stratified split of data into train and test sets.

    確保每個類別在訓練集和測試集中的比例一致。
    Ensures each class has consistent proportions in train and test sets.

    Args:
        images:     影像列表 (List of images)
        labels:     標籤列表 (List of labels)
        test_ratio: 測試集比例 (Test set ratio)
        seed:       隨機種子 (Random seed)

    Returns:
        (train_images, train_labels, test_images, test_labels) 元組
    """
    rng = random.Random(seed)

    # 按類別分組 (Group by class)
    class_to_indices = defaultdict(list)
    for i, label in enumerate(labels):
        class_to_indices[label].append(i)

    train_indices = []
    test_indices = []

    for cls_label in sorted(class_to_indices.keys()):
        indices = class_to_indices[cls_label]
        rng.shuffle(indices)
        split_point = max(1, int(len(indices) * (1 - test_ratio)))
        train_indices.extend(indices[:split_point])
        test_indices.extend(indices[split_point:])

    # 打亂順序 (Shuffle order)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_images = [images[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    test_images = [images[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]

    return train_images, train_labels, test_images, test_labels


def get_data_loaders(
    data_dir: str = './data',
    batch_size: int = 32,
    image_size: int = 224,
    num_classes: Optional[int] = None,
    sample_fraction: float = 0.1,
    seed: int = 42,
    corruption: str = None,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    取得 PlantVillage 資料集的訓練與測試 DataLoader。
    Get train and test DataLoaders for the PlantVillage dataset.

    優先嘗試從 HuggingFace 載入真實資料，若失敗則使用模擬資料。
    Attempts to load real data from HuggingFace first; falls back to mock data on failure.

    Args:
        data_dir:        資料快取目錄 (Data cache directory)
        batch_size:      批次大小 (Batch size)
        image_size:      目標影像尺寸 (Target image size)
        num_classes:     限制類別數量，None 使用全部 (Limit classes; None = all)
        sample_fraction: 每類取樣比例 (Per-class sampling fraction)
        seed:            隨機種子 (Random seed)
        corruption:      雜訊類型 ('noise', 'cutout', None)

    Returns:
        (train_loader, test_loader, class_names) 元組
        - train_loader: 訓練集 DataLoader
        - test_loader:  測試集 DataLoader
        - class_names:  類別名稱列表 (List of class name strings)
    """
    # 設定隨機種子以確保可重現性 (Set random seeds for reproducibility)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # 建立影像變換管線 (Build image transformation pipelines)
    train_transform = get_train_transforms(image_size, corruption)
    test_transform = get_test_transforms(image_size, corruption)

    use_mock = False

    # === 嘗試從 HuggingFace 載入 (Try loading from HuggingFace) ===
    try:
        images, labels, class_names = _load_from_huggingface(
            num_classes=num_classes,
            sample_fraction=sample_fraction,
            seed=seed,
        )

        # 分層分割為 80% 訓練 / 20% 測試
        # Stratified split into 80% train / 20% test
        train_images, train_labels, test_images, test_labels = _stratified_split(
            images, labels, test_ratio=0.2, seed=seed
        )

        print(f"[INFO] 訓練集: {len(train_images)} 張, 測試集: {len(test_images)} 張")
        print(f"[INFO] Train set: {len(train_images)}, Test set: {len(test_images)}")

        # 建立 PyTorch Dataset (Create PyTorch Datasets)
        train_dataset = HFPlantVillageDataset(train_images, train_labels, transform=train_transform)
        test_dataset = HFPlantVillageDataset(test_images, test_labels, transform=test_transform)

    except ImportError:
        warnings.warn(
            "[WARNING] 'datasets' 函式庫未安裝，將使用模擬資料集。\n"
            "[WARNING] 'datasets' library not installed. Using mock dataset.",
            UserWarning,
        )
        use_mock = True

    except Exception as e:
        warnings.warn(
            f"[WARNING] 從 HuggingFace 載入資料失敗: {e}\n"
            f"[WARNING] Failed to load from HuggingFace: {e}\n"
            "[WARNING] 將使用模擬資料集 (Falling back to mock dataset).",
            UserWarning,
        )
        use_mock = True

    # === 後備方案：使用模擬資料集 (Fallback: use mock dataset) ===
    if use_mock:
        mock_num_classes = num_classes if num_classes is not None else 10
        print(f"[INFO] 使用模擬資料集: {mock_num_classes} 類別，每類 100 張")
        print(f"[INFO] Using mock dataset: {mock_num_classes} classes, 100 samples per class")

        # 建立完整的模擬資料集 (Create full mock dataset)
        full_mock = MockPlantVillageDataset(
            num_classes=mock_num_classes,
            samples_per_class=100,
            image_size=image_size,
            seed=seed,
        )
        class_names = full_mock.class_names

        # 分層分割 (Stratified split)
        train_images, train_labels, test_images, test_labels = _stratified_split(
            full_mock.images, full_mock.labels, test_ratio=0.2, seed=seed
        )

        train_dataset = HFPlantVillageDataset(train_images, train_labels, transform=train_transform)
        test_dataset = HFPlantVillageDataset(test_images, test_labels, transform=test_transform)

        print(f"[INFO] 模擬資料 — 訓練集: {len(train_dataset)} 張, 測試集: {len(test_dataset)} 張")
        print(f"[INFO] Mock data — Train: {len(train_dataset)}, Test: {len(test_dataset)}")

    # === 建立 DataLoader (Create DataLoaders) ===
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,           # 訓練時打亂順序 (Shuffle during training)
        num_workers=0,          # Windows 相容性 (Windows compatibility)
        pin_memory=True,        # 加速 GPU 傳輸 (Speed up GPU transfer)
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,          # 測試時不打亂 (No shuffle during testing)
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    print(f"[INFO] DataLoader 已建立完成 (DataLoaders created successfully)")
    print(f"  → 類別數: {len(class_names)} (Number of classes: {len(class_names)})")
    print(f"  → 批次大小: {batch_size} (Batch size: {batch_size})")
    print(f"  → 影像尺寸: {image_size}×{image_size} (Image size: {image_size}×{image_size})")

    return train_loader, test_loader, class_names


# ============================================================================
# CIFAR-100 資料集載入 (CIFAR-100 Dataset Loader)
# ============================================================================

from torchvision.datasets import CIFAR100

def get_cifar100_loaders(
    data_dir: str = './data',
    batch_size: int = 32,
    image_size: int = 224,
    num_classes: Optional[int] = None,
    sample_fraction: float = 1.0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    取得 CIFAR-100 資料集的 DataLoader。
    Get train and test DataLoaders for the CIFAR-100 dataset.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    train_transform = get_train_transforms(image_size)
    test_transform = get_test_transforms(image_size)

    train_dataset = CIFAR100(root=data_dir, train=True, download=True, transform=train_transform)
    test_dataset = CIFAR100(root=data_dir, train=False, download=True, transform=test_transform)

    # 處理類別限制與取樣比例
    if num_classes is not None or sample_fraction < 1.0:
        def filter_dataset(dataset, fraction, max_classes):
            from collections import defaultdict
            class_indices = defaultdict(list)
            for idx in range(len(dataset)):
                _, label = dataset[idx]
                class_indices[label].append(idx)
            
            selected_indices = []
            target_classes = list(range(len(dataset.classes)))
            if max_classes is not None:
                target_classes = target_classes[:max_classes]
            
            for c in target_classes:
                indices = class_indices[c]
                num_samples = max(1, int(len(indices) * fraction))
                selected_indices.extend(indices[:num_samples])
            return torch.utils.data.Subset(dataset, selected_indices)
            
        train_dataset = filter_dataset(train_dataset, sample_fraction, num_classes)
        test_dataset = filter_dataset(test_dataset, sample_fraction, num_classes)
        
        # 由於 Subset 無法直接取得 classes 屬性，需要做特別處理
        # 這裡因為 CIFAR100 原生有 classes 屬性，我們在外面重新切片
        
    class_names = CIFAR100(root=data_dir, train=True, download=False).classes
    if num_classes is not None:
        class_names = class_names[:num_classes]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"[INFO] CIFAR-100 DataLoader 已建立完成 (DataLoaders created successfully)")
    print(f"  → 類別數: {len(class_names)} (Number of classes: {len(class_names)})")

    return train_loader, test_loader, class_names


# ============================================================================
# 模組測試 (Module Test)
# ============================================================================

if __name__ == '__main__':
    # 快速測試：載入資料集並驗證形狀
    # Quick test: load dataset and verify shapes
    print("=" * 60)
    print("PlantVillage 資料集載入測試 (Dataset Loading Test)")
    print("=" * 60)

    train_loader, test_loader, class_names = get_data_loaders(
        batch_size=16,
        num_classes=10,
        sample_fraction=0.05,  # 使用 5% 進行快速測試 (Use 5% for quick test)
    )

    print(f"\n類別名稱 (Class names): {class_names}")

    # 取得一個批次進行驗證 (Get one batch for verification)
    images, labels = next(iter(train_loader))
    print(f"\n批次影像形狀 (Batch image shape): {images.shape}")
    print(f"批次標籤形狀 (Batch label shape): {labels.shape}")
    print(f"標籤範圍 (Label range): [{labels.min().item()}, {labels.max().item()}]")
    print(f"影像數值範圍 (Image value range): [{images.min().item():.3f}, {images.max().item():.3f}]")
    print("\n✅ 資料集載入測試通過 (Dataset loading test passed)")
