# ResNet 層級特徵表徵分析

**A Layer-wise Representation Analysis of ResNet for Image Classification**

---

## 📋 研究概述

本專案透過層級特徵分析（Layer-wise Representation Analysis），深入探討 ResNet 各層特徵之判別能力與表徵特性。

### 研究問題
- **RQ1**：ResNet 不同層之特徵是否具有顯著不同的分類能力？
- **RQ2**：特徵表徵能力是否隨網路深度增加而提升？
- **RQ3**：中間層特徵是否已具備足夠的類別區分能力？
- **RQ4**：不同層特徵於降維後之聚類效果是否存在顯著差異？

---

## 🚀 快速開始

### 1. 安裝依賴

```bash
pip install -r requirements.txt
```

### 2. 執行實驗（Sample Mode，約 15-30 分鐘）

```bash
python run_experiment.py
```

### 3. 快速測試（Dry-run Mode，約 2-3 分鐘）

```bash
python run_experiment.py --dry-run
```

### 4. 完整實驗

```bash
python run_experiment.py --num-classes 38 --sample-fraction 1.0 --epochs 20
```

---

## 📁 專案結構

```
resnet_representation_analysis/
├── requirements.txt              # 依賴庫
├── dataset.py                    # PlantVillage 資料集載入
├── models.py                     # 模型定義 (CNN, VGG16, ResNet18/50)
├── train.py                      # 模型訓練與評估
├── feature_extractor.py          # 層級特徵擷取 (Hook)
├── dimensionality_reduction.py   # PCA / t-SNE / UMAP
├── classifier_evaluation.py      # SVM / RF 分類評估
├── clustering_evaluation.py      # 聚類品質指標
├── run_experiment.py             # 主實驗流程
├── README.md                     # 本說明
├── results/
│   ├── plots/                    # 所有圖表
│   └── experiment_report.html    # 實驗報告
├── checkpoints/                  # 模型權重
└── data/                         # 資料集快取
```

---

## ⚙️ 命令列參數

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--epochs` | 5 | 訓練 Epoch 數 |
| `--batch-size` | 32 | 批次大小 |
| `--lr` | 1e-4 | 學習率 |
| `--num-classes` | 10 | 類別數（PlantVillage 共 38 類） |
| `--sample-fraction` | 0.1 | 每類抽樣比例 |
| `--max-feature-samples` | 2000 | 特徵擷取最大樣本數 |
| `--dry-run` | False | 快速測試模式 |

---

## 📊 評估指標

### 分類性能
- Accuracy、Precision、Recall、F1-score

### 特徵品質
- Silhouette Score（輪廓係數）
- Davies-Bouldin Index
- Calinski-Harabasz Index

---

## 🔬 比較模型

| 模型 | 說明 |
|------|------|
| BaselineCNN | 3 層卷積 + BatchNorm + GAP |
| VGG16 | 經典深層架構（Pretrained） |
| ResNet18 | 輕量殘差網路（Pretrained） |
| ResNet50 | 深層殘差網路（Pretrained，主研對象） |
