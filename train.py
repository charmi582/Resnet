"""
train.py - 模型訓練與評估模組 / Model Training and Evaluation Module

本模組提供完整的模型訓練流程，包含：
This module provides a complete model training pipeline, including:
  - 模型訓練（含驗證） / Model training with validation
  - 模型評估（含分類報告與混淆矩陣） / Model evaluation with classification report and confusion matrix
  - 訓練歷程視覺化 / Training history visualization
"""

import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm


# ============================================================
# 訓練函式 / Training Function
# ============================================================

def train_model(
    model,
    train_loader,
    test_loader,
    device,
    epochs=10,
    lr=1e-4,
    save_dir='checkpoints'
):
    """
    訓練模型並追蹤訓練/驗證指標，自動儲存最佳模型。
    Train the model, track train/val metrics, and save the best checkpoint.

    Parameters
    ----------
    model : torch.nn.Module
        待訓練的模型 / The model to train.
    train_loader : DataLoader
        訓練資料載入器 / Training data loader.
    test_loader : DataLoader
        驗證資料載入器 / Validation (test) data loader.
    device : torch.device
        運算裝置（CPU 或 GPU） / Computation device (CPU or GPU).
    epochs : int, optional
        訓練輪數，預設為 10 / Number of training epochs, default 10.
    lr : float, optional
        學習率，預設為 1e-4 / Learning rate, default 1e-4.
    save_dir : str, optional
        模型儲存目錄，預設為 'checkpoints' / Directory to save checkpoints.

    Returns
    -------
    tuple[torch.nn.Module, dict]
        (model, history)
        - model: 載入最佳權重後的模型 / Model loaded with the best weights.
        - history: 包含 'train_loss', 'train_acc', 'val_loss', 'val_acc' 的字典 /
                   Dict with keys 'train_loss', 'train_acc', 'val_loss', 'val_acc'.
    """
    # ---------- 建立儲存目錄 / Create save directory ----------
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # 取得模型名稱 / Get model class name for checkpoint filename
    model_name = model.__class__.__name__
    best_ckpt_path = save_path / f"{model_name}_best.pth"

    # ---------- 損失函式與最佳化器 / Loss function & optimizer ----------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ---------- 歷史紀錄 / History tracking ----------
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
    }
    best_val_acc = 0.0

    # ---------- 訓練迴圈 / Training loop ----------
    model.to(device)

    for epoch in range(1, epochs + 1):
        # ---- 訓練階段 / Training phase ----
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        train_bar = tqdm(
            train_loader,
            desc=f"[Epoch {epoch}/{epochs}] 訓練 Training",
            leave=False,
        )
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # 累計統計 / Accumulate stats
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # 即時顯示 / Live display
            train_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / total:.4f}",
            )

        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total

        # ---- 驗證階段 / Validation phase ----
        val_loss, val_acc = _evaluate_epoch(model, test_loader, criterion, device, epoch, epochs)

        # ---- 記錄歷史 / Record history ----
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # ---- 儲存最佳模型 / Save best model ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt_path)
            print(
                f"  ✅ 最佳模型已儲存 / Best model saved "
                f"(val_acc={val_acc:.4f}) → {best_ckpt_path}"
            )

        # ---- 印出該 epoch 摘要 / Print epoch summary ----
        print(
            f"  Epoch {epoch}/{epochs} │ "
            f"train_loss={epoch_train_loss:.4f}  train_acc={epoch_train_acc:.4f} │ "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
        )

    # ---------- 載入最佳模型權重 / Load best weights ----------
    if best_ckpt_path.exists():
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
        print(f"\n🏆 已載入最佳模型 / Best model loaded from {best_ckpt_path}")

    return model, history


def _evaluate_epoch(model, loader, criterion, device, epoch, total_epochs):
    """
    在驗證集上執行一個 epoch 的評估。
    Run one evaluation epoch on the validation set.

    Returns
    -------
    tuple[float, float]
        (val_loss, val_acc)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    val_bar = tqdm(
        loader,
        desc=f"[Epoch {epoch}/{total_epochs}] 驗證 Validation",
        leave=False,
    )
    with torch.no_grad():
        for inputs, labels in val_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            val_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / total:.4f}",
            )

    return running_loss / total, correct / total


# ============================================================
# 評估函式 / Evaluation Function
# ============================================================

def evaluate_model(model, test_loader, device, class_names):
    """
    在測試集上進行完整評估，產出分類報告與混淆矩陣。
    Perform full evaluation on the test set, producing a classification report
    and confusion matrix.

    Parameters
    ----------
    model : torch.nn.Module
        已訓練好的模型 / Trained model.
    test_loader : DataLoader
        測試資料載入器 / Test data loader.
    device : torch.device
        運算裝置 / Computation device.
    class_names : list[str]
        類別名稱列表 / List of class names.

    Returns
    -------
    dict
        包含以下鍵 / Dict with the following keys:
        - 'accuracy'  : float  — 整體準確率 / Overall accuracy
        - 'precision' : float  — 加權平均精確率 / Weighted average precision
        - 'recall'    : float  — 加權平均召回率 / Weighted average recall
        - 'f1'        : float  — 加權平均 F1 / Weighted average F1-score
        - 'per_class' : dict   — sklearn classification_report(output_dict=True)
        - 'confusion_matrix' : np.ndarray — 混淆矩陣
    """
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="🔍 評估中 / Evaluating"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 分類報告（字典形式） / Classification report as dict
    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # 混淆矩陣 / Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # 組合結果 / Assemble results
    weighted = report_dict.get('weighted avg', {})
    results = {
        'accuracy': report_dict.get('accuracy', 0.0),
        'precision': weighted.get('precision', 0.0),
        'recall': weighted.get('recall', 0.0),
        'f1': weighted.get('f1-score', 0.0),
        'per_class': report_dict,
        'confusion_matrix': cm,
    }

    # 印出摘要 / Print summary
    print(f"\n📊 評估結果 / Evaluation Results")
    print(f"   Accuracy  : {results['accuracy']:.4f}")
    print(f"   Precision : {results['precision']:.4f}")
    print(f"   Recall    : {results['recall']:.4f}")
    print(f"   F1-Score  : {results['f1']:.4f}")

    return results


# ============================================================
# 訓練歷程視覺化 / Training History Visualization
# ============================================================

def plot_training_history(history, model_name, output_dir='results/plots'):
    """
    繪製訓練歷程圖：損失曲線與準確率曲線。
    Plot training history: loss curves (left) and accuracy curves (right).

    Parameters
    ----------
    history : dict
        由 train_model 回傳的歷史字典 / History dict returned by train_model.
    model_name : str
        模型名稱，用於標題與檔名 / Model name for title and filename.
    output_dir : str, optional
        輸出目錄，預設為 'results/plots' / Output directory.
    """
    # 建立輸出目錄 / Create output directory
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history['train_loss']) + 1)

    # 設定 seaborn 風格 / Apply seaborn styling
    sns.set_style("whitegrid")
    sns.set_context("talk", font_scale=0.9)

    # 色彩配置 / Color palette
    color_train = '#2196F3'   # 藍色 / Blue  — 訓練 / Train
    color_val = '#FF5722'     # 橘色 / Orange — 驗證 / Validation

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- 左圖：損失曲線 / Left: Loss curves ----
    ax_loss = axes[0]
    ax_loss.plot(
        epochs, history['train_loss'],
        marker='o', markersize=4, linewidth=2,
        color=color_train, label='Train Loss',
    )
    ax_loss.plot(
        epochs, history['val_loss'],
        marker='s', markersize=4, linewidth=2,
        color=color_val, label='Val Loss',
    )
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.set_title(f'{model_name} — Loss Curves')
    ax_loss.legend(frameon=True, fancybox=True, shadow=True)

    # ---- 右圖：準確率曲線 / Right: Accuracy curves ----
    ax_acc = axes[1]
    ax_acc.plot(
        epochs, history['train_acc'],
        marker='o', markersize=4, linewidth=2,
        color=color_train, label='Train Acc',
    )
    ax_acc.plot(
        epochs, history['val_acc'],
        marker='s', markersize=4, linewidth=2,
        color=color_val, label='Val Acc',
    )
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_title(f'{model_name} — Accuracy Curves')
    ax_acc.legend(frameon=True, fancybox=True, shadow=True)
    ax_acc.set_ylim(0, 1.05)

    plt.tight_layout()

    # 儲存圖檔 / Save figure
    save_file = out_path / f"{model_name}_training_history.png"
    fig.savefig(save_file, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"📈 訓練歷程圖已儲存 / Training history plot saved → {save_file}")
