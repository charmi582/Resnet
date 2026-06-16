"""
adversarial_experiment.py
對抗性攻擊防禦力測試 / Adversarial Attack Robustness Experiment

測試淺層網路是否對對抗性攻擊 (FGSM) 具有更強的抵抗力。
我們產生對抗樣本並萃取其特徵，比較各層在使用乾淨特徵訓練的 SVM 上，
受到攻擊後的準確率下降幅度。
"""

import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

from feature_extractor import FeatureExtractor


def generate_fgsm_attack(image, epsilon, data_grad):
    """
    產生 FGSM 對抗樣本 / Generate FGSM adversarial sample
    x_adv = x + epsilon * sign(data_grad)
    """
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    # 將像素值截斷回 [0, 1] 範圍（若是標準化過的張量可能不需要，視預處理而定）
    # 但這裡我們的模型輸入通常包含標準化，因此不強制 clip 到 0-1
    return perturbed_image


def extract_clean_and_adversarial_features(
    model, 
    data_loader, 
    device, 
    model_name='ResNet50', 
    epsilon=0.05, 
    max_samples=2000
):
    """
    同時擷取乾淨圖片與 FGSM 攻擊後圖片的特徵。
    """
    model.to(device)
    model.eval()
    
    extractor = FeatureExtractor(model, model_name=model_name)
    layer_names = extractor.layer_names
    
    clean_features = {name: [] for name in layer_names}
    adv_features = {name: [] for name in layer_names}
    collected_labels = []
    
    total_collected = 0
    criterion = nn.CrossEntropyLoss()
    
    # 確保參數不被更新
    for param in model.parameters():
        param.requires_grad = False
        
    print("=" * 60)
    print(f"產生 FGSM 對抗樣本並擷取特徵 (Epsilon: {epsilon})")
    print("=" * 60)
    
    for inputs, labels in tqdm(data_loader, desc=f"📦 {model_name} FGSM Attack"):
        batch_size = inputs.size(0)
        if total_collected >= max_samples:
            break
            
        remaining = max_samples - total_collected
        if batch_size > remaining:
            inputs = inputs[:remaining]
            labels = labels[:remaining]
            batch_size = remaining
            
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        # 允許輸入張量計算梯度
        inputs.requires_grad = True
        
        # 1. 乾淨特徵萃取 (前向傳播)
        outputs = model(inputs)
        
        for name in layer_names:
            feat = extractor.features[name]
            feat_pooled = nn.functional.adaptive_avg_pool2d(feat, 1)
            feat_vec = feat_pooled.squeeze(-1).squeeze(-1)
            clean_features[name].append(feat_vec.detach().cpu().numpy())
            
        # 2. 計算 Loss 並進行反向傳播
        loss = criterion(outputs, labels)
        model.zero_grad()
        loss.backward()
        
        # 3. 取出輸入的梯度並產生對抗樣本
        data_grad = inputs.grad.data
        perturbed_inputs = generate_fgsm_attack(inputs, epsilon, data_grad)
        
        # 4. 對抗特徵萃取 (前向傳播)
        # 注意：此時 extractor 會捕捉新的 hook 輸出
        _ = model(perturbed_inputs)
        
        for name in layer_names:
            feat = extractor.features[name]
            feat_pooled = nn.functional.adaptive_avg_pool2d(feat, 1)
            feat_vec = feat_pooled.squeeze(-1).squeeze(-1)
            adv_features[name].append(feat_vec.detach().cpu().numpy())
            
        collected_labels.append(labels.cpu().numpy())
        total_collected += batch_size

    extractor.remove_hooks()
    
    # 合併結果
    clean_features_dict = {
        name: np.concatenate(clean_features[name], axis=0) for name in layer_names
    }
    adv_features_dict = {
        name: np.concatenate(adv_features[name], axis=0) for name in layer_names
    }
    labels_np = np.concatenate(collected_labels, axis=0)
    
    print(f"✅ 完成！總樣本數: {labels_np.shape[0]}")
    return clean_features_dict, adv_features_dict, labels_np


def evaluate_adversarial_robustness(
    clean_features_dict, 
    adv_features_dict, 
    labels, 
    test_size=0.2, 
    seed=42,
    epsilon=0.05
):
    """
    評估對抗攻擊下的準確率下降。
    用 Clean Features 訓練 SVM，然後分別測試 Clean Test Set 與 Adv Test Set。
    """
    available_layers = list(clean_features_dict.keys())
    all_results = []
    
    for layer in available_layers:
        clean_feat = clean_features_dict[layer]
        adv_feat = adv_features_dict[layer]
        
        # 分割資料：確保同一筆資料在 clean 和 adv 的 test set 對齊
        # Split data: ensure alignment between clean and adv test sets
        indices = np.arange(len(labels))
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=seed, stratify=labels
        )
        
        X_train_clean = clean_feat[train_idx]
        y_train = labels[train_idx]
        
        X_test_clean = clean_feat[test_idx]
        X_test_adv = adv_feat[test_idx]
        y_test = labels[test_idx]
        
        # 訓練模型 (僅使用乾淨的訓練集)
        pipeline = make_pipeline(
            StandardScaler(), 
            SVC(kernel='linear', random_state=seed)
        )
        pipeline.fit(X_train_clean, y_train)
        
        # 測試乾淨準確率
        acc_clean = pipeline.score(X_test_clean, y_test)
        # 測試受攻擊準確率
        acc_adv = pipeline.score(X_test_adv, y_test)
        
        acc_drop = acc_clean - acc_adv
        
        all_results.append({
            'Layer': layer,
            'Epsilon': epsilon,
            'Clean Accuracy': acc_clean,
            'Adversarial Accuracy': acc_adv,
            'Accuracy Drop': acc_drop,
            'Drop %': f"-{(acc_drop / acc_clean)*100 if acc_clean > 0 else 0:.1f}%"
        })
        
    results_df = pd.DataFrame(all_results)
    
    print("\n" + "=" * 60)
    print(f"對抗性攻擊評估結果 (FGSM Epsilon: {epsilon})")
    print("=" * 60)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 60)
    
    return results_df


def plot_adversarial_robustness(results_df, output_dir='results/plots', model_name=''):
    """
    繪製 Accuracy Drop 長條圖，下降越少代表越 Robust。
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")
    sns.set_context("talk")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.barplot(
        data=results_df,
        x='Layer',
        y='Accuracy Drop',
        palette='Reds_r', # 紅色系反轉，越深代表下降越嚴重（假設 Layer 4 下降最多）
        edgecolor='white',
        linewidth=1.2,
        ax=ax
    )
    
    # 標註下降幅度
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=10, padding=3)
        
    epsilon = results_df['Epsilon'].iloc[0]
    
    title_prefix = f'{model_name} ' if model_name else ''
    ax.set_title(
        f'{title_prefix}Adversarial Accuracy Drop (FGSM $\epsilon$={epsilon})',
        fontsize=16,
        fontweight='bold',
        pad=15
    )
    ax.set_xlabel('Layer', fontsize=13)
    ax.set_ylabel('Accuracy Drop (Lower is Better)', fontsize=13)
    
    name_prefix = f"{model_name}_" if model_name else ''
    save_path = os.path.join(output_dir, f"{name_prefix}adversarial_accuracy_drop_eps{epsilon}.png")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[已儲存 / Saved] 對抗性下降圖表 / Adv Plot: {save_path}")

