"""
high_dim_analysis.py
高維度原生空間分析腳本 / High-Dimensional Intrinsic Analysis Script

直接在原生的高維度特徵空間（如 2048 維）中計算 Silhouette Score，
使用 Euclidean 與 Cosine 距離度量，驗證 U 型趨勢是本質物理現象，
而非降維演算法（如 PCA, t-SNE）導致的數學錯覺。
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score


def evaluate_high_dim_clustering(features_dict, labels):
    """
    計算原生高維特徵的 Silhouette Score。
    
    Parameters
    ----------
    features_dict : dict
        層級特徵字典，如 {'Layer1': (N, D), 'Layer2': (N, D), ...}
    labels : np.ndarray
        真實類別標籤 (N,)
        
    Returns
    -------
    pd.DataFrame
        包含層級與分數的資料表
    """
    results = []
    available_layers = list(features_dict.keys())
    
    print("=" * 60)
    print("高維原生空間分析開始 / Starting High-Dim Intrinsic Analysis")
    print("=" * 60)
    
    for layer in available_layers:
        features = features_dict[layer]
        print(f"[處理中 / Processing] {layer} (Dim: {features.shape})", end=" ... ")
        
        # 由於樣本數可能很大，Silhouette 運算為 O(N^2)，若大於 10000 可考慮抽樣
        # 此處預設採用完整運算
        try:
            euclidean_score = silhouette_score(features, labels, metric='euclidean')
            cosine_score = silhouette_score(features, labels, metric='cosine')
            
            results.append({
                'Layer': layer,
                'Metric': 'Euclidean',
                'Silhouette Score': euclidean_score
            })
            results.append({
                'Layer': layer,
                'Metric': 'Cosine',
                'Silhouette Score': cosine_score
            })
            print(f"Euc: {euclidean_score:.4f}, Cos: {cosine_score:.4f}")
        except Exception as e:
            print(f"失敗 (Failed): {e}")
            
    results_df = pd.DataFrame(results)
    print("=" * 60)
    return results_df


def plot_high_dim_metrics(results_df, output_dir='results/plots', model_name=''):
    """
    繪製高維特徵的 Silhouette Score 比較圖。
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")
    sns.set_context("talk")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.barplot(
        data=results_df,
        x='Layer',
        y='Silhouette Score',
        hue='Metric',
        palette='Set1',
        edgecolor='white',
        linewidth=1.2,
        ax=ax
    )
    
    # 標註數值
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=10, padding=3)
        
    title_prefix = f'{model_name} ' if model_name else ''
    ax.set_title(
        f'{title_prefix}High-Dimensional Intrinsic Clustering Quality',
        fontsize=16,
        fontweight='bold',
        pad=15
    )
    ax.set_xlabel('Layer', fontsize=13)
    ax.set_ylabel('Raw Silhouette Score', fontsize=13)
    
    # 調整 Y 軸範圍
    y_max = results_df['Silhouette Score'].max()
    ax.set_ylim(0, min(y_max * 1.2, 1.05) if y_max > 0 else 1.0)
    
    ax.legend(
        title='Distance Metric',
        fontsize=11,
        loc='upper left',
        bbox_to_anchor=(1, 1)
    )
    
    name_prefix = f"{model_name}_" if model_name else ''
    save_path = os.path.join(output_dir, f"{name_prefix}high_dim_silhouette.png")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[已儲存 / Saved] 高維分析圖表 / High-Dim Plot: {save_path}")

