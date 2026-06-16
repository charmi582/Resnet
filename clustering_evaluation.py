"""
clustering_evaluation.py
聚類品質評估模組 / Clustering Quality Evaluation Module

本模組計算聚類品質指標（輪廓係數、Davies-Bouldin 指數、Calinski-Harabasz 指數），
用於衡量 ResNet 各層特徵表示的類別可分離性。
This module computes clustering quality metrics (Silhouette Score,
Davies-Bouldin Index, Calinski-Harabasz Index) to assess class separability
of ResNet layer feature representations.
"""

# 設定 matplotlib 使用非互動式後端，避免 GUI 依賴
# Set matplotlib to use non-interactive backend to avoid GUI dependencies
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os


def compute_clustering_metrics(features, labels):
    """
    計算給定特徵的聚類品質指標。
    Compute clustering quality metrics for the given features.

    Parameters / 參數
    ----------
    features : np.ndarray
        特徵矩陣，形狀為 (N, D)。/ Feature matrix of shape (N, D).
    labels : np.ndarray
        真實類別標籤（用於外部評估）。
        Ground-truth class labels (used for external evaluation).

    Returns / 回傳值
    -------
    dict
        包含以下指標的字典 / Dictionary with the following metrics:
        - 'silhouette': 輪廓係數，範圍 [-1, 1]，越高越好
                        Silhouette Score, range [-1, 1], higher is better
        - 'davies_bouldin': Davies-Bouldin 指數，越低越好
                            Davies-Bouldin Index, lower is better
        - 'calinski_harabasz': Calinski-Harabasz 指數，越高越好
                               Calinski-Harabasz Index, higher is better
    """
    # ---- 特徵標準化 / Feature Standardization ----
    # 標準化可消除不同特徵維度之間的尺度差異，
    # 確保距離計算不受量綱影響。
    # Standardization eliminates scale differences between feature dimensions,
    # ensuring distance computations are not affected by measurement units.
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # ---- 大樣本子採樣 / Large-sample Subsampling ----
    # 當樣本數超過 5000 時，隨機子採樣以提高計算效率，
    # 特別是 Silhouette Score 的時間複雜度為 O(N²)。
    # When sample count exceeds 5000, randomly subsample for efficiency,
    # especially since Silhouette Score has O(N²) time complexity.
    n_samples = features_scaled.shape[0]
    max_samples = 5000

    if n_samples > max_samples:
        print(f"    [子採樣 / Subsampling] {n_samples} -> {max_samples} 樣本 / samples")
        rng = np.random.RandomState(42)
        indices = rng.choice(n_samples, size=max_samples, replace=False)
        features_scaled = features_scaled[indices]
        labels_sub = labels[indices]
    else:
        labels_sub = labels

    # ---- 計算聚類指標 / Compute Clustering Metrics ----

    # 輪廓係數：衡量樣本與自身群集的相似度 vs 與最近群集的相似度
    # Silhouette Score: measures how similar a sample is to its own cluster
    # versus the nearest neighboring cluster
    sil_score = silhouette_score(features_scaled, labels_sub)

    # Davies-Bouldin 指數：衡量群集間的分離度與群集內的緊密度之比
    # Davies-Bouldin Index: ratio of within-cluster scatter to
    # between-cluster separation
    db_score = davies_bouldin_score(features_scaled, labels_sub)

    # Calinski-Harabasz 指數（方差比準則）：群集間方差與群集內方差之比
    # Calinski-Harabasz Index (Variance Ratio Criterion): ratio of
    # between-cluster variance to within-cluster variance
    ch_score = calinski_harabasz_score(features_scaled, labels_sub)

    return {
        'silhouette': sil_score,
        'davies_bouldin': db_score,
        'calinski_harabasz': ch_score,
    }


def evaluate_all_layers(features_dict, labels):
    """
    對所有層的特徵計算聚類品質指標。
    Compute clustering quality metrics for features from all layers.

    Parameters / 參數
    ----------
    features_dict : dict
        以層名稱為鍵、特徵矩陣 (N, D) 為值的字典。
        Dictionary mapping layer names to feature matrices of shape (N, D).
    labels : np.ndarray
        類別標籤陣列。/ Array of class labels.

    Returns / 回傳值
    -------
    pd.DataFrame
        包含所有聚類指標的 DataFrame，欄位為：
        ['Layer', 'Silhouette Score', 'Davies-Bouldin Index',
         'Calinski-Harabasz Index']
        DataFrame with all clustering metrics. Columns:
        ['Layer', 'Silhouette Score', 'Davies-Bouldin Index',
         'Calinski-Harabasz Index']
    """
    # 定義預期的層名稱順序 / Define expected layer name order
    layer_names = ['Layer1', 'Layer2', 'Layer3', 'Layer4']
    available_layers = [l for l in layer_names if l in features_dict]
    if not available_layers:
        available_layers = list(features_dict.keys())

    all_results = []

    print("=" * 65)
    print("聚類品質評估開始 / Starting Clustering Quality Evaluation")
    print(f"  層數 / Layers: {len(available_layers)}")
    print("=" * 65)

    for layer_name in available_layers:
        features = features_dict[layer_name]
        print(f"\n[處理中 / Processing] {layer_name}  "
              f"(特徵維度 / Feature dim: {features.shape})")

        metrics = compute_clustering_metrics(features, labels)

        all_results.append({
            'Layer': layer_name,
            'Silhouette Score': metrics['silhouette'],
            'Davies-Bouldin Index': metrics['davies_bouldin'],
            'Calinski-Harabasz Index': metrics['calinski_harabasz'],
        })

        # 印出各指標結果 / Print individual metric results
        print(f"    輪廓係數 / Silhouette:        {metrics['silhouette']:.4f}")
        print(f"    Davies-Bouldin:               {metrics['davies_bouldin']:.4f}")
        print(f"    Calinski-Harabasz:            {metrics['calinski_harabasz']:.2f}")

    # 建立 DataFrame 並輸出摘要 / Create DataFrame and print summary
    results_df = pd.DataFrame(all_results)

    print("\n" + "=" * 65)
    print("聚類品質評估結果摘要 / Clustering Quality Evaluation Summary")
    print("=" * 65)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 65)

    return results_df


def plot_clustering_metrics(results_df, output_dir='results/plots', model_name=''):
    """
    繪製聚類品質指標的視覺化圖表，三個指標分別顯示在三個子圖中。
    Plot clustering quality metrics visualization with three metrics
    displayed in separate subplots.

    Parameters / 參數
    ----------
    results_df : pd.DataFrame
        evaluate_all_layers 回傳的結果 DataFrame。
        Results DataFrame returned by evaluate_all_layers.
    output_dir : str, optional
        圖片輸出目錄。預設為 'results/plots'。
        Output directory for the plot. Default is 'results/plots'.
    """
    # 確保輸出目錄存在 / Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # 設定乾淨的視覺風格 / Set a clean visual style
    sns.set_style("whitegrid")
    sns.set_context("talk")

    # 定義三個指標及其相關屬性
    # Define the three metrics and their display properties
    metrics_config = [
        {
            'column': 'Silhouette Score',
            'color': '#2196F3',       # 材質設計藍 / Material Design Blue
            'marker': 'o',
            'annotation_fmt': '{:.4f}',
            'description': '越高越好 / Higher is better',
        },
        {
            'column': 'Davies-Bouldin Index',
            'color': '#FF5722',       # 材質設計深橙 / Material Design Deep Orange
            'marker': 's',
            'annotation_fmt': '{:.4f}',
            'description': '越低越好 / Lower is better',
        },
        {
            'column': 'Calinski-Harabasz Index',
            'color': '#4CAF50',       # 材質設計綠 / Material Design Green
            'marker': 'D',
            'annotation_fmt': '{:.1f}',
            'description': '越高越好 / Higher is better',
        },
    ]

    # 建立 1×3 的子圖佈局 / Create 1×3 subplot layout
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 設定總標題 / Set overall figure title
    title_prefix = f'{model_name} ' if model_name else ''
    fig.suptitle(
        f'{title_prefix}Clustering Quality Metrics Across Layers',
        fontsize=18,
        fontweight='bold',
        y=1.02,
    )

    layers = results_df['Layer'].tolist()

    for idx, (ax, config) in enumerate(zip(axes, metrics_config)):
        values = results_df[config['column']].values

        # 繪製折線圖和標記點 / Plot line with markers
        ax.plot(
            layers,
            values,
            color=config['color'],
            marker=config['marker'],
            markersize=10,
            linewidth=2.5,
            markerfacecolor='white',
            markeredgewidth=2.5,
            markeredgecolor=config['color'],
            zorder=5,
        )

        # 在每個資料點上方標註數值 / Annotate values above each data point
        for i, (layer, value) in enumerate(zip(layers, values)):
            # 動態調整標註位置，避免與線條重疊
            # Dynamically adjust annotation position to avoid overlap with line
            y_offset = (max(values) - min(values)) * 0.08 if max(values) != min(values) else 0.01
            ax.annotate(
                config['annotation_fmt'].format(value),
                xy=(i, value),
                xytext=(0, 12),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=9,
                fontweight='bold',
                color=config['color'],
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor='white',
                    edgecolor=config['color'],
                    alpha=0.8,
                ),
            )

        # 設定子圖標題與軸標籤 / Set subplot title and axis labels
        ax.set_title(
            config['column'],
            fontsize=13,
            fontweight='bold',
            pad=10,
        )
        ax.set_xlabel('Layer', fontsize=11)
        ax.set_ylabel(config['column'], fontsize=11)

        # 添加指標方向說明 / Add metric direction note
        ax.text(
            0.98, 0.02,
            config['description'],
            transform=ax.transAxes,
            fontsize=8,
            ha='right',
            va='bottom',
            style='italic',
            color='gray',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7),
        )

        # 調整 Y 軸範圍，留出標註空間
        # Adjust Y-axis range to accommodate annotations
        y_range = max(values) - min(values) if max(values) != min(values) else abs(max(values)) * 0.1
        y_pad = y_range * 0.25
        ax.set_ylim(min(values) - y_pad, max(values) + y_pad)

        # 設定網格線樣式 / Configure grid line style
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
        ax.set_axisbelow(True)

    # 儲存圖表 / Save the plot
    name_prefix = f"{model_name}_" if model_name else ''
    save_path = os.path.join(output_dir, f"{name_prefix}clustering_metrics.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"[已儲存 / Saved] 聚類指標圖表 / Clustering metrics chart: {save_path}")
