"""
dimensionality_reduction.py
降維與視覺化模組 / Dimensionality Reduction & Visualization Module

本模組提供多種降維方法（PCA、t-SNE、UMAP），並產生高品質的 2D 散佈圖，
用於視覺化 ResNet 各層的特徵表示。
This module provides multiple dimensionality reduction methods (PCA, t-SNE, UMAP)
and generates high-quality 2D scatter plots to visualize ResNet layer representations.
"""

# 設定 matplotlib 使用非互動式後端，避免 GUI 依賴
# Set matplotlib to use non-interactive backend to avoid GUI dependencies
import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os
from pathlib import Path

# 嘗試匯入 UMAP，若不可用則設為 None
# Try to import UMAP; set to None if unavailable
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


def reduce_features(features, method='pca', n_components=2, random_state=42):
    """
    對高維特徵進行降維處理。
    Perform dimensionality reduction on high-dimensional features.

    Parameters / 參數
    ----------
    features : np.ndarray
        形狀為 (N, D) 的特徵矩陣，N 為樣本數，D 為原始特徵維度。
        Feature matrix of shape (N, D), where N is the number of samples
        and D is the original feature dimensionality.
    method : str, optional
        降維方法，可選 'pca'、'tsne'、'umap'。預設為 'pca'。
        Reduction method: 'pca', 'tsne', or 'umap'. Default is 'pca'.
    n_components : int, optional
        目標維度數。預設為 2。
        Number of target dimensions. Default is 2.
    random_state : int, optional
        隨機種子，確保結果可重現。預設為 42。
        Random seed for reproducibility. Default is 42.

    Returns / 回傳值
    -------
    np.ndarray or None
        降維後的特徵矩陣，形狀為 (N, n_components)；若方法不可用則回傳 None。
        Reduced feature matrix of shape (N, n_components), or None if the
        method is unavailable.
    """
    method = method.lower().strip()

    if method == 'pca':
        # PCA：線性降維，計算速度快，適合初步探索
        # PCA: Linear reduction, fast computation, suitable for initial exploration
        reducer = PCA(n_components=n_components, random_state=random_state)
        reduced = reducer.fit_transform(features)
        return reduced

    elif method == 'tsne':
        # t-SNE：非線性降維，善於保留局部結構，但計算成本較高
        # t-SNE: Non-linear reduction, preserves local structure well but is
        # computationally expensive
        n_samples = features.shape[0]
        perplexity = min(30, max(1, n_samples - 1))
        reducer = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            random_state=random_state,
        )
        reduced = reducer.fit_transform(features)
        return reduced

    elif method == 'umap':
        # UMAP：非線性降維，兼顧全域與局部結構，速度優於 t-SNE
        # UMAP: Non-linear reduction that balances global and local structure,
        # faster than t-SNE
        if not UMAP_AVAILABLE:
            print(
                "[警告 / WARNING] umap-learn 套件未安裝，無法使用 UMAP 降維。"
                " 請執行 `pip install umap-learn` 安裝。"
                " / umap-learn is not installed. UMAP reduction is unavailable."
                " Install with `pip install umap-learn`."
            )
            return None

        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=min(15, max(2, features.shape[0] - 1)),
            min_dist=0.1,
            random_state=random_state,
        )
        reduced = reducer.fit_transform(features)
        return reduced

    else:
        # 不支援的方法名稱
        # Unsupported method name
        raise ValueError(
            f"[錯誤 / ERROR] 不支援的降維方法：'{method}'。"
            f" 請使用 'pca'、'tsne' 或 'umap'。"
            f" / Unsupported method: '{method}'. Use 'pca', 'tsne', or 'umap'."
        )


def plot_feature_scatter(
    reduced_features,
    labels,
    class_names,
    title,
    save_path,
    figsize=(10, 8),
):
    """
    繪製高品質 2D 散佈圖，以視覺化不同類別在降維空間中的分佈。
    Create a high-quality 2D scatter plot to visualize class distributions
    in the reduced feature space.

    Parameters / 參數
    ----------
    reduced_features : np.ndarray
        降維後的特徵，形狀為 (N, 2)。
        Reduced features of shape (N, 2).
    labels : np.ndarray
        每個樣本的類別標籤（整數索引）。
        Class label (integer index) for each sample.
    class_names : list of str
        類別名稱列表，索引對應 labels 中的整數值。
        List of class names; indices correspond to integer values in labels.
    title : str
        圖表標題。/ Plot title.
    save_path : str
        圖片儲存路徑。/ File path to save the plot.
    figsize : tuple, optional
        圖表尺寸，預設為 (10, 8)。/ Figure size. Default is (10, 8).
    """
    # 確保輸出目錄存在 / Ensure the output directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 設定乾淨的白色背景風格 / Set a clean white background style
    sns.set_style("white")
    sns.set_context("notebook")

    fig, ax = plt.subplots(figsize=figsize)

    # 取得足夠數量的高品質調色盤顏色（使用 HUSL 色彩空間）
    # Generate enough high-quality palette colors (using HUSL color space)
    n_classes = len(class_names)
    palette = sns.husl_palette(n_classes, s=0.75, l=0.6)

    # 取得所有不重複的標籤，並依數值排序
    # Get all unique labels sorted numerically
    unique_labels = np.sort(np.unique(labels))

    for idx, label in enumerate(unique_labels):
        mask = labels == label
        # 取得對應的類別名稱；若索引超出範圍則使用 "Class {label}"
        # Get corresponding class name; fall back to "Class {label}" if out of range
        name = class_names[label] if label < len(class_names) else f"Class {label}"
        color = palette[idx % len(palette)]

        ax.scatter(
            reduced_features[mask, 0],
            reduced_features[mask, 1],
            c=[color],
            label=name,
            s=15,        # 小標記尺寸，避免視覺擁擠 / Small markers to reduce clutter
            alpha=0.7,   # 半透明以顯示密度 / Semi-transparent to show density
            edgecolors='none',
        )

    # 設定標題與軸標籤 / Set title and axis labels
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Component 1", fontsize=11)
    ax.set_ylabel("Component 2", fontsize=11)

    # 添加細微的網格線，提高可讀性 / Add subtle grid lines for readability
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)  # 網格線置於資料點下方 / Place grid behind data points

    # 圖例放在圖表外部右側，避免遮擋資料
    # Place legend outside the plot on the right to avoid obscuring data
    ax.legend(
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        borderaxespad=0.,
        fontsize=9,
        frameon=True,
        framealpha=0.9,
        edgecolor='#cccccc',
        markerscale=1.5,
    )

    # 調整佈局並儲存高解析度圖片
    # Adjust layout and save at high resolution
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"  [已儲存 / Saved] {save_path}")


def visualize_all_layers(
    features_dict,
    labels,
    class_names,
    output_dir='results/plots',
    methods=None,
):
    """
    對所有層的特徵進行降維與視覺化，產生完整的圖表集合。
    Perform dimensionality reduction and visualization for all layers,
    generating a complete set of plots.

    Parameters / 參數
    ----------
    features_dict : dict
        以層名稱為鍵、特徵矩陣 (N, D) 為值的字典。
        例如：{'Layer1': array, 'Layer2': array, 'Layer3': array, 'Layer4': array}
        Dictionary mapping layer names to feature matrices of shape (N, D).
        Example: {'Layer1': array, 'Layer2': array, 'Layer3': array, 'Layer4': array}
    labels : np.ndarray
        類別標籤陣列。/ Array of class labels.
    class_names : list of str
        類別名稱列表。/ List of class names.
    output_dir : str, optional
        圖片輸出目錄，預設為 'results/plots'。
        Output directory for plots. Default is 'results/plots'.
    methods : list of str or None, optional
        要使用的降維方法列表。若為 None，則預設使用 ['pca', 'tsne', 'umap']。
        List of reduction methods to use. If None, defaults to
        ['pca', 'tsne', 'umap'].

    Returns / 回傳值
    -------
    dict
        映射 (layer_name, method) -> save_path 的字典，僅包含成功產生的圖表。
        Dictionary mapping (layer_name, method) -> save_path for all
        successfully generated plots.
    """
    # 設定預設降維方法 / Set default reduction methods
    if methods is None:
        methods = ['pca', 'tsne', 'umap']

    # 確保輸出目錄存在 / Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # 儲存成功產生的圖表路徑 / Store paths of successfully generated plots
    result_paths = {}

    # 定義預期的層名稱順序 / Define expected layer name order
    layer_names = ['Layer1', 'Layer2', 'Layer3', 'Layer4']

    # 過濾出 features_dict 中實際存在的層
    # Filter to layers that actually exist in features_dict
    available_layers = [l for l in layer_names if l in features_dict]
    if not available_layers:
        # 若無預期層名，則使用字典中所有的鍵
        # If no expected layer names found, use all keys in the dictionary
        available_layers = list(features_dict.keys())

    total_tasks = len(available_layers) * len(methods)
    current_task = 0

    print("=" * 60)
    print("降維視覺化開始 / Starting Dimensionality Reduction Visualization")
    print(f"  層數 / Layers: {len(available_layers)}")
    print(f"  方法 / Methods: {methods}")
    print(f"  總任務數 / Total tasks: {total_tasks}")
    print("=" * 60)

    for layer_name in available_layers:
        features = features_dict[layer_name]
        print(f"\n[處理中 / Processing] {layer_name}  "
              f"(特徵維度 / Feature dim: {features.shape})")

        for method in methods:
            current_task += 1
            method_upper = method.upper()
            print(f"  ({current_task}/{total_tasks}) "
                  f"正在執行 / Running {method_upper}...")

            # 執行降維 / Perform dimensionality reduction
            reduced = reduce_features(features, method=method)

            if reduced is None:
                # 降維失敗（例如 UMAP 未安裝），跳過此組合
                # Reduction failed (e.g., UMAP not installed), skip this combo
                print(f"    [跳過 / Skipped] {layer_name} - {method_upper}")
                continue

            # 建構圖表標題與儲存路徑
            # Build plot title and save path
            title = f"ResNet50 {layer_name} - {method_upper}"
            save_path = os.path.join(output_dir, f"{layer_name}_{method}.png")

            # 繪製並儲存散佈圖 / Plot and save scatter chart
            plot_feature_scatter(
                reduced_features=reduced,
                labels=labels,
                class_names=class_names,
                title=title,
                save_path=save_path,
            )

            result_paths[(layer_name, method)] = save_path

    print("\n" + "=" * 60)
    print(f"視覺化完成！共產生 {len(result_paths)} 張圖表。")
    print(f"Visualization complete! {len(result_paths)} plots generated.")
    print("=" * 60)

    return result_paths
