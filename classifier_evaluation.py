"""
classifier_evaluation.py
分類器評估模組 / Classifier Evaluation Module

本模組使用傳統機器學習分類器（SVM、隨機森林）評估模型各層特徵的
分類能力，透過 5-Fold Cross Validation 計算精確的效能指標，
並產生層間比較圖表與帶有標準差的結果摘要。
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
import matplotlib.pyplot as plt
import seaborn as sns
import os


def evaluate_with_classifier(
    features,
    labels,
    classifier_type='svm_linear',
    n_splits=5,
    seed=42,
):
    """
    使用 5-Fold Cross Validation 評估特徵的分類表現。
    """
    # ---- 建立分類器 Pipeline ----
    # 包含 StandardScaler 以避免 CV 過程中的 Data Leakage
    if classifier_type == 'svm_linear':
        clf = SVC(kernel='linear', random_state=seed)
    elif classifier_type == 'svm_rbf':
        clf = SVC(kernel='rbf', random_state=seed)
    elif classifier_type == 'random_forest':
        clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    else:
        raise ValueError(f"Unsupported classifier type: {classifier_type}")

    pipeline = make_pipeline(StandardScaler(), clf)

    # 設定 Cross Validation 策略
    cv_strategy = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 評估指標
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision_weighted',
        'recall': 'recall_weighted',
        'f1': 'f1_weighted'
    }

    # 執行 CV
    cv_results = cross_validate(
        pipeline, features, labels,
        cv=cv_strategy, scoring=scoring, n_jobs=-1
    )

    # 計算 Mean 與 Std
    results = {
        'accuracy_mean': np.mean(cv_results['test_accuracy']),
        'accuracy_std': np.std(cv_results['test_accuracy']),
        'precision_mean': np.mean(cv_results['test_precision']),
        'precision_std': np.std(cv_results['test_precision']),
        'recall_mean': np.mean(cv_results['test_recall']),
        'recall_std': np.std(cv_results['test_recall']),
        'f1_mean': np.mean(cv_results['test_f1']),
        'f1_std': np.std(cv_results['test_f1']),
        'classifier_type': classifier_type,
    }

    return results


def evaluate_all_layers(
    features_dict,
    labels,
    class_names=None,
    n_splits=5,
    seed=42,
):
    """
    對所有層的特徵進行 5-Fold 分類器評估。
    """
    classifier_types = ['svm_linear', 'svm_rbf', 'random_forest']
    classifier_display_names = {
        'svm_linear': 'SVM (Linear)',
        'svm_rbf': 'SVM (RBF)',
        'random_forest': 'Random Forest',
    }

    # 定義預期的層名稱順序，支援 VGG16, MobileNetV2, ResNet 等不同命名
    # 若 features_dict 的 keys 是自訂的，就照原順序
    available_layers = list(features_dict.keys())

    all_results = []

    print("=" * 70)
    print("分類器評估開始 / Starting Classifier Evaluation (5-Fold CV)")
    print(f"  層數 / Layers: {len(available_layers)}")
    print(f"  分類器 / Classifiers: {list(classifier_display_names.values())}")
    print("=" * 70)

    for layer_name in available_layers:
        features = features_dict[layer_name]
        print(f"\n[處理中 / Processing] {layer_name}  (維度 / Dim: {features.shape})")

        for clf_type in classifier_types:
            display_name = classifier_display_names[clf_type]
            print(f"  正在評估 / Evaluating: {display_name}...", end=" ", flush=True)

            result = evaluate_with_classifier(
                features=features,
                labels=labels,
                classifier_type=clf_type,
                n_splits=n_splits,
                seed=seed,
            )

            # 記錄到列表中
            all_results.append({
                'Layer': layer_name,
                'Classifier': display_name,
                'Accuracy': result['accuracy_mean'],
                'Accuracy_Std': result['accuracy_std'],
                'Precision': result['precision_mean'],
                'Precision_Std': result['precision_std'],
                'Recall': result['recall_mean'],
                'Recall_Std': result['recall_std'],
                'F1-score': result['f1_mean'],
                'F1-score_Std': result['f1_std'],
            })

            print(f"F1={result['f1_mean']:.4f} ± {result['f1_std']:.4f}")

    results_df = pd.DataFrame(all_results)

    # 建立一個用於列印的格式化 DataFrame (包含 ±)
    print_df = results_df.copy()
    for metric in ['Accuracy', 'Precision', 'Recall', 'F1-score']:
        print_df[metric] = print_df.apply(
            lambda row: f"{row[metric]:.4f} ± {row[f'{metric}_Std']:.4f}", axis=1
        )
        print_df = print_df.drop(columns=[f'{metric}_Std'])

    print("\n" + "=" * 70)
    print("分類器評估結果摘要 / Classifier Evaluation Summary (5-Fold CV)")
    print("=" * 70)
    print(print_df.to_string(index=False))
    print("=" * 70)

    return results_df


def plot_layer_comparison(
    results_df,
    metric='F1-score',
    output_dir='results/plots',
    model_name='',
):
    """
    繪製分組長條圖，並加上標準差誤差棒 (Error Bars)。
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")
    sns.set_context("talk")

    fig, ax = plt.subplots(figsize=(12, 7))

    classifiers = results_df['Classifier'].unique()
    layers = results_df['Layer'].unique()
    
    x = np.arange(len(layers))
    width = 0.8 / len(classifiers)
    
    palette = sns.color_palette("Set2", n_colors=len(classifiers))

    # 手動繪製長條圖以支援自訂 Error Bar (Std)
    for i, clf in enumerate(classifiers):
        clf_data = results_df[results_df['Classifier'] == clf]
        
        # 確保順序一致
        clf_data = clf_data.set_index('Layer').reindex(layers).reset_index()
        
        means = clf_data[metric].values
        stds = clf_data[f'{metric}_Std'].values
        
        pos = x - 0.4 + (i + 0.5) * width
        
        bars = ax.bar(
            pos, means, width, 
            yerr=stds, capsize=5,
            label=clf, color=palette[i], 
            edgecolor='white', linewidth=0.8
        )
        
        # 標註 Mean 值
        for bar, mean_val in zip(bars, means):
            if not np.isnan(mean_val):
                ax.text(
                    bar.get_x() + bar.get_width()/2, 
                    bar.get_height() + 0.02, 
                    f'{mean_val:.3f}', 
                    ha='center', va='bottom', fontsize=8
                )

    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    
    title_prefix = f'{model_name} ' if model_name else ''
    ax.set_title(
        f'{title_prefix}Layer-wise {metric} Comparison (5-Fold CV)',
        fontsize=16,
        fontweight='bold',
        pad=15,
    )
    ax.set_xlabel('Layer', fontsize=13)
    ax.set_ylabel(metric, fontsize=13)

    y_max = results_df[metric].max() + results_df[f'{metric}_Std'].max()
    ax.set_ylim(0, min(y_max * 1.15, 1.05))

    ax.legend(
        title='Classifier',
        title_fontsize=11,
        fontsize=10,
        loc='lower right',
        frameon=True,
        framealpha=0.9,
    )

    metric_clean = metric.lower().replace(' ', '_').replace('-', '_')
    name_prefix = f"{model_name}_" if model_name else ''
    save_path = os.path.join(
        output_dir,
        f"{name_prefix}layer_classifier_comparison_{metric}.png",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"[已儲存 / Saved] 分類器比較圖 / Classifier comparison chart: {save_path}")
