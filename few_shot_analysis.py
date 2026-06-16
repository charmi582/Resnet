"""
few_shot_analysis.py
資料稀缺性與小樣本穩定度分析 / Data Scarcity & Few-Shot Robustness Analysis

模擬真實場景中的資料稀缺問題。逐步減少 SVM 的訓練資料比例
(e.g., 1%, 5%, 10%, 20%, 50%, 100%)，並觀察各層特徵的準確率下降曲線。
驗證淺層特徵在極少資料下是否依然能快速收斂。
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split


def evaluate_few_shot_robustness(
    features_dict, 
    labels, 
    test_size=0.2, 
    ratios=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
    n_runs=5,
    seed=42
):
    """
    評估在不同訓練資料比例下的分類準確率。
    """
    available_layers = list(features_dict.keys())
    all_results = []
    
    print("=" * 60)
    print("資料稀缺性分析開始 / Starting Few-Shot Robustness Analysis")
    print(f"  測試集比例 / Base Test Size: {test_size}")
    print(f"  訓練子集比例 / Train Subset Ratios: {ratios}")
    print(f"  隨機重複次數 / Runs per Ratio: {n_runs}")
    print("=" * 60)
    
    for layer in available_layers:
        features = features_dict[layer]
        print(f"\n[處理中 / Processing] {layer}")
        
        # 步驟 1: 先切分出固定的 Test Set，這能確保所有比例的比較基準完全一致
        # Step 1: Split a fixed Test Set to ensure fair comparison
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, labels, 
            test_size=test_size, 
            random_state=seed, 
            stratify=labels
        )
        
        for ratio in ratios:
            print(f"  -> Ratio: {ratio*100:3.0f}% ", end=" | Runs: ")
            
            run_accuracies = []
            # 針對每個比例，進行 n_runs 次隨機抽樣
            for run_idx in range(n_runs):
                # 改變隨機種子以確保抽到不同子集
                current_seed = seed + run_idx
                
                if ratio == 1.0:
                    # 100% 比例不用抽樣
                    X_train_sub = X_train_full
                    y_train_sub = y_train_full
                else:
                    # 從 full train set 中依比例抽樣子集
                    # 取 remaining 是因為 train_test_split 的 train_size 代表拿出來的比例
                    try:
                        X_train_sub, _, y_train_sub, _ = train_test_split(
                            X_train_full, y_train_full,
                            train_size=ratio,
                            random_state=current_seed,
                            stratify=y_train_full
                        )
                    except ValueError:
                        # 處理當資料太少，無法滿足 stratify 條件時的例外
                        print(f"S", end="")
                        # 退化為不分層抽樣
                        X_train_sub, _, y_train_sub, _ = train_test_split(
                            X_train_full, y_train_full,
                            train_size=ratio,
                            random_state=current_seed
                        )
                
                # 訓練並評估 (線性 SVM 是最適合特徵比較的分類器)
                pipeline = make_pipeline(
                    StandardScaler(), 
                    SVC(kernel='linear', random_state=current_seed)
                )
                try:
                    pipeline.fit(X_train_sub, y_train_sub)
                    acc = pipeline.score(X_test, y_test)
                    run_accuracies.append(acc)
                    print(".", end="")
                except ValueError as e:
                    print(f"E", end="")
                    # 若因類別太少導致失敗，就不計入這回合
                    continue
                
            if not run_accuracies:
                print(" | Acc: NaN (All runs failed)")
                acc_mean, acc_std = np.nan, np.nan
            else:
                acc_mean = np.mean(run_accuracies)
                acc_std = np.std(run_accuracies)
                print(f" | Acc: {acc_mean:.4f} ± {acc_std:.4f}")
            
            all_results.append({
                'Layer': layer,
                'Train Ratio': ratio,
                'Train Ratio %': f"{ratio*100:.0f}%",
                'Accuracy Mean': acc_mean,
                'Accuracy Std': acc_std
            })
            
    results_df = pd.DataFrame(all_results)
    return results_df


def plot_learning_curve(results_df, output_dir='results/plots', model_name=''):
    """
    繪製 Learning Curve (Accuracy vs. Train Ratio)。
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")
    sns.set_context("talk")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 轉換 Ratio 為字串或類別以方便繪圖，這裡我們將其視為連續數值畫折線圖
    palette = sns.color_palette("husl", len(results_df['Layer'].unique()))
    
    for idx, layer in enumerate(results_df['Layer'].unique()):
        layer_data = results_df[results_df['Layer'] == layer]
        ratios = layer_data['Train Ratio'].values
        means = layer_data['Accuracy Mean'].values
        stds = layer_data['Accuracy Std'].values
        
        ax.plot(
            ratios, means, 
            marker='o', 
            markersize=8, 
            linewidth=2.5, 
            label=layer, 
            color=palette[idx]
        )
        # 加上陰影表示 Std
        ax.fill_between(
            ratios, 
            means - stds, 
            means + stds, 
            color=palette[idx], 
            alpha=0.15
        )
        
    title_prefix = f'{model_name} ' if model_name else ''
    ax.set_title(
        f'{title_prefix}Few-Shot Learning Curve (Data Scarcity Robustness)',
        fontsize=16,
        fontweight='bold',
        pad=15
    )
    
    # 將 X 軸設為對數尺度或設定特定的 tick 以更好顯示小比例
    ax.set_xscale('log')
    ax.set_xticks(results_df['Train Ratio'].unique())
    # 設定 x 軸的標籤為整數百分比
    ax.set_xticklabels([f"{x*100:g}%" for x in results_df['Train Ratio'].unique()])
    
    ax.set_xlabel('Percentage of Training Data (Log Scale)', fontsize=13)
    ax.set_ylabel('Test Accuracy', fontsize=13)
    
    ax.legend(
        title='Layer',
        fontsize=11,
        loc='lower right',
        framealpha=0.9
    )
    
    name_prefix = f"{model_name}_" if model_name else ''
    save_path = os.path.join(output_dir, f"{name_prefix}few_shot_learning_curve.png")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[已儲存 / Saved] 小樣本學習曲線圖 / Few-Shot Plot: {save_path}")

