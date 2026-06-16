"""
profiling_analysis.py
邊緣運算效能與算力分析 / Inference Profiling & FLOPs Analysis

分析各層次（早期退出點）的計算複雜度（FLOPs）、參數數量（Parameters）與推論延遲（Latency）。
探討提早擷取淺層特徵時，能夠節省多少算力資源。
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from thop import profile
from models import get_all_models

def get_truncated_model(model_name, full_model, layer_idx):
    """
    根據模型名稱與指定層數，建構一個只計算到該層的「截斷模型 (Truncated Model)」。
    Layer_idx 從 1 開始 (1, 2, 3, 4)。
    """
    if model_name == 'ResNet50':
        # ResNet50 的前置層
        base_layers = [
            full_model.conv1,
            full_model.bn1,
            full_model.relu,
            full_model.maxpool
        ]
        if layer_idx >= 1:
            base_layers.append(full_model.layer1)
        if layer_idx >= 2:
            base_layers.append(full_model.layer2)
        if layer_idx >= 3:
            base_layers.append(full_model.layer3)
        if layer_idx >= 4:
            base_layers.append(full_model.layer4)
        return nn.Sequential(*base_layers)
        
    elif model_name == 'VGG16':
        # VGG16 使用 MaxPool 層作為分界 (Indices: 4, 9, 16, 23)
        # 所以 +1 代表包含該 MaxPool 層
        boundaries = [5, 10, 17, 24]
        limit = boundaries[layer_idx - 1]
        features = list(full_model.features.children())[:limit]
        return nn.Sequential(*features)
        
    elif model_name == 'MobileNetV2':
        # MobileNetV2 使用特定的 InvertedResidual Blocks (Indices: 3, 6, 13, 18)
        boundaries = [4, 7, 14, 19]
        limit = boundaries[layer_idx - 1]
        features = list(full_model.features.children())[:limit]
        return nn.Sequential(*features)
        
    else:
        raise ValueError(f"不支援的模型: {model_name}")

def measure_latency(model, input_tensor, device, n_warmup=10, n_iter=50):
    """
    精確測量模型的推論延遲 (單位：毫秒/Batch)。
    """
    model.to(device)
    model.eval()
    input_tensor = input_tensor.to(device)
    
    with torch.no_grad():
        # Warmup
        for _ in range(n_warmup):
            _ = model(input_tensor)
            
        # Synchronization
        if device.type == 'cuda':
            torch.cuda.synchronize()
            
        start_time = time.time()
        for _ in range(n_iter):
            _ = model(input_tensor)
            
        if device.type == 'cuda':
            torch.cuda.synchronize()
            
        end_time = time.time()
        
    avg_latency = (end_time - start_time) / n_iter * 1000.0  # 轉換為 ms
    return avg_latency

def profile_models(device='cuda'):
    """
    對所有模型進行 Profiling，計算 FLOPs, Params, 與 Latency。
    """
    print("=" * 60)
    print("邊緣運算算力分析 (Inference Profiling)")
    print("=" * 60)
    
    num_classes = 10
    all_models = get_all_models(num_classes)
    target_models = ['ResNet50', 'VGG16', 'MobileNetV2']
    
    # 建立輸入張量 (Batch size = 1 用於測量單張影像 FLOPs, Batch=32 用於測量延遲)
    dummy_input_single = torch.randn(1, 3, 224, 224).to(device)
    dummy_input_batch = torch.randn(32, 3, 224, 224).to(device)
    
    results = []
    
    for model_name in target_models:
        print(f"\n[Profiling] {model_name}")
        full_model = all_models[model_name].to(device)
        full_model.eval()
        
        # 1. 測量完整模型的 FLOPs 與 Params
        macs, params = profile(full_model, inputs=(dummy_input_single,), verbose=False)
        flops = macs * 2  # MACs * 2 = FLOPs
        latency = measure_latency(full_model, dummy_input_batch, device)
        
        results.append({
            'Model': model_name,
            'Layer': 'Full Model',
            'FLOPs (G)': flops / 1e9,
            'Params (M)': params / 1e6,
            'Latency (ms/batch32)': latency,
            'FLOPs %': 100.0,
            'Params %': 100.0,
            'Latency %': 100.0
        })
        
        full_flops = flops
        full_params = params
        full_latency = latency
        
        # 2. 測量各個 Early-Exit 點的 FLOPs 與 Params
        for layer_idx in range(1, 5):
            truncated_model = get_truncated_model(model_name, full_model, layer_idx).to(device)
            truncated_model.eval()
            
            macs_trunc, params_trunc = profile(truncated_model, inputs=(dummy_input_single,), verbose=False)
            flops_trunc = macs_trunc * 2
            latency_trunc = measure_latency(truncated_model, dummy_input_batch, device)
            
            results.append({
                'Model': model_name,
                'Layer': f'Layer{layer_idx}',
                'FLOPs (G)': flops_trunc / 1e9,
                'Params (M)': params_trunc / 1e6,
                'Latency (ms/batch32)': latency_trunc,
                'FLOPs %': (flops_trunc / full_flops) * 100.0,
                'Params %': (params_trunc / full_params) * 100.0,
                'Latency %': (latency_trunc / full_latency) * 100.0
            })
            
            print(f"  -> Layer{layer_idx}: FLOPs={flops_trunc/1e9:.2f}G ({flops_trunc/full_flops*100:.1f}%), "
                  f"Params={params_trunc/1e6:.2f}M ({params_trunc/full_params*100:.1f}%), "
                  f"Latency={latency_trunc:.1f}ms ({latency_trunc/full_latency*100:.1f}%)")

    results_df = pd.DataFrame(results)
    
    # 儲存 CSV
    os.makedirs('results/plantvillage', exist_ok=True)
    results_df.to_csv('results/plantvillage/profiling_results.csv', index=False)
    print("\n✅ Profiling 結果已儲存至 results/plantvillage/profiling_results.csv")
    
    return results_df

def plot_profiling_results(results_df, output_dir='results/plantvillage/plots'):
    """
    繪製 Profiling 結果圖表 (例如 FLOPs vs Layer)。
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")
    sns.set_context("talk")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 篩選掉 Full Model 避免 x 軸雜亂（因為 Full Model 的 FLOPs 通常比 Layer4 大一點點而已）
    plot_df = results_df[results_df['Layer'] != 'Full Model'].copy()
    
    # 1. FLOPs %
    sns.barplot(data=plot_df, x='Layer', y='FLOPs %', hue='Model', ax=axes[0])
    axes[0].set_title('Relative FLOPs (Early-Exit vs Full)')
    axes[0].set_ylabel('% of Full Model FLOPs')
    
    # 2. Params %
    sns.barplot(data=plot_df, x='Layer', y='Params %', hue='Model', ax=axes[1])
    axes[1].set_title('Relative Parameters (Early-Exit vs Full)')
    axes[1].set_ylabel('% of Full Model Params')
    
    # 3. Latency %
    sns.barplot(data=plot_df, x='Layer', y='Latency %', hue='Model', ax=axes[2])
    axes[2].set_title('Relative Latency (Early-Exit vs Full)')
    axes[2].set_ylabel('% of Full Model Latency')
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'profiling_analysis_relative.png')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ Profiling 圖表已儲存至 {save_path}")

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = profile_models(device)
    plot_profiling_results(df)
