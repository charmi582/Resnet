import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import pandas as pd
from pathlib import Path
from dataset import get_data_loaders
from models import get_all_models
from train import train_model
from feature_extractor import FeatureExtractor, extract_all_layer_features
from high_dim_analysis import evaluate_high_dim_clustering, plot_high_dim_metrics
from few_shot_analysis import evaluate_few_shot_robustness, plot_learning_curve
from adversarial_experiment import extract_clean_and_adversarial_features, evaluate_adversarial_robustness, plot_adversarial_robustness

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    base_dir = Path("results/plantvillage")
    checkpoint_dir = base_dir / "checkpoints"
    plot_dir = base_dir / "plots"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. 載入資料集
    train_loader, test_loader, class_names = get_data_loaders(
        data_dir="data",
        batch_size=32,
        image_size=224,
        num_classes=10, # plantvillage has 10 classes in this subset
        sample_fraction=1.0
    )

    all_models = get_all_models(num_classes=len(class_names))
    target_models = ['VGG16', 'ResNet50', 'MobileNetV2']

    trained_models = {}

    # 2. 準備模型 (若無 checkpoint 則訓練)
    for name in target_models:
        model = all_models[name]
        ckpt_path = checkpoint_dir / f"{name}_best.pth"
        
        if ckpt_path.exists():
            print(f"[{name}] 找到現有權重，直接載入: {ckpt_path}")
            # The keys might have prefix issues if saved differently, but standard torch.save should work
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            except Exception as e:
                print(f"Warning: load_state_dict failed, using default loading. Error: {e}")
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.to(device)
            trained_models[name] = model
        else:
            print(f"[{name}] 未找到權重，開始訓練...")
            model, _ = train_model(
                model, train_loader, test_loader, device,
                epochs=10, lr=1e-4, save_dir=str(checkpoint_dir)
            )
            # The checkpoint saved is named model.__class__.__name___best.pth
            # Since get_mobilenet_v2 returns a MobileNetV2 class, it might save as MobileNetV2_best.pth
            # So next time it might not match our name 'MobileNetV2'. Let's rename it just in case.
            actual_ckpt = checkpoint_dir / f"{model.__class__.__name__}_best.pth"
            if actual_ckpt.exists() and actual_ckpt != ckpt_path:
                os.rename(actual_ckpt, ckpt_path)
            trained_models[name] = model

    # 3. 執行三個補充實驗
    for model_name, model in trained_models.items():
        print(f"\n{'='*60}")
        print(f"開始執行補充實驗: {model_name}")
        print(f"{'='*60}")
        
        # 實驗 1: 高維度分析 & 實驗 2: 小樣本分析 (需要乾淨特徵)
        print(f"\n--- 擷取乾淨特徵 ({model_name}) ---")
        extractor = FeatureExtractor(model, model_name=model_name)
        features_dict, labels = extractor.extract_features(test_loader, device, max_samples=1000)
        extractor.remove_hooks()
        
        print(f"\n--- 1. 高維原生空間分析 ({model_name}) ---")
        high_dim_df = evaluate_high_dim_clustering(features_dict, labels)
        plot_high_dim_metrics(high_dim_df, output_dir=str(plot_dir), model_name=model_name)
        
        print(f"\n--- 2. 小樣本稀缺性分析 ({model_name}) ---")
        few_shot_df = evaluate_few_shot_robustness(features_dict, labels, test_size=0.2, ratios=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0], n_runs=3) # use 3 runs to save time
        plot_learning_curve(few_shot_df, output_dir=str(plot_dir), model_name=model_name)
        
        # 實驗 3: 對抗性攻擊
        print(f"\n--- 3. 對抗性攻擊分析 ({model_name}) ---")
        epsilon = 0.05
        clean_features, adv_features, adv_labels = extract_clean_and_adversarial_features(
            model, test_loader, device, model_name=model_name, epsilon=epsilon, max_samples=1000
        )
        adv_df = evaluate_adversarial_robustness(
            clean_features, adv_features, adv_labels, test_size=0.2, epsilon=epsilon
        )
        plot_adversarial_robustness(adv_df, output_dir=str(plot_dir), model_name=model_name)

    print("\n✅ 所有補充實驗執行完畢！")

if __name__ == '__main__':
    main()
