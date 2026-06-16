#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===================================================================
ResNet 層級特徵表徵分析 - 主實驗腳本
Layer-wise Representation Analysis of ResNet - Main Experiment
===================================================================
本腳本串聯完整實驗流程並生成 HTML 互動式報告。
"""

import os
import sys
import json
import time
import argparse
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# ── 確保專案目錄在 Python 路徑中 ──
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))


def setup_directories(base_dir):
    """建立輸出目錄結構 / Create output directory structure"""
    dirs = {
        'results': base_dir / 'results',
        'plots': base_dir / 'results' / 'plots',
        'checkpoints': base_dir / 'checkpoints',
        'data': base_dir / 'data',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def run_experiment(args):
    """
    執行完整實驗流程 / Run the complete experiment pipeline
    """
    import torch
    import matplotlib
    matplotlib.use('Agg')

    from dataset import get_data_loaders, get_cifar100_loaders
    from models import get_all_models, get_resnet18, get_resnet50
    from train import train_model, evaluate_model, plot_training_history
    from feature_extractor import extract_all_layer_features
    from dimensionality_reduction import visualize_all_layers
    from classifier_evaluation import evaluate_all_layers as clf_evaluate
    from classifier_evaluation import plot_layer_comparison
    from clustering_evaluation import evaluate_all_layers as cluster_evaluate
    from clustering_evaluation import plot_clustering_metrics
    from gradcam_analysis import run_gradcam_analysis

    # ── 裝置選擇 ──
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  ResNet 層級特徵表徵分析實驗")
    print(f"  Layer-wise Representation Analysis of ResNet")
    print(f"{'='*60}")
    print(f"  裝置 Device: {device}")
    print(f"  時間 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    base_dir = Path(args.output_dir) / args.dataset
    dirs = setup_directories(base_dir)

    results_collector = {
        'dataset': args.dataset,
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'args': vars(args),
    }

    # ================================================================
    # 第一階段：資料集建立 / Stage 1: Dataset Preparation
    # ================================================================
    print("\n" + "="*50)
    print("📦 第一階段：載入資料集 / Stage 1: Loading Dataset")
    print("="*50)

    if args.dataset == 'cifar100':
        train_loader, test_loader, class_names = get_cifar100_loaders(
            data_dir=str(dirs['data']),
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_classes=args.num_classes,
            sample_fraction=args.sample_fraction,
        )
    else:
        corruption = 'noise' if args.dataset == 'plantvillage_noise' else None
        train_loader, test_loader, class_names = get_data_loaders(
            data_dir=str(dirs['data']),
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_classes=args.num_classes,
            sample_fraction=args.sample_fraction,
            corruption=corruption,
        )
    num_classes = len(class_names)
    print(f"  類別數 Number of classes: {num_classes}")
    print(f"  類別名 Class names: {class_names[:5]}{'...' if len(class_names) > 5 else ''}")
    print(f"  訓練批次數 Train batches: {len(train_loader)}")
    print(f"  測試批次數 Test batches: {len(test_loader)}")
    results_collector['num_classes'] = num_classes
    results_collector['class_names'] = class_names

    # ================================================================
    # 第二階段：模型訓練 / Stage 2: Model Training
    # ================================================================
    print("\n" + "="*50)
    print("🏋️ 第二階段：訓練模型 / Stage 2: Training Models")
    print("="*50)

    all_models = get_all_models(num_classes)
    model_results = {}
    trained_models = {}

    for model_name, model in all_models.items():
        print(f"\n--- 訓練 Training: {model_name} ---")
        model = model.to(device)

        # 訓練模型
        model, history = train_model(
            model, train_loader, test_loader, device,
            epochs=args.epochs, lr=args.lr,
            save_dir=str(dirs['checkpoints']),
        )

        # 評估模型
        metrics = evaluate_model(model, test_loader, device, class_names)

        # 繪製訓練曲線
        plot_training_history(history, model_name, output_dir=str(dirs['plots']))

        model_results[model_name] = {
            'history': history,
            'metrics': metrics,
        }
        trained_models[model_name] = model
        print(f"  ✅ {model_name} 完成 - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")

    results_collector['model_results'] = {
        name: {
            'accuracy': r['metrics']['accuracy'],
            'precision': r['metrics']['precision'],
            'recall': r['metrics']['recall'],
            'f1': r['metrics']['f1'],
        }
        for name, r in model_results.items()
    }

    # ================================================================
    # 第三階段：特徵擷取 / Stage 3: Feature Extraction
    # ================================================================
    print("\n" + "="*50)
    print("🔍 第三階段：擷取層級特徵 / Stage 3: Layer-wise Feature Extraction")
    print("="*50)

    # 對 ResNet18 與 ResNet50 進行特徵擷取
    resnet_features = {}
    for resnet_name in ['ResNet18', 'ResNet50']:
        if resnet_name in trained_models:
            print(f"\n--- 擷取 {resnet_name} 特徵 ---")
            features_dict, labels = extract_all_layer_features(
                trained_models[resnet_name], test_loader, device,
                model_name=resnet_name, max_samples=args.max_feature_samples,
            )
            resnet_features[resnet_name] = {
                'features': features_dict,
                'labels': labels,
            }
            for layer_name, feat in features_dict.items():
                print(f"  {layer_name}: shape = {feat.shape}")

    # ================================================================
    # 第四階段：表徵分析 / Stage 4: Representation Analysis
    # ================================================================
    print("\n" + "="*50)
    print("📊 第四階段：降維可視化 / Stage 4: Dimensionality Reduction & Visualization")
    print("="*50)

    plot_paths = {}
    for resnet_name, data in resnet_features.items():
        print(f"\n--- {resnet_name} 降維分析 ---")
        model_plot_dir = str(dirs['plots'] / resnet_name.lower())
        os.makedirs(model_plot_dir, exist_ok=True)
        paths = visualize_all_layers(
            data['features'], data['labels'], class_names,
            output_dir=model_plot_dir,
            methods=['pca', 'tsne', 'umap'],
        )
        plot_paths[resnet_name] = paths

    # ================================================================
    # 第五階段：分類器評估 / Stage 5: Classifier Evaluation
    # ================================================================
    print("\n" + "="*50)
    print("🎯 第五階段：分類器評估 / Stage 5: Classifier Evaluation")
    print("="*50)

    classifier_results = {}
    for resnet_name, data in resnet_features.items():
        print(f"\n--- {resnet_name} 分類器評估 ---")
        clf_df = clf_evaluate(
            data['features'], data['labels'], class_names,
            test_size=0.2, seed=42,
        )
        classifier_results[resnet_name] = clf_df

        # 繪製比較圖
        for metric in ['F1-score', 'Accuracy']:
            plot_layer_comparison(
                clf_df, metric=metric,
                output_dir=str(dirs['plots']),
                model_name=resnet_name,
            )

    # ================================================================
    # 第六階段：聚類品質評估 / Stage 6: Clustering Quality Evaluation
    # ================================================================
    print("\n" + "="*50)
    print("📈 第六階段：聚類品質指標 / Stage 6: Clustering Quality Metrics")
    print("="*50)

    clustering_results = {}
    for resnet_name, data in resnet_features.items():
        print(f"\n--- {resnet_name} 聚類品質 ---")
        cluster_df = cluster_evaluate(data['features'], data['labels'])
        clustering_results[resnet_name] = cluster_df

        plot_clustering_metrics(
            cluster_df,
            output_dir=str(dirs['plots']),
            model_name=resnet_name,
        )

    # ================================================================
    # 第七階段：Grad-CAM 視覺化分析 / Stage 7: Grad-CAM Analysis
    # ================================================================
    run_gradcam_analysis(trained_models, test_loader, class_names, device, output_dir=str(dirs['plots']))

    # ================================================================
    # 生成 HTML 報告 / Generate HTML Report
    # ================================================================
    print("\n" + "="*50)
    print("📄 生成實驗報告 / Generating Experiment Report")
    print("="*50)

    html_path = generate_html_report(
        results_collector, model_results,
        classifier_results, clustering_results,
        plot_paths, dirs, class_names,
    )
    print(f"\n🎉 實驗完成！報告已生成：{html_path}")
    print(f"   請在瀏覽器中開啟以查看完整報告。")

    return html_path


def generate_html_report(results, model_results, classifier_results,
                         clustering_results, plot_paths, dirs, class_names):
    """
    生成美觀的 HTML 實驗報告 / Generate a beautiful HTML experiment report
    """
    plots_dir = dirs['plots']
    report_path = dirs['results'] / 'experiment_report.html'

    # ── 模型比較表格 ──
    model_table_rows = ""
    for name, r in model_results.items():
        m = r['metrics']
        model_table_rows += f"""
        <tr>
            <td>{name}</td>
            <td>{m['accuracy']:.4f}</td>
            <td>{m['precision']:.4f}</td>
            <td>{m['recall']:.4f}</td>
            <td>{m['f1']:.4f}</td>
        </tr>"""

    # ── 分類器評估表格 ──
    clf_tables_html = ""
    for resnet_name, df in classifier_results.items():
        rows = ""
        for _, row in df.iterrows():
            rows += f"""
            <tr>
                <td>{row['Layer']}</td>
                <td>{row['Classifier']}</td>
                <td>{row['Accuracy']:.4f}</td>
                <td>{row['Precision']:.4f}</td>
                <td>{row['Recall']:.4f}</td>
                <td>{row['F1-score']:.4f}</td>
            </tr>"""
        clf_tables_html += f"""
        <h3>{resnet_name} — 各層特徵分類性能</h3>
        <table>
            <thead><tr>
                <th>Layer</th><th>Classifier</th><th>Accuracy</th>
                <th>Precision</th><th>Recall</th><th>F1-score</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>"""

    # ── 聚類指標表格 ──
    cluster_tables_html = ""
    for resnet_name, df in clustering_results.items():
        rows = ""
        for _, row in df.iterrows():
            rows += f"""
            <tr>
                <td>{row['Layer']}</td>
                <td>{row['Silhouette Score']:.4f}</td>
                <td>{row['Davies-Bouldin Index']:.4f}</td>
                <td>{row['Calinski-Harabasz Index']:.2f}</td>
            </tr>"""
        cluster_tables_html += f"""
        <h3>{resnet_name} — 聚類品質指標</h3>
        <table>
            <thead><tr>
                <th>Layer</th><th>Silhouette Score ↑</th>
                <th>Davies-Bouldin Index ↓</th><th>Calinski-Harabasz Index ↑</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>"""

    # ── 訓練曲線圖片 ──
    training_imgs = ""
    for name in model_results.keys():
        img_path = plots_dir / f"{name}_training_history.png"
        if img_path.exists():
            rel = os.path.relpath(img_path, dirs['results'])
            training_imgs += f'<div class="plot-card"><img src="{rel}" alt="{name}"><p>{name} 訓練曲線</p></div>\n'

    # ── 降維可視化圖片 ──
    viz_sections = ""
    for resnet_name, paths in plot_paths.items():
        imgs_html = ""
        if paths:
            for (layer, method), path in sorted(paths.items()):
                if path and os.path.exists(path):
                    rel = os.path.relpath(path, dirs['results'])
                    imgs_html += f'<div class="plot-card"><img src="{rel}" alt="{layer} {method}"><p>{layer} — {method.upper()}</p></div>\n'
        viz_sections += f"""
        <h3>{resnet_name} — 層級特徵空間可視化</h3>
        <div class="plot-gallery">{imgs_html}</div>"""

    # ── 分類器比較圖片 ──
    clf_imgs = ""
    for resnet_name in classifier_results.keys():
        for metric in ['F1-score', 'Accuracy']:
            img_path = plots_dir / f"{resnet_name}_layer_classifier_comparison_{metric}.png"
            if img_path.exists():
                rel = os.path.relpath(img_path, dirs['results'])
                clf_imgs += f'<div class="plot-card"><img src="{rel}" alt="{resnet_name} {metric}"><p>{resnet_name} — {metric}</p></div>\n'

    # ── 聚類指標圖片 ──
    cluster_imgs = ""
    for resnet_name in clustering_results.keys():
        img_path = plots_dir / f"{resnet_name}_clustering_metrics.png"
        if img_path.exists():
            rel = os.path.relpath(img_path, dirs['results'])
            cluster_imgs += f'<div class="plot-card"><img src="{rel}" alt="{resnet_name} clustering"><p>{resnet_name} — 聚類品質指標</p></div>\n'

    # ── Grad-CAM 圖片 ──
    gradcam_imgs = ""
    for img_path in sorted(plots_dir.glob("GradCAM_Comparison_*.png")):
        rel = os.path.relpath(img_path, dirs['results'])
        label = img_path.stem.replace("GradCAM_Comparison_", "")
        gradcam_imgs += f'<div class="plot-card" style="grid-column: span 2;"><img src="{rel}" alt="Grad-CAM {label}"><p>Grad-CAM 對比 (Pretrained vs Scratch) — {label}</p></div>\n'

    timestamp = results.get('timestamp', datetime.now().isoformat())
    device_str = results.get('device', 'N/A')
    num_classes = results.get('num_classes', 'N/A')

    html_content = f"""<!DOCTYPE html>
<html lang="zh-TW">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ResNet 層級特徵表徵分析 — 實驗報告</title>
    <style>
        :root {{
            --bg: #0f0f1a;
            --card-bg: #1a1a2e;
            --accent: #6c63ff;
            --accent2: #e94560;
            --text: #eaeaea;
            --text-muted: #8888aa;
            --border: #2a2a4a;
            --gradient: linear-gradient(135deg, #6c63ff, #e94560);
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', 'Noto Sans TC', Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.7;
        }}
        .hero {{
            background: var(--gradient);
            padding: 60px 40px;
            text-align: center;
        }}
        .hero h1 {{ font-size: 2.2em; font-weight: 700; margin-bottom: 10px; }}
        .hero p {{ font-size: 1.1em; opacity: 0.9; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 30px 20px; }}
        section {{ margin-bottom: 50px; }}
        h2 {{
            font-size: 1.6em; margin-bottom: 20px;
            padding-bottom: 10px; border-bottom: 2px solid var(--accent);
            display: flex; align-items: center; gap: 10px;
        }}
        h3 {{ font-size: 1.2em; margin: 20px 0 12px; color: var(--accent); }}
        table {{
            width: 100%; border-collapse: collapse; margin: 15px 0;
            background: var(--card-bg); border-radius: 8px; overflow: hidden;
        }}
        th {{
            background: var(--accent); color: #fff;
            padding: 12px 15px; text-align: left; font-weight: 600;
        }}
        td {{ padding: 10px 15px; border-bottom: 1px solid var(--border); }}
        tr:hover td {{ background: rgba(108,99,255,0.08); }}
        .plot-gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
            gap: 20px; margin: 15px 0;
        }}
        .plot-card {{
            background: var(--card-bg); border-radius: 12px;
            overflow: hidden; border: 1px solid var(--border);
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .plot-card:hover {{
            transform: translateY(-4px);
            box-shadow: 0 8px 25px rgba(108,99,255,0.3);
        }}
        .plot-card img {{ width: 100%; display: block; }}
        .plot-card p {{
            padding: 10px 15px; text-align: center;
            font-size: 0.9em; color: var(--text-muted);
        }}
        .meta-grid {{
            display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px; margin: 20px 0;
        }}
        .meta-card {{
            background: var(--card-bg); padding: 20px;
            border-radius: 10px; text-align: center;
            border: 1px solid var(--border);
        }}
        .meta-card .value {{ font-size: 1.8em; font-weight: 700; color: var(--accent); }}
        .meta-card .label {{ font-size: 0.85em; color: var(--text-muted); margin-top: 5px; }}
        .framework-box {{
            background: var(--card-bg); padding: 25px; border-radius: 12px;
            border: 1px solid var(--border); font-family: monospace;
            white-space: pre; line-height: 1.5; font-size: 0.9em;
            overflow-x: auto; color: #aaffaa;
        }}
        footer {{
            text-align: center; padding: 30px;
            color: var(--text-muted); font-size: 0.85em;
            border-top: 1px solid var(--border);
        }}
    </style>
</head>
<body>

<div class="hero">
    <h1>🧠 ResNet 層級特徵表徵分析</h1>
    <p>Layer-wise Representation Analysis of ResNet for Image Classification</p>
</div>

<div class="container">

    <!-- ── 實驗資訊 ── -->
    <section>
        <h2>📋 實驗資訊</h2>
        <div class="meta-grid">
            <div class="meta-card"><div class="value">{num_classes}</div><div class="label">類別數 Classes</div></div>
            <div class="meta-card"><div class="value">{device_str}</div><div class="label">運算裝置 Device</div></div>
            <div class="meta-card"><div class="value">{timestamp[:10]}</div><div class="label">實驗日期 Date</div></div>
            <div class="meta-card"><div class="value">4</div><div class="label">比較模型數 Models</div></div>
        </div>
    </section>

    <!-- ── 研究架構 ── -->
    <section>
        <h2>🏗️ 研究架構</h2>
        <div class="framework-box">Input Image
      │
      ▼
   ResNet (18/50)
      │
 ┌────┼────┬────┬────┐
 ▼    ▼    ▼    ▼    ▼
L1   L2   L3   L4  FC
 │    │    │    │
 ├────┼────┼────┤
 ▼    ▼    ▼    ▼
Feature Extraction (GAP)
      │
 ┌────┼────────┐
 ▼    ▼        ▼
PCA  t-SNE   UMAP
 │    │        │
 ▼    ▼        ▼
Visualization  Classifier (SVM/RF)  Clustering Metrics
</div>
    </section>

    <!-- ── 模型分類比較 ── -->
    <section>
        <h2>🏆 模型分類性能比較</h2>
        <table>
            <thead><tr>
                <th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-score</th>
            </tr></thead>
            <tbody>{model_table_rows}</tbody>
        </table>
    </section>

    <!-- ── 訓練曲線 ── -->
    <section>
        <h2>📉 訓練曲線</h2>
        <div class="plot-gallery">{training_imgs}</div>
    </section>

    <!-- ── 層級特徵空間可視化 ── -->
    <section>
        <h2>🎨 層級特徵空間可視化</h2>
        {viz_sections}
    </section>

    <!-- ── 分類器評估 ── -->
    <section>
        <h2>🎯 層級特徵分類器評估 (SVM / Random Forest)</h2>
        {clf_tables_html}
        <h3>比較圖表</h3>
        <div class="plot-gallery">{clf_imgs}</div>
    </section>

    <!-- ── 聚類品質指標 ── -->
    <section>
        <h2>📈 聚類品質指標</h2>
        {cluster_tables_html}
        <div class="plot-gallery">{cluster_imgs}</div>
    </section>

    <!-- ── Grad-CAM 視覺化分析 ── -->
    <section>
        <h2>👁️ 類別活化映射 (Grad-CAM) 演化觀察</h2>
        <div class="plot-gallery" style="grid-template-columns: 1fr;">{gradcam_imgs}</div>
    </section>

</div>

<footer>
    <p>Generated by ResNet Layer-wise Representation Analysis Framework</p>
    <p>{timestamp}</p>
</footer>

</body>
</html>"""

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return str(report_path)


def main():
    parser = argparse.ArgumentParser(
        description='ResNet 層級特徵表徵分析實驗 / ResNet Layer-wise Representation Analysis'
    )
    parser.add_argument('--output-dir', type=str,
                        default=str(PROJECT_DIR),
                        help='輸出目錄 / Output directory')
    parser.add_argument('--dataset', type=str, default='plantvillage',
                        choices=['plantvillage', 'plantvillage_noise', 'cifar100'],
                        help='資料集選擇 / Dataset selection')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='批次大小 / Batch size')
    parser.add_argument('--image-size', type=int, default=224,
                        help='圖片尺寸 / Image size')
    parser.add_argument('--epochs', type=int, default=5,
                        help='訓練 Epoch 數 / Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='學習率 / Learning rate')
    parser.add_argument('--num-classes', type=int, default=10,
                        help='使用的類別數 / Number of classes to use (None=all)')
    parser.add_argument('--sample-fraction', type=float, default=0.1,
                        help='每類抽樣比例 / Sampling fraction per class')
    parser.add_argument('--max-feature-samples', type=int, default=2000,
                        help='特徵擷取最大樣本數 / Max samples for feature extraction')
    parser.add_argument('--dry-run', action='store_true',
                        help='快速測試模式 / Quick test mode')

    args = parser.parse_args()

    # Dry-run 模式：極小資料量快速測試
    if args.dry_run:
        print("⚡ DRY-RUN 模式：使用最小配置快速測試")
        args.epochs = 1
        args.num_classes = 3
        args.sample_fraction = 0.01
        args.max_feature_samples = 100

    try:
        report_path = run_experiment(args)
        print(f"\n{'='*60}")
        print(f"  ✅ 實驗成功完成！")
        print(f"  📄 報告路徑：{report_path}")
        print(f"{'='*60}")
    except Exception as e:
        print(f"\n❌ 實驗失敗：{e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
