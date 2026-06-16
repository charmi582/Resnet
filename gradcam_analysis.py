import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

def get_target_layer(model, layer_name):
    """
    根據名稱取得 ResNet 的對應層。
    Get corresponding layer of ResNet by name.
    """
    if layer_name == 'Layer1':
        return [model.layer1[-1]]
    elif layer_name == 'Layer2':
        return [model.layer2[-1]]
    elif layer_name == 'Layer3':
        return [model.layer3[-1]]
    elif layer_name == 'Layer4':
        return [model.layer4[-1]]
    else:
        raise ValueError(f"Unknown layer: {layer_name}")

def unnormalize(tensor):
    """
    將標準化的 tensor 還原為 [0, 1] 區間的 numpy 影像。
    Unnormalize tensor back to [0, 1] numpy image.
    """
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
    
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    img = np.clip(img, 0, 1)
    return img

def run_gradcam_analysis(models_dict, test_loader, class_names, device, output_dir='results/plots'):
    """
    對指定模型執行 Grad-CAM 分析，並產出比較圖表。
    Run Grad-CAM analysis on specified models and output comparison plots.
    """
    print("\n" + "="*50)
    print("🔬 第七階段：Grad-CAM 視覺化分析 / Stage 7: Grad-CAM Analysis")
    print("="*50)
    
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # 我們選擇分析 ResNet50 (Pretrained) 與 ResNet50_Scratch 作為對比
    target_models = ['ResNet50', 'ResNet50_Scratch']
    models_to_analyze = {k: v for k, v in models_dict.items() if k in target_models}
    
    if len(models_to_analyze) == 0:
        print("[WARN] 沒有找到指定的 ResNet50 模型，跳過 Grad-CAM 分析。")
        return
        
    # 從 test_loader 挑選幾張不同類別的影像
    model_eval = list(models_to_analyze.values())[0]
    model_eval.eval()
    
    selected_images = {} # class_id -> (input_tensor, label_name)
    target_num_images = 3
    
    for inputs, labels in test_loader:
        for i in range(inputs.size(0)):
            label_id = labels[i].item()
            if label_id not in selected_images and len(selected_images) < target_num_images:
                selected_images[label_id] = (inputs[i:i+1], class_names[label_id])
            if len(selected_images) >= target_num_images:
                break
        if len(selected_images) >= target_num_images:
            break
            
    layers_to_analyze = ['Layer1', 'Layer2', 'Layer3', 'Layer4']
    
    # 針對每張選中的圖片，比較預訓練與從頭訓練模型在各層的 Grad-CAM
    for label_id, (input_tensor, label_name) in selected_images.items():
        input_tensor = input_tensor.to(device)
        rgb_img = unnormalize(input_tensor[0])
        
        # 建立大圖表： 2 rows (Pretrained vs Scratch) x 5 cols (Original, Layer1..4)
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle(f'Grad-CAM Layer-wise Evolution - Class: {label_name}', fontsize=16, fontweight='bold')
        
        for row_idx, model_name in enumerate(target_models):
            if model_name not in models_to_analyze:
                continue
                
            model = models_to_analyze[model_name]
            model.eval()
            
            # 第一欄顯示原始圖片
            ax_orig = axes[row_idx, 0]
            ax_orig.imshow(rgb_img)
            ax_orig.set_title(f"Original\n({model_name})", fontsize=12)
            ax_orig.axis('off')
            
            # 針對每一層繪製 Grad-CAM
            for col_idx, layer_name in enumerate(layers_to_analyze):
                ax = axes[row_idx, col_idx + 1]
                
                try:
                    target_layer = get_target_layer(model, layer_name)
                    cam = GradCAM(model=model, target_layers=target_layer)
                    
                    # 生成 heatmap
                    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
                    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
                    
                    ax.imshow(visualization)
                    ax.set_title(f"{layer_name}", fontsize=12)
                except Exception as e:
                    print(f"[WARN] Failed to compute Grad-CAM for {model_name} {layer_name}: {e}")
                    ax.imshow(rgb_img)
                    ax.set_title(f"{layer_name} (Failed)", fontsize=10)
                    
                ax.axis('off')
                
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # 移除檔名中可能的問題字元
        safe_label = label_name.replace("/", "_").replace("\\", "_").replace(" ", "_")
        save_path = out_path / f"GradCAM_Comparison_{safe_label}.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        
        print(f"  [儲存 / Saved] Grad-CAM 比較圖: {save_path}")

    print("✅ Grad-CAM 分析完成 / Grad-CAM Analysis completed.")
