import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from ultralytics import YOLO
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from PIL import Image

# Import Custom CNN definition
try:
    from train_custom import CustomBagNet
except ImportError:
    CustomBagNet = None

def main():
    print("Starting evaluation of YOLOv8, ResNet18, MobileNetV3, ShuffleNet V2, and CustomBagNet...")
    
    # Paths
    test_dir = r"E:\Nelanka\data\test"
    yolo_model_path = r"E:\Nelanka\runs\yolov8_cls\weights\best.pt"
    yolo_history_path = r"E:\Nelanka\runs\yolov8_cls\results.csv"
    
    resnet_weights_path = r"E:\Nelanka\runs\resnet_cls\best_resnet18.pth"
    resnet_history_path = r"E:\Nelanka\runs\resnet_cls\history.csv"
    
    mobilenet_weights_path = r"E:\Nelanka\runs\mobilenet_cls\best_mobilenet.pth"
    mobilenet_history_path = r"E:\Nelanka\runs\mobilenet_cls\history.csv"
    
    shufflenet_weights_path = r"E:\Nelanka\runs\shufflenet_cls\best_shufflenet.pth"
    shufflenet_history_path = r"E:\Nelanka\runs\shufflenet_cls\history.csv"
    
    custom_weights_path = r"E:\Nelanka\runs\custom_cls\best_custom.pth"
    custom_history_path = r"E:\Nelanka\runs\custom_cls\history.csv"
    
    output_dir = r"E:\Nelanka\results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset structure
    test_dataset = datasets.ImageFolder(test_dir)
    class_names = test_dataset.classes
    print(f"Classes found: {class_names}")
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Preprocessing Transforms
    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    test_dataset_transformed = datasets.ImageFolder(test_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset_transformed, batch_size=1, shuffle=False)
    
    # 1. EVALUATE YOLOv8
    print("Evaluating YOLOv8 model...")
    if not os.path.exists(yolo_model_path):
        print(f"Error: YOLOv8 model file not found at {yolo_model_path}")
        return
        
    yolo_model = YOLO(yolo_model_path)
    yolo_preds = []
    yolo_probs = []
    yolo_targets = []
    yolo_file_paths = []
    
    for class_idx, class_name in enumerate(class_names):
        class_folder = os.path.join(test_dir, class_name)
        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            res = yolo_model(img_path, verbose=False)[0]
            probs = res.probs.data.cpu().numpy()
            pred_idx = int(probs.argmax())
            
            yolo_preds.append(pred_idx)
            yolo_probs.append(probs)
            yolo_targets.append(class_idx)
            yolo_file_paths.append(img_path)
            
    yolo_targets = np.array(yolo_targets)
    yolo_preds = np.array(yolo_preds)
    yolo_probs = np.array(yolo_probs)
    
    # 2. EVALUATE RESNET18
    print("Evaluating ResNet18 model...")
    if not os.path.exists(resnet_weights_path):
        print(f"Error: ResNet18 weights not found at {resnet_weights_path}")
        return
        
    try:
        resnet_model = models.resnet18(weights=None)
    except TypeError:
        resnet_model = models.resnet18(pretrained=False)
        
    num_ftrs = resnet_model.fc.in_features
    resnet_model.fc = nn.Linear(num_ftrs, len(class_names))
    resnet_model.load_state_dict(torch.load(resnet_weights_path, map_location=device))
    resnet_model = resnet_model.to(device)
    resnet_model.eval()
    
    resnet_preds, resnet_probs, resnet_targets = evaluate_pytorch_model(resnet_model, test_loader, device)
    
    # 3. EVALUATE MOBILENETV3-SMALL
    print("Evaluating MobileNetV3-Small model...")
    if not os.path.exists(mobilenet_weights_path):
        print(f"Error: MobileNetV3 weights not found at {mobilenet_weights_path}")
        return
        
    try:
        mobilenet_model = models.mobilenet_v3_small(weights=None)
    except TypeError:
        mobilenet_model = models.mobilenet_v3_small(pretrained=False)
        
    num_ftrs = mobilenet_model.classifier[3].in_features
    mobilenet_model.classifier[3] = nn.Linear(num_ftrs, len(class_names))
    mobilenet_model.load_state_dict(torch.load(mobilenet_weights_path, map_location=device))
    mobilenet_model = mobilenet_model.to(device)
    mobilenet_model.eval()
    
    mobilenet_preds, mobilenet_probs, mobilenet_targets = evaluate_pytorch_model(mobilenet_model, test_loader, device)
    
    # 4. EVALUATE SHUFFLENET V2
    print("Evaluating ShuffleNet V2 model...")
    if not os.path.exists(shufflenet_weights_path):
        print(f"Error: ShuffleNet V2 weights not found at {shufflenet_weights_path}")
        return
        
    try:
        shufflenet_model = models.shufflenet_v2_x1_0(weights=None)
    except TypeError:
        shufflenet_model = models.shufflenet_v2_x1_0(pretrained=False)
        
    num_ftrs = shufflenet_model.fc.in_features
    shufflenet_model.fc = nn.Linear(num_ftrs, len(class_names))
    shufflenet_model.load_state_dict(torch.load(shufflenet_weights_path, map_location=device))
    shufflenet_model = shufflenet_model.to(device)
    shufflenet_model.eval()
    
    shufflenet_preds, shufflenet_probs, shufflenet_targets = evaluate_pytorch_model(shufflenet_model, test_loader, device)
    
    # 5. EVALUATE CUSTOMBAGNET
    print("Evaluating CustomBagNet model...")
    if not os.path.exists(custom_weights_path):
        print(f"Error: CustomBagNet weights not found at {custom_weights_path}")
        return
        
    if CustomBagNet is None:
        print("Error: CustomBagNet class definition is missing.")
        return
        
    custom_model = CustomBagNet(num_classes=len(class_names))
    custom_model.load_state_dict(torch.load(custom_weights_path, map_location=device))
    custom_model = custom_model.to(device)
    custom_model.eval()
    
    custom_preds, custom_probs, custom_targets = evaluate_pytorch_model(custom_model, test_loader, device)
    
    # 6. GENERATE COMPARISON GRAPHS
    print("Generating 5-way metrics and comparison graphs...")
    sns.set_theme(style="whitegrid")
    
    # Graph A: Accuracy & Loss Curves (5 lines)
    plot_training_history(yolo_history_path, resnet_history_path, mobilenet_history_path, shufflenet_history_path, custom_history_path, output_dir)
    
    # Graph B: Confusion Matrix Heatmaps (2x3 grid)
    plot_confusion_matrices(
        yolo_targets, yolo_preds, 
        resnet_targets, resnet_preds, 
        mobilenet_targets, mobilenet_preds, 
        shufflenet_targets, shufflenet_preds, 
        custom_targets, custom_preds, 
        class_names, output_dir
    )
    
    # Graph C: ROC Curves (2x3 grid)
    plot_roc_curves(
        yolo_targets, yolo_probs, 
        resnet_targets, resnet_probs, 
        mobilenet_targets, mobilenet_probs, 
        shufflenet_targets, shufflenet_probs, 
        custom_targets, custom_probs, 
        class_names, output_dir
    )
    
    # Graph D: Correlation Heatmaps (2x3 grid)
    plot_correlation_heatmap(yolo_probs, resnet_probs, mobilenet_probs, shufflenet_probs, custom_probs, class_names, output_dir)
    
    # Graph E: Predicted vs Actual Analysis (Custom model prediction grid)
    visualize_predictions(yolo_file_paths, custom_targets, custom_preds, custom_probs, class_names, output_dir)
    
    # 7. PRINT AND SAVE PERFORMANCE TABLES (5 models)
    save_performance_summary(
        yolo_targets, yolo_preds, 
        resnet_targets, resnet_preds, 
        mobilenet_targets, mobilenet_preds, 
        shufflenet_targets, shufflenet_preds, 
        custom_targets, custom_preds, 
        class_names, output_dir
    )
    
    print("Five-way evaluation completed successfully! Graphs saved in E:\\Nelanka\\results")

def evaluate_pytorch_model(model, loader, device):
    preds = []
    probs = []
    targets = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            prob = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred = outputs.argmax(dim=1).cpu().numpy()[0]
            
            preds.append(pred)
            probs.append(prob)
            targets.append(labels.numpy()[0])
    return np.array(preds), np.array(probs), np.array(targets)

def plot_training_history(yolo_csv, resnet_csv, mobilenet_csv, shufflenet_csv, custom_csv, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle('Training and Validation Metrics Comparison (5 Algorithms - 100 Epochs)', fontsize=16, fontweight='bold')
    
    histories = {
        'YOLOv8': None, 
        'ResNet18': None, 
        'MobileNetV3-Small': None, 
        'ShuffleNet V2': None, 
        'CustomBagNet': None
    }
    
    if os.path.exists(yolo_csv):
        df = pd.read_csv(yolo_csv)
        df.columns = df.columns.str.strip()
        histories['YOLOv8'] = {
            'epochs': df['epoch'].values,
            'train_loss': df['train/loss'].values,
            'val_loss': df['val/loss'].values,
            'train_acc': df['metrics/accuracy_top1'].values,
            'val_acc': df['metrics/accuracy_top1'].values
        }
        
    for name, csv_path in [
        ('ResNet18', resnet_csv), 
        ('MobileNetV3-Small', mobilenet_csv), 
        ('ShuffleNet V2', shufflenet_csv), 
        ('CustomBagNet', custom_csv)
    ]:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            histories[name] = {
                'epochs': df['epoch'].values,
                'train_loss': df['train_loss'].values,
                'val_loss': df['val_loss'].values,
                'train_acc': df['train_acc'].values,
                'val_acc': df['val_acc'].values
            }

    colors = {
        'YOLOv8': '#1f77b4', 
        'ResNet18': '#ff7f0e', 
        'MobileNetV3-Small': '#d62728', 
        'ShuffleNet V2': '#9467bd', 
        'CustomBagNet': '#2ca02c'
    }
    
    keys = [
        ('train_loss', axes[0, 0], 'Training Loss Curve', 'Loss'),
        ('val_loss', axes[0, 1], 'Validation Loss Curve', 'Loss'),
        ('train_acc', axes[1, 0], 'Training Accuracy Curve', 'Accuracy'),
        ('val_acc', axes[1, 1], 'Validation Accuracy Curve', 'Accuracy')
    ]
    
    for key, ax, title, ylabel in keys:
        for model_name, hist in histories.items():
            if hist is not None:
                ax.plot(hist['epochs'], hist[key], label=model_name, color=colors[model_name], linewidth=2)
        ax.set_title(title, fontsize=12, fontweight='semibold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_loss_comparison.png'), dpi=300)
    plt.close()

def plot_confusion_matrices(y_true, y_yolo, r_true, r_resnet, m_true, m_mbnet, s_true, s_shuf, c_true, c_custom, class_names, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    
    models_data = [
        ('YOLOv8', y_true, y_yolo, 'Blues', axes[0]),
        ('ResNet18', r_true, r_resnet, 'Oranges', axes[1]),
        ('MobileNetV3-Small', m_true, m_mbnet, 'Reds', axes[2]),
        ('ShuffleNet V2', s_true, s_shuf, 'Purples', axes[3]),
        ('CustomBagNet (Ours)', c_true, c_custom, 'Greens', axes[4])
    ]
    
    for model_name, true_labels, pred_labels, cmap, ax in models_data:
        cm = confusion_matrix(true_labels, pred_labels)
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=class_names, yticklabels=class_names, ax=ax, cbar=False)
        ax.set_title(f'{model_name} Confusion Matrix', fontsize=12, fontweight='semibold')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('Actual Label')
        
    # Hide the 6th subplot
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300)
    plt.close()

def plot_roc_curves(y_true, y_probs, r_true, r_probs, m_true, m_probs, s_true, s_probs, c_true, c_probs, class_names, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    
    models_data = [
        ('YOLOv8', y_true, y_probs, axes[0]),
        ('ResNet18', r_true, r_probs, axes[1]),
        ('MobileNetV3-Small', m_true, m_probs, axes[2]),
        ('ShuffleNet V2', s_true, s_probs, axes[3]),
        ('CustomBagNet (Ours)', c_true, c_probs, axes[4])
    ]
    
    for model_name, true_labels, probs, ax in models_data:
        for i, class_name in enumerate(class_names):
            true_bin = (true_labels == i).astype(int)
            fpr, tpr, _ = roc_curve(true_bin, probs[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.3f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{model_name} ROC Curve', fontsize=12, fontweight='semibold')
        ax.legend(loc="lower right")
        ax.grid(True, linestyle='--', alpha=0.5)
        
    # Hide the 6th subplot
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300)
    plt.close()

def plot_correlation_heatmap(y_probs, r_probs, m_probs, s_probs, c_probs, class_names, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()
    
    data = [
        ('YOLOv8', y_probs, axes[0]),
        ('ResNet18', r_probs, axes[1]),
        ('MobileNetV3-Small', m_probs, axes[2]),
        ('ShuffleNet V2', s_probs, axes[3]),
        ('CustomBagNet (Ours)', c_probs, axes[4])
    ]
    
    for model_name, probs, ax in data:
        df = pd.DataFrame(probs, columns=class_names)
        corr = df.corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        ax.set_title(f'{model_name} Class Correlations', fontsize=12, fontweight='semibold')
        
    # Hide the 6th subplot
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmaps.png'), dpi=300)
    plt.close()

def visualize_predictions(file_paths, targets, preds, probs, class_names, output_dir):
    num_samples = min(6, len(file_paths))
    indices = np.random.choice(len(file_paths), num_samples, replace=False)
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        img_path = file_paths[idx]
        actual_label = class_names[targets[idx]]
        pred_label = class_names[preds[idx]]
        conf = probs[idx][preds[idx]] * 100
        
        img = Image.open(img_path)
        axes[i].imshow(img)
        axes[i].axis('off')
        
        color = 'green' if preds[idx] == targets[idx] else 'red'
        title_str = f"Actual: {actual_label}\nPred: {pred_label} ({conf:.1f}%)"
        axes[i].set_title(title_str, color=color, fontsize=10, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'predicted_vs_actual_samples.png'), dpi=300)
    plt.close()

def save_performance_summary(y_true, y_pred, r_true, r_pred, m_true, m_pred, s_true, s_pred, c_true, c_pred, class_names, output_dir):
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    
    def calc_metrics(true, pred):
        prec, rec, f1, _ = precision_recall_fscore_support(true, pred, average='weighted')
        acc = accuracy_score(true, pred)
        return acc, prec, rec, f1

    y_acc, y_prec, y_rec, y_f1 = calc_metrics(y_true, y_pred)
    r_acc, r_prec, r_rec, r_f1 = calc_metrics(r_true, r_pred)
    m_acc, m_prec, m_rec, m_f1 = calc_metrics(m_true, m_pred)
    s_acc, s_prec, s_rec, s_f1 = calc_metrics(s_true, s_pred)
    c_acc, c_prec, c_rec, c_f1 = calc_metrics(c_true, c_pred)
    
    summary_path = os.path.join(output_dir, "metrics_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("="*75 + "\n")
        f.write("         FIVE-WAY MODEL PERFORMANCE COMPARISON (TEST SET)\n")
        f.write("="*75 + "\n\n")
        f.write(f"{'Metric':<20} | {'YOLOv8':<8} | {'ResNet18':<8} | {'MobileNetV3':<11} | {'ShuffleNet':<10} | {'CustomBagNet':<12}\n")
        f.write("-"*75 + "\n")
        f.write(f"{'Accuracy (Top-1)':<20} | {y_acc:.4f}   | {r_acc:.4f}   | {m_acc:.4f}     | {s_acc:.4f}   | {c_acc:.4f}\n")
        f.write(f"{'Precision (Weighted)':<20} | {y_prec:.4f}   | {r_prec:.4f}   | {m_prec:.4f}     | {s_prec:.4f}   | {c_prec:.4f}\n")
        f.write(f"{'Recall (Weighted)':<20} | {y_rec:.4f}   | {r_rec:.4f}   | {m_rec:.4f}     | {s_rec:.4f}   | {c_rec:.4f}\n")
        f.write(f"{'F1-Score (Weighted)':<20} | {y_f1:.4f}   | {r_f1:.4f}   | {m_f1:.4f}     | {s_f1:.4f}   | {c_f1:.4f}\n")
        f.write("="*75 + "\n\n")
        
        f.write("YOLOv8 Classification Report:\n")
        f.write(classification_report(y_true, y_pred, target_names=class_names))
        f.write("\n" + "-"*75 + "\n\n")
        
        f.write("ResNet18 Classification Report:\n")
        f.write(classification_report(r_true, r_pred, target_names=class_names))
        f.write("\n" + "-"*75 + "\n\n")
        
        f.write("MobileNetV3 Classification Report:\n")
        f.write(classification_report(m_true, m_pred, target_names=class_names))
        f.write("\n" + "-"*75 + "\n\n")
        
        f.write("ShuffleNet Classification Report:\n")
        f.write(classification_report(s_true, s_pred, target_names=class_names))
        f.write("\n" + "-"*75 + "\n\n")
        
        f.write("CustomBagNet Classification Report:\n")
        f.write(classification_report(c_true, c_pred, target_names=class_names))
        f.write("\n" + "="*75 + "\n")
        
    print(f"Metrics summary written to {summary_path}")
    
    # Generate Model Comparison Bar Chart (5 bars per metric)
    plt.figure(figsize=(12, 6))
    metrics_list = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    yolo_vals = [y_acc, y_prec, y_rec, y_f1]
    resnet_vals = [r_acc, r_prec, r_rec, r_f1]
    mobilenet_vals = [m_acc, m_prec, m_rec, m_f1]
    shufflenet_vals = [s_acc, s_prec, s_rec, s_f1]
    custom_vals = [c_acc, c_prec, c_rec, c_f1]
    
    x = np.arange(len(metrics_list))
    width = 0.15
    
    plt.bar(x - 2*width, yolo_vals, width, label='YOLOv8', color='#1f77b4')
    plt.bar(x - width, resnet_vals, width, label='ResNet18', color='#ff7f0e')
    plt.bar(x, mobilenet_vals, width, label='MobileNetV3-Small', color='#d62728')
    plt.bar(x + width, shufflenet_vals, width, label='ShuffleNet V2', color='#9467bd')
    plt.bar(x + 2*width, custom_vals, width, label='CustomBagNet (Ours)', color='#2ca02c')
    
    plt.ylabel('Score')
    plt.title('Overall Model Performance Comparison (5 Algorithms)', fontsize=14, fontweight='semibold')
    plt.xticks(x, metrics_list)
    plt.ylim([0.0, 1.1])
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison_bar.png'), dpi=300)
    plt.close()

if __name__ == "__main__":
    main()
