#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nasal Bone Absent vs Normal — ResNet18 Small-Data Pipeline (LOOCV)
==================================================================

Method:
  - linear : Freeze ResNet18; extract image embeddings (512-d from penultimate layer);
             train Logistic Regression with Leave-One-Out Cross-Validation (LOOCV).

Outputs:
  metrics_summary.txt / oof_predictions.csv / roc_curve.csv / pr_curve.csv
  confusion_matrix.csv / roc_curve.png / pr_curve.png / cm.png
  pca_coords.csv / pca_scatter.png / tsne_coords.csv / tsne_scatter.png

Author: <you>
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import argparse
import time
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, classification_report
)
import scipy.stats

# torchvision ResNet18
try:
    from torchvision.models import resnet18, ResNet18_Weights
    _HAS_RESNET_WEIGHTS = True
except Exception:
    import torchvision.models as tvm
    resnet18 = tvm.resnet18
    ResNet18_Weights = None
    _HAS_RESNET_WEIGHTS = False


# ------------------------------
# Utilities
# ------------------------------
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def timestamp():
    return time.strftime("%Y%m%d-%H%M%S")


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def to3ch(img: Image.Image) -> Image.Image:
    if img.mode == 'L':
        return Image.merge('RGB', (img, img, img))
    elif img.mode != 'RGB':
        return img.convert('RGB')
    return img


# ------------------------------
# Dataset
# ------------------------------
class USImageFolder(torch.utils.data.Dataset):
    def __init__(self, root: str, preprocess_train, preprocess_test):
        self.samples = []
        class_to_idx = {"normal": 0, "absent": 1}
        for cls in ["normal", "absent"]:
            d = Path(root) / cls
            if not d.exists():
                raise FileNotFoundError(f"Missing class folder: {d}")
            for p in sorted(d.rglob('*')):
                if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
                    self.samples.append((str(p), class_to_idx[cls]))
        if len(self.samples) == 0:
            raise RuntimeError("No images found.")
        self.preprocess_train = preprocess_train
        self.preprocess_test = preprocess_test

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')
        img = to3ch(img)
        return img, label, path


def build_transforms(image_size=224):
    """
    保持原有几何增强，但归一化改为 ImageNet 均值方差（适配 ResNet18 预训练）。
    """
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std  = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5, fill=0),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    test_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    return train_tf, test_tf


# ------------------------------
# ResNet18 encoder
# ------------------------------
class ResNet18Encoder(nn.Module):
    """
    使用 ResNet18 作为特征提取器：
    - 将最终分类层 fc 替换为 Identity，输出 512 维特征；
    - 冻结所有参数；
    - forward(x) -> (B, 512) raw features（外部再做 L2 归一化）。
    """
    def __init__(self, weights_tag: str = 'IMAGENET1K_V1', device: torch.device = torch.device('cpu')):
        super().__init__()
        if _HAS_RESNET_WEIGHTS:
            tag_upper = (weights_tag or 'IMAGENET1K_V1').upper()
            if hasattr(ResNet18_Weights, tag_upper):
                weights = getattr(ResNet18_Weights, tag_upper)
            else:
                weights = ResNet18_Weights.IMAGENET1K_V1 if hasattr(ResNet18_Weights, 'IMAGENET1K_V1') else ResNet18_Weights.DEFAULT
            backbone = resnet18(weights=weights)
        else:
            backbone = resnet18(pretrained=True)

        backbone.fc = nn.Identity()  # 输出 (B, 512)
        self.backbone = backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.device = device
        self.to(self.device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x.to(self.device))  # (B, 512)
        return feats


# ------------------------------
# Core helpers
# ------------------------------
@torch.no_grad()
def encode_images(model, images: torch.Tensor, device: torch.device):
    feats = model(images.to(device))          # (B, D)
    feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-12)  # L2 normalize
    return feats


def leave_one_out_indices(N: int):
    for i in range(N):
        train_idx = [j for j in range(N) if j != i]
        test_idx = [i]
        yield train_idx, test_idx


def youden_threshold(y_true, y_score):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    k = np.argmax(j)
    return float(thr[k])


# ------------------------------
# Linear probe (only method)
# ------------------------------
def run_linear_probe(model, dataset, test_tf, device):
    model.eval()
    all_img_feats = []
    for idx in range(len(dataset)):
        img, _, _ = dataset[idx]
        x = test_tf(img).unsqueeze(0)
        feats = encode_images(model, x, device)
        all_img_feats.append(feats.cpu().numpy()[0])
    all_img_feats = np.stack(all_img_feats, axis=0)
    labels = np.array([dataset[i][1] for i in range(len(dataset))])
    paths = [dataset[i][2] for i in range(len(dataset))]

    all_scores, all_true, all_pred, all_thr = [], [], [], []
    for train_idx, test_idx in leave_one_out_indices(len(dataset)):
        Xtr, ytr = all_img_feats[train_idx], labels[train_idx]
        Xte, yte = all_img_feats[test_idx], labels[test_idx]

        clf = LogisticRegression(max_iter=200, class_weight='balanced', C=1.0, solver='liblinear')
        clf.fit(Xtr, ytr)

        s_tr = clf.predict_proba(Xtr)[:, 1]
        thr = youden_threshold(ytr, s_tr)
        s = float(clf.predict_proba(Xte)[:, 1][0])
        yhat = int(s >= thr)

        all_scores.append(s)
        all_true.append(int(yte[0]))
        all_pred.append(yhat)
        all_thr.append(thr)

    return all_true, all_scores, all_pred, paths, all_thr, all_img_feats, labels


# ------------------------------
# Bootstrap CI & Fisher test
# ------------------------------
def bootstrap_metrics_ci(y_true, y_pred_bin, n_bootstrap=2000, seed=42):
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred_bin = np.asarray(y_pred_bin)
    N = len(y_true)
    acc_list, sens_list, spec_list = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, N, N)
        yt, yp = y_true[idx], y_pred_bin[idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        acc = (tp + tn) / max(1, (tp + tn + fp + fn))
        sens = tp / max(1, (tp + fn))
        spec = tn / max(1, (tn + fp))
        acc_list.append(acc)
        sens_list.append(sens)
        spec_list.append(spec)
    def pct_ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)
    return {
        'acc': pct_ci(acc_list),
        'sens': pct_ci(sens_list),
        'spec': pct_ci(spec_list),
    }


def fisher_p_value(y_true, y_pred_bin):
    y_true = np.asarray(y_true)
    y_pred_bin = np.asarray(y_pred_bin)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0,1]).ravel()
    table = np.array([[tp, fn], [fp, tn]])
    _, p = scipy.stats.fisher_exact(table, alternative='two-sided')
    return float(p)


def tsne_and_save(all_img_feats, labels, paths, out_dir, seed=42):
    """
    计算 t-SNE 的2D投影，保存 CSV 与散点图。
    安全 perplexity: min(30, N-1, 10)。样本数 < 3 时跳过。
    输出:
      - tsne_coords.csv (path, label, tsne_x, tsne_y)
      - tsne_scatter.png
    """
    feats = np.asarray(all_img_feats)  # (N, D)
    labels = np.asarray(labels)
    N = feats.shape[0]

    if N < 3:
        print(f"[t-SNE] skipped because N={N} (<3)")
        df_empty = pd.DataFrame({
            'path': paths,
            'label': labels,
            'tsne_x': [np.nan]*N,
            'tsne_y': [np.nan]*N,
        })
        df_empty.to_csv(os.path.join(out_dir, 'tsne_coords.csv'), index=False)
        return None

    safe_perp = min(30, N-1, 10)

    tsne = TSNE(
        n_components=2,
        init='pca',
        learning_rate='auto',
        random_state=seed,
        perplexity=safe_perp,
    )
    coords_2d = tsne.fit_transform(feats)  # (N,2)

    # CSV
    df_tsne = pd.DataFrame({
        'path': paths,
        'label': labels,
        'tsne_x': coords_2d[:,0],
        'tsne_y': coords_2d[:,1],
    })
    df_tsne.to_csv(os.path.join(out_dir, 'tsne_coords.csv'), index=False)

    # 散点图
    plt.figure()
    plotted_any = False
    for cls_val, cls_name, marker in [(0, 'normal', 'o'), (1, 'absent', 's')]:
        sel = labels == cls_val
        if np.any(sel):
            plt.scatter(coords_2d[sel,0], coords_2d[sel,1],
                        label=f"{cls_name} (n={sel.sum()})", alpha=0.85, marker=marker)
            plotted_any = True
    plt.xlabel('t-SNE 1'); plt.ylabel('t-SNE 2')
    plt.title(f't-SNE of ResNet18 Embeddings (perplexity={safe_perp})')
    if plotted_any: plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'tsne_scatter.png'), dpi=200)
    plt.close()

    return coords_2d


def pca_and_save(all_img_feats, labels, paths, out_dir):
    """
    计算 PCA 的2D投影，保存 CSV 与散点图。
    样本数 < 2 时跳过。
    输出:
      - pca_coords.csv (path, label, pca_x, pca_y, var_exp_1, var_exp_2)
      - pca_scatter.png
    """
    feats = np.asarray(all_img_feats)  # (N, D)
    labels = np.asarray(labels)
    N = feats.shape[0]

    if N < 2:
        print(f"[PCA] skipped because N={N} (<2)")
        df_empty = pd.DataFrame({
            'path': paths,
            'label': labels,
            'pca_x': [np.nan]*N,
            'pca_y': [np.nan]*N,
            'var_exp_1': [np.nan]*N,
            'var_exp_2': [np.nan]*N,
        })
        df_empty.to_csv(os.path.join(out_dir, 'pca_coords.csv'), index=False)
        return None

    pca = PCA(n_components=2, random_state=0)
    coords_2d = pca.fit_transform(feats)  # (N,2)
    var_exp = pca.explained_variance_ratio_

    # CSV
    df_pca = pd.DataFrame({
        'path': paths,
        'label': labels,
        'pca_x': coords_2d[:,0],
        'pca_y': coords_2d[:,1],
        'var_exp_1': [var_exp[0]]*N,
        'var_exp_2': [var_exp[1]]*N,
    })
    df_pca.to_csv(os.path.join(out_dir, 'pca_coords.csv'), index=False)

    # 散点图
    plt.figure()
    plotted_any = False
    for cls_val, cls_name, marker in [(0, 'normal', 'o'), (1, 'absent', 's')]:
        sel = labels == cls_val
        if np.any(sel):
            plt.scatter(coords_2d[sel,0], coords_2d[sel,1],
                        label=f"{cls_name} (n={sel.sum()})", alpha=0.85, marker=marker)
                        # keep alpha for visibility
            plotted_any = True
    plt.xlabel(f'PCA 1 ({var_exp[0]*100:.1f}% var)')
    plt.ylabel(f'PCA 2 ({var_exp[1]*100:.1f}% var)')
    plt.title('PCA of ResNet18 Embeddings')
    if plotted_any: plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'pca_scatter.png'), dpi=200)
    plt.close()

    return coords_2d


# ------------------------------
# Metrics & Saving
# ------------------------------
def compute_and_save(all_true, all_scores, all_pred, all_paths, all_thr, out_dir,
                     auc_ci='bootstrap', n_bootstrap=2000, seed=42):
    y_true = np.array(all_true)
    y_score = np.array(all_scores)
    y_pred_foldthr = np.array(all_pred)
    thr_med = float(np.median(all_thr)) if len(all_thr) > 0 else 0.5
    y_pred_med = (y_score >= thr_med).astype(int)

    try:
        auc_roc = roc_auc_score(y_true, y_score)
    except Exception:
        auc_roc = float('nan')

    ci_auc_text = ""
    if np.isfinite(auc_roc) and auc_ci == 'bootstrap':
        rng = np.random.RandomState(seed)
        boots = []
        for _ in range(n_bootstrap):
            idx = rng.randint(0, len(y_true), len(y_true))
            if len(np.unique(y_true[idx])) < 2: continue
            boots.append(roc_auc_score(y_true[idx], y_score[idx]))
        if len(boots) > 10:
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ci_auc_text = f" (95% CI {lo:.3f}-{hi:.3f})"

    fpr, tpr, roc_thr = roc_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    prec, rec, pr_thr = precision_recall_curve(y_true, y_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_med, labels=[0, 1]).ravel()

    eps = 1e-12
    sensitivity = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    boot_ci = bootstrap_metrics_ci(y_true, y_pred_med, n_bootstrap=n_bootbootstrap, seed=seed) if False else bootstrap_metrics_ci(y_true, y_pred_med, n_bootstrap=n_bootstrap, seed=seed)
    acc_lo, acc_hi = boot_ci['acc']
    sens_lo, sens_hi = boot_ci['sens']
    spec_lo, spec_hi = boot_ci['spec']
    p_val = fisher_p_value(y_true, y_pred_med)

    pd.DataFrame({
        'path': all_paths,
        'y_true': y_true,
        'y_score': y_score,
        'y_pred_foldthr': y_pred_foldthr,
        'y_pred_medianthr': y_pred_med,
        'fold_threshold': all_thr,
    }).to_csv(os.path.join(out_dir, 'oof_predictions.csv'), index=False)
    pd.DataFrame({'fpr': fpr, 'tpr': tpr, 'thresholds': roc_thr}).to_csv(
        os.path.join(out_dir, 'roc_curve.csv'), index=False)
    pd.DataFrame({'precision': prec, 'recall': rec, 'thresholds': np.append(pr_thr, np.nan)}).to_csv(
        os.path.join(out_dir, 'pr_curve.csv'), index=False)
    pd.DataFrame({'TN':[tn],'FP':[fp],'FN':[fn],'TP':[tp]}).to_csv(
        os.path.join(out_dir, 'confusion_matrix.csv'), index=False)

    report = classification_report(
        y_true, y_pred_med,
        target_names=['normal(0)', 'absent(1)'],
        digits=4
    )
    with open(os.path.join(out_dir, 'metrics_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f"ROC-AUC: {auc_roc:.4f}{ci_auc_text}\n")
        f.write(f"PR-AUC (AP): {ap:.4f}\n")
        f.write(f"Decision threshold (median): {thr_med:.4f}\n\n")
        f.write(f"Accuracy: {accuracy:.4f} (95% CI {acc_lo:.4f}-{acc_hi:.4f})\n")
        f.write(f"Sensitivity: {sensitivity:.4f} (95% CI {sens_lo:.4f}-{sens_hi:.4f})\n")
        f.write(f"Specificity: {specificity:.4f} (95% CI {spec_lo:.4f}-{spec_hi:.4f})\n")
        f.write(f"Fisher exact p = {p_val:.4e}\n\n")
        f.write(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}\n\n")
        f.write(report)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC (AUC={auc_roc:.3f})")
    plt.plot([0, 1], [0, 1], '--', lw=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.title('ROC')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'roc_curve.png'), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(rec, prec, label=f"PR (AP={ap:.3f})")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.title('Precision-Recall')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'pr_curve.png'), dpi=200)
    plt.close()

    cm = np.array([[tn, fp], [fn, tp]])
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar(im)
    plt.xticks([0,1], ['normal','absent'])
    plt.yticks([0,1], ['normal','absent'])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i,j],'d'), ha='center', color='white' if cm[i,j]>cm.max()/2 else 'black')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'cm.png'), dpi=200)
    plt.close()

    return {
        'roc_auc': float(auc_roc),
        'ap': float(ap),
        'accuracy': float(accuracy),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'p_value_fisher': float(p_val)
    }


# ------------------------------
# Main
# ------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)

    # 为兼容保留参数名，但用于选择 ResNet18 权重
    parser.add_argument('--backbone', type=str, default='resnet18')
    parser.add_argument('--pretrained', type=str, default='IMAGENET1K_V1')

    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default=f'out_nb_resnet18_linear_{timestamp()}')
    parser.add_argument('--n_bootstrap', type=int, default=2000)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading ResNet18 weights ({args.pretrained}) …")
    model = ResNet18Encoder(weights_tag=args.pretrained, device=device)

    _, test_tf = build_transforms(args.image_size)
    print("Indexing dataset …")
    dataset = USImageFolder(args.data_root, None, test_tf)
    print(f"Total images: {len(dataset)}")

    print("Running linear probe (LOOCV) …")
    y_true, y_score, y_pred_foldthr, paths, thrs, all_img_feats, labels = run_linear_probe(
        model, dataset, test_tf, device
    )

    print("Computing PCA & t-SNE …")
    _ = pca_and_save(all_img_feats, labels, paths, args.out_dir)
    _ = tsne_and_save(all_img_feats, labels, paths, args.out_dir, seed=args.seed)

    print("Saving metrics …")
    compute_and_save(y_true, y_score, y_pred_foldthr, paths, thrs, args.out_dir,
                     auc_ci='bootstrap', n_bootstrap=args.n_bootstrap)
