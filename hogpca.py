#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nasal Bone Absent vs Normal — HOG+PCA Small-Data Pipeline (LOOCV)
=================================================================

Method:
  - linear : 用灰度图 HOG 特征；在每个 LOOCV 折的训练集上拟合 PCA，
             变换训练/测试特征后训练 Logistic Regression 并评估。

Outputs:
  metrics_summary.txt / oof_predictions.csv / roc_curve.csv / pr_curve.csv
  confusion_matrix.csv / roc_curve.png / pr_curve.png / cm.png
  pca_coords.csv / pca_scatter.png / tsne_coords.csv / tsne_scatter.png

Author: <you>
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 保留，无影响
import torch
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import argparse
import time
from pathlib import Path
from PIL import Image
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
from skimage.feature import hog as sk_hog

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
    # 兼容数据集构造；HOG 内部仍会转灰度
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
        img = to3ch(img)  # 保持与原脚本接口一致
        return img, label, path

def build_hog_preprocess(image_size=224):
    # 仅做几何预处理：Resize + CenterCrop，然后在提特征时转灰度数组
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
    ])

# ------------------------------
# Helpers
# ------------------------------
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

def compute_hog(img_pil_after_geom, hog_orient, hog_ppc, hog_cpb):
    # 转灰度 2D 数组 [0,1]
    img_gray = img_pil_after_geom.convert('L')
    arr = np.asarray(img_gray, dtype=np.float32) / 255.0
    feat = sk_hog(
        arr,
        orientations=hog_orient,
        pixels_per_cell=(hog_ppc, hog_ppc),
        cells_per_block=(hog_cpb, hog_cpb),
        block_norm='L2-Hys',
        transform_sqrt=True,
        feature_vector=True
    )
    return feat

# ------------------------------
# Linear probe (HOG + PCA per fold)
# ------------------------------
def run_linear_probe(dataset, hog_tf, device, pca_dim=128,
                     hog_orient=9, hog_ppc=8, hog_cpb=2):
    # 1) 先对全体样本计算 HOG（与 CLIP 一样，先离线出“基础特征”）
    hog_feats = []
    for idx in range(len(dataset)):
        img, _, _ = dataset[idx]
        img_proc = hog_tf(img)           # 仅几何处理
        feat = compute_hog(img_proc, hog_orient, hog_ppc, hog_cpb)
        hog_feats.append(feat)
    hog_feats = np.stack(hog_feats, axis=0)  # (N, D_hog)
    labels = np.array([dataset[i][1] for i in range(len(dataset))])
    paths = [dataset[i][2] for i in range(len(dataset))]

    # 2) LOOCV：在训练集上拟合 PCA，再训练 LR
    all_scores, all_true, all_pred, all_thr = [], [], [], []
    for train_idx, test_idx in leave_one_out_indices(len(dataset)):
        Xtr_raw, ytr = hog_feats[train_idx], labels[train_idx]
        Xte_raw, yte = hog_feats[test_idx], labels[test_idx]

        # 训练集内拟合 PCA，防止信息泄漏
        max_comp = max(1, min(pca_dim, Xtr_raw.shape[1], Xtr_raw.shape[0]-1))
        pca = PCA(n_components=max_comp, whiten=True, random_state=0)
        Xtr = pca.fit_transform(Xtr_raw)
        Xte = pca.transform(Xte_raw)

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

    # 返回的 all_img_feats 用于可视化：给出“基础 HOG 特征”（未经过每折 PCA）
    return all_true, all_scores, all_pred, paths, all_thr, hog_feats, labels

# ------------------------------
# t-SNE / PCA 可视化（对基础特征做 2D 可视化）
# ------------------------------
def tsne_and_save(all_img_feats, labels, paths, out_dir, seed=42):
    feats = np.asarray(all_img_feats)
    labels = np.asarray(labels)
    N = feats.shape[0]
    if N < 3:
        print(f"[t-SNE] skipped because N={N} (<3)")
        df_empty = pd.DataFrame({'path': paths,'label': labels,'tsne_x': [np.nan]*N,'tsne_y': [np.nan]*N})
        df_empty.to_csv(os.path.join(out_dir, 'tsne_coords.csv'), index=False)
        return None

    safe_perp = min(30, N-1, 10)
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=seed, perplexity=safe_perp)
    coords_2d = tsne.fit_transform(feats)

    pd.DataFrame({
        'path': paths, 'label': labels,
        'tsne_x': coords_2d[:,0], 'tsne_y': coords_2d[:,1],
    }).to_csv(os.path.join(out_dir, 'tsne_coords.csv'), index=False)

    plt.figure()
    plotted_any = False
    for cls_val, cls_name, marker in [(0,'normal','o'), (1,'absent','s')]:
        sel = labels == cls_val
        if np.any(sel):
            plt.scatter(coords_2d[sel,0], coords_2d[sel,1],
                        label=f"{cls_name} (n={sel.sum()})", alpha=0.85, marker=marker)
            plotted_any = True
    plt.xlabel('t-SNE 1'); plt.ylabel('t-SNE 2')
    plt.title(f't-SNE of HOG Features (perplexity={safe_perp})')
    if plotted_any: plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'tsne_scatter.png'), dpi=200)
    plt.close()
    return coords_2d

def pca_and_save(all_img_feats, labels, paths, out_dir):
    feats = np.asarray(all_img_feats)
    labels = np.asarray(labels)
    N = feats.shape[0]
    if N < 2:
        print(f"[PCA] skipped because N={N} (<2)")
        df_empty = pd.DataFrame({
            'path': paths, 'label': labels,
            'pca_x': [np.nan]*N, 'pca_y': [np.nan]*N,
            'var_exp_1': [np.nan]*N, 'var_exp_2': [np.nan]*N,
        })
        df_empty.to_csv(os.path.join(out_dir, 'pca_coords.csv'), index=False)
        return None

    pca = PCA(n_components=2, random_state=0)
    coords_2d = pca.fit_transform(feats)
    var_exp = pca.explained_variance_ratio_

    pd.DataFrame({
        'path': paths, 'label': labels,
        'pca_x': coords_2d[:,0], 'pca_y': coords_2d[:,1],
        'var_exp_1': [var_exp[0]]*N, 'var_exp_2': [var_exp[1]]*N,
    }).to_csv(os.path.join(out_dir, 'pca_coords.csv'), index=False)

    plt.figure()
    plotted_any = False
    for cls_val, cls_name, marker in [(0,'normal','o'), (1,'absent','s')]:
        sel = labels == cls_val
        if np.any(sel):
            plt.scatter(coords_2d[sel,0], coords_2d[sel,1],
                        label=f"{cls_name} (n={sel.sum()})", alpha=0.85, marker=marker)
            plotted_any = True
    plt.xlabel(f'PCA 1 ({var_exp[0]*100:.1f}% var)')
    plt.ylabel(f'PCA 2 ({var_exp[1]*100:.1f}% var)')
    plt.title('PCA of HOG Features')
    if plotted_any: plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'pca_scatter.png'), dpi=200)
    plt.close()
    return coords_2d

# ------------------------------
# Metrics & Saving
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
    return {'acc': pct_ci(acc_list), 'sens': pct_ci(sens_list), 'spec': pct_ci(spec_list)}

def fisher_p_value(y_true, y_pred_bin):
    y_true = np.asarray(y_true)
    y_pred_bin = np.asarray(y_pred_bin)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0,1]).ravel()
    table = np.array([[tp, fn], [fp, tn]])
    _, p = scipy.stats.fisher_exact(table, alternative='two-sided')
    return float(p)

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
    boot_ci = bootstrap_metrics_ci(y_true, y_pred_med, n_bootstrap=n_bootstrap, seed=seed)
    acc_lo, acc_hi = boot_ci['acc']
    sens_lo, sens_hi = boot_ci['sens']
    spec_lo, spec_hi = boot_ci['spec']
    p_val = fisher_p_value(y_true, y_pred_med)

    pd.DataFrame({
        'path': all_paths, 'y_true': y_true, 'y_score': y_score,
        'y_pred_foldthr': y_pred_foldthr, 'y_pred_medianthr': y_pred_med,
        'fold_threshold': all_thr,
    }).to_csv(os.path.join(out_dir, 'oof_predictions.csv'), index=False)
    pd.DataFrame({'fpr': fpr, 'tpr': tpr, 'thresholds': roc_thr}).to_csv(
        os.path.join(out_dir, 'roc_curve.csv'), index=False)
    pd.DataFrame({'precision': prec, 'recall': rec, 'thresholds': np.append(pr_thr, np.nan)}).to_csv(
        os.path.join(out_dir, 'pr_curve.csv'), index=False)
    pd.DataFrame({'TN':[tn],'FP':[fp],'FN':[fn],'TP':[tp]}).to_csv(
        os.path.join(out_dir, 'confusion_matrix.csv'), index=False)

    report = classification_report(
        y_true, y_pred_med, target_names=['normal(0)', 'absent(1)'], digits=4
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
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.legend(); plt.title('ROC'); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'roc_curve.png'), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(rec, prec, label=f"PR (AP={ap:.3f})")
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.legend(); plt.title('Precision-Recall'); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'pr_curve.png'), dpi=200)
    plt.close()

    cm = np.array([[tn, fp], [fn, tp]])
    plt.figure()
    im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix'); plt.colorbar(im)
    plt.xticks([0,1], ['normal','absent']); plt.yticks([0,1], ['normal','absent'])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i,j],'d'), ha='center',
                     color='white' if cm[i,j]>cm.max()/2 else 'black')
    plt.ylabel('True'); plt.xlabel('Predicted')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'cm.png'), dpi=200)
    plt.close()

    return {
        'roc_auc': float(auc_roc), 'ap': float(ap),
        'accuracy': float(accuracy), 'sensitivity': float(sensitivity),
        'specificity': float(specificity), 'p_value_fisher': float(p_val)
    }

# ------------------------------
# Main
# ------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)

    # 仅为兼容保留（不再使用）
    parser.add_argument('--backbone', type=str, default='ViT-B-16')
    parser.add_argument('--pretrained', type=str, default='laion2b_s34b_b88k')

    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default=f'out_nb_hogpca_linear_{timestamp()}')
    parser.add_argument('--n_bootstrap', type=int, default=2000)

    # 新增：HOG & PCA 超参数
    parser.add_argument('--hog_orientations', type=int, default=9)
    parser.add_argument('--hog_pixels_per_cell', type=int, default=8)
    parser.add_argument('--hog_cells_per_block', type=int, default=2)
    parser.add_argument('--pca_dim', type=int, default=128)

    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print("Feature extractor: HOG (grayscale) + PCA (fit on train fold)")

    hog_tf = build_hog_preprocess(args.image_size)

    print("Indexing dataset …")
    dataset = USImageFolder(args.data_root, None, hog_tf)
    print(f"Total images: {len(dataset)}")

    print("Running HOG+PCA linear probe (LOOCV) …")
    y_true, y_score, y_pred_foldthr, paths, thrs, all_img_feats, labels = run_linear_probe(
        dataset, hog_tf, device,
        pca_dim=args.pca_dim,
        hog_orient=args.hog_orientations,
        hog_ppc=args.hog_pixels_per_cell,
        hog_cpb=args.hog_cells_per_block
    )

    print("Computing PCA & t-SNE for visualization …")
    _ = pca_and_save(all_img_feats, labels, paths, args.out_dir)
    _ = tsne_and_save(all_img_feats, labels, paths, args.out_dir, seed=args.seed)

    print("Saving metrics …")
    compute_and_save(y_true, y_score, y_pred_foldthr, paths, thrs, args.out_dir,
                     auc_ci='bootstrap', n_bootstrap=args.n_bootstrap)
