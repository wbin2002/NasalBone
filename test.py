#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nasal Bone Absent vs Normal — CLIP Small-Data Pipeline (LOOCV)
+ Stats/Robustness/Curves/Ablation Summary
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, classification_report
)
from sklearn.calibration import calibration_curve
import scipy.stats
import open_clip


# ---- JSON/CSV 友好型转换工具 ----
def _to_py(o):
    import numpy as _np
    if isinstance(o, (_np.integer, )):
        return int(o)
    if isinstance(o, (_np.floating, )):
        return float(o)
    if isinstance(o, _np.ndarray):
        return o.tolist()
    return o


# ---------------- utils (保持不变/少量补充) ----------------
def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def timestamp(): return time.strftime("%Y%m%d-%H%M%S")
def ensure_dir(p:str): Path(p).mkdir(parents=True, exist_ok=True)

from PIL import Image
def to3ch(img: Image.Image) -> Image.Image:
    if img.mode == 'L': return Image.merge('RGB', (img,img,img))
    return img if img.mode=='RGB' else img.convert('RGB')

class USImageFolder(torch.utils.data.Dataset):
    def __init__(self, root, preprocess_train, preprocess_test):
        self.samples=[]
        class_to_idx={"normal":0,"absent":1}
        for cls in ["normal","absent"]:
            d=Path(root)/cls
            if not d.exists(): raise FileNotFoundError(f"Missing {d}")
            for p in sorted(d.rglob('*')):
                if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
                    self.samples.append((str(p), class_to_idx[cls]))
        if not self.samples: raise RuntimeError("No images found.")
        self.preprocess_train=preprocess_train; self.preprocess_test=preprocess_test
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path,label=self.samples[idx]
        img = Image.open(path).convert('L'); img = to3ch(img)
        return img,label,path

def build_transforms(image_size=224):
    train_tf=transforms.Compose([
        transforms.Resize(int(image_size*1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(5, fill=0),
        transforms.ColorJitter(0.1,0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466,0.4578275,0.40821073),
                             std=(0.26862954,0.26130258,0.27577711)),
    ])
    test_tf=transforms.Compose([
        transforms.Resize(int(image_size*1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466,0.4578275,0.40821073),
                             std=(0.26862954,0.26130258,0.27577711)),
    ])
    return train_tf,test_tf

@torch.no_grad()
def encode_images(model, images: torch.Tensor, device):
    feats=model.encode_image(images.to(device))
    return feats/feats.norm(dim=-1, keepdim=True)

def leave_one_out_indices(N):
    for i in range(N):
        yield [j for j in range(N) if j!=i],[i]

def youden_threshold(y_true, y_score):
    fpr,tpr,thr=roc_curve(y_true,y_score)
    j=tpr-fpr; k=np.argmax(j); return float(thr[k])

# ---------------- 主方法：CLIP + LR (LOOCV) ----------------
def run_linear_probe(model, dataset, test_tf, device):
    model.eval()
    all_img_feats=[]
    for idx in range(len(dataset)):
        img,_,_=dataset[idx]
        x=test_tf(img).unsqueeze(0)
        feats=encode_images(model,x,device)
        all_img_feats.append(feats.cpu().numpy()[0])
    all_img_feats=np.stack(all_img_feats,axis=0)
    labels=np.array([dataset[i][1] for i in range(len(dataset))])
    paths=[dataset[i][2] for i in range(len(dataset))]

    all_scores,all_true,all_pred,all_thr=[],[],[],[]
    for train_idx,test_idx in leave_one_out_indices(len(dataset)):
        Xtr,ytr=all_img_feats[train_idx],labels[train_idx]
        Xte,yte=all_img_feats[test_idx],labels[test_idx]
        clf=LogisticRegression(max_iter=200,class_weight='balanced',C=1.0,solver='liblinear')
        clf.fit(Xtr,ytr)
        thr=youden_threshold(ytr, clf.predict_proba(Xtr)[:,1])
        s=float(clf.predict_proba(Xte)[:,1][0]); yhat=int(s>=thr)
        all_scores.append(s); all_true.append(int(yte[0])); all_pred.append(yhat); all_thr.append(thr)
    return all_true,all_scores,all_pred,paths,all_thr,all_img_feats,labels

# ---------------- 统计增强：CI / Fisher / Brier / 校准 / DCA ----------------
def bootstrap_metrics_ci(y_true, y_pred_bin, n_bootstrap=2000, seed=42):
    rng=np.random.RandomState(seed); y_true=np.asarray(y_true); y_pred_bin=np.asarray(y_pred_bin); N=len(y_true)
    acc_list,sens_list,spec_list=[],[],[]
    for _ in range(n_bootstrap):
        idx=rng.randint(0,N,N); yt,yp=y_true[idx],y_pred_bin[idx]
        tn,fp,fn,tp=confusion_matrix(yt,yp,labels=[0,1]).ravel()
        acc=(tp+tn)/max(1,tp+tn+fp+fn); sens=tp/max(1,tp+fn); spec=tn/max(1,tn+fp)
        acc_list.append(acc); sens_list.append(sens); spec_list.append(spec)
    def pct_ci(a): lo,hi=np.percentile(a,[2.5,97.5]); return float(lo),float(hi)
    return {'acc':pct_ci(acc_list),'sens':pct_ci(sens_list),'spec':pct_ci(spec_list)}

def fisher_p_value(y_true,y_pred_bin):
    tn,fp,fn,tp=confusion_matrix(y_true,y_pred_bin,labels=[0,1]).ravel()
    _,p=scipy.stats.fisher_exact(np.array([[tp,fn],[fp,tn]]),alternative='two-sided'); return float(p)

def brier_ece(y_true, y_prob, n_bins=10):
    y_true=np.asarray(y_true); y_prob=np.asarray(y_prob)
    brier=np.mean((y_prob - y_true)**2)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
    ece = np.sum(np.abs(prob_true - prob_pred)) / len(prob_true)
    return float(brier), float(ece), prob_true, prob_pred

def decision_curve(y_true, y_prob, thresholds):
    # net benefit = TP/N - FP/N * (pt/(1-pt))
    y_true=np.asarray(y_true); y_prob=np.asarray(y_prob); N=len(y_true)
    rows=[]
    for pt in thresholds:
        y_pred=(y_prob>=pt).astype(int)
        tn,fp,fn,tp=confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
        net = (tp/N) - (fp/N) * (pt/(1-pt))
        rows.append({'pt':pt,'net_benefit':net})
    return pd.DataFrame(rows)

# ---------------- t-SNE / PCA (保持你的实现) ----------------
def tsne_and_save(all_img_feats, labels, paths, out_dir, seed=42):
    feats=np.asarray(all_img_feats); labels=np.asarray(labels); N=feats.shape[0]
    if N<3:
        print(f"[t-SNE] skipped because N={N}"); 
        pd.DataFrame({'path':paths,'label':labels,'tsne_x':[np.nan]*N,'tsne_y':[np.nan]*N}).to_csv(os.path.join(out_dir,'tsne_coords.csv'),index=False)
        return None
    safe_perp=min(30,N-1,10)
    coords_2d=TSNE(n_components=2,init='pca',learning_rate='auto',random_state=seed,perplexity=safe_perp).fit_transform(feats)
    pd.DataFrame({'path':paths,'label':labels,'tsne_x':coords_2d[:,0],'tsne_y':coords_2d[:,1]}).to_csv(os.path.join(out_dir,'tsne_coords.csv'),index=False)
    plt.figure(); plotted=False
    for cls_val,cls_name,marker in [(0,'normal','o'),(1,'absent','s')]:
        sel=labels==cls_val
        if np.any(sel):
            plt.scatter(coords_2d[sel,0],coords_2d[sel,1],label=f"{cls_name} (n={sel.sum()})",alpha=0.85,marker=marker); plotted=True
    plt.xlabel('t-SNE 1'); plt.ylabel('t-SNE 2'); plt.title(f't-SNE of CLIP Embeddings (perplexity={safe_perp})')
    if plotted: plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,'tsne_scatter.png'),dpi=200); plt.close()
    return coords_2d

def pca_and_save(all_img_feats, labels, paths, out_dir):
    feats=np.asarray(all_img_feats); labels=np.asarray(labels); N=feats.shape[0]
    if N<2:
        print(f"[PCA] skipped because N={N}")
        pd.DataFrame({'path':paths,'label':labels,'pca_x':[np.nan]*N,'pca_y':[np.nan]*N,'var_exp_1':[np.nan]*N,'var_exp_2':[np.nan]*N}).to_csv(os.path.join(out_dir,'pca_coords.csv'),index=False)
        return None
    pca=PCA(n_components=2,random_state=0); coords=pca.fit_transform(feats); var=pca.explained_variance_ratio_
    pd.DataFrame({'path':paths,'label':labels,'pca_x':coords[:,0],'pca_y':coords[:,1],'var_exp_1':[var[0]]*N,'var_exp_2':[var[1]]*N}).to_csv(os.path.join(out_dir,'pca_coords.csv'),index=False)
    plt.figure(); plotted=False
    for cls_val,cls_name,marker in [(0,'normal','o'),(1,'absent','s')]:
        sel=labels==cls_val
        if np.any(sel):
            plt.scatter(coords[sel,0],coords[sel,1],label=f"{cls_name} (n={sel.sum()})",alpha=0.85,marker=marker); plotted=True
    plt.xlabel(f'PCA 1 ({var[0]*100:.1f}% var)'); plt.ylabel(f'PCA 2 ({var[1]*100:.1f}% var)'); plt.title('PCA of CLIP Embeddings')
    if plotted: plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,'pca_scatter.png'),dpi=200); plt.close()
    return coords

# ---------------- 阈值敏感性 + McNemar ----------------
def f1_opt_threshold(y_true, y_prob):
    prec,rec,thr = precision_recall_curve(y_true,y_prob)
    thr = np.append(thr,1.0)  # 对齐长度
    f1 = 2*prec*rec/(prec+rec+1e-12)
    k = np.nanargmax(f1)
    return float(thr[k])

def metrics_from_threshold(y_true, y_prob, thr):
    y_pred=(y_prob>=thr).astype(int)
    tn,fp,fn,tp=confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
    eps=1e-12
    acc=(tp+tn)/(tp+tn+fp+fn+eps); sens=tp/(tp+fn+eps); spec=tn/(tn+fp+eps)
    auc=roc_auc_score(y_true,y_prob); ap=average_precision_score(y_true,y_prob)
    return {'thr':thr,'auc':float(auc),'ap':float(ap),'acc':float(acc),'sens':float(sens),'spec':float(spec),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def mcnemar_test(y_pred_a, y_pred_b, y_true):
    # 只比较不一致的错误
    a_wrong = (y_pred_a != y_true)
    b_wrong = (y_pred_b != y_true)
    b01 = np.sum((~a_wrong) & b_wrong)
    b10 = np.sum(a_wrong & (~b_wrong))
    if (b01 + b10) > 0:
        p = scipy.stats.binomtest(min(b01, b10), n=b01 + b10, p=0.5, alternative='two-sided').pvalue
    else:
        p = 1.0
    return float(p), int(b01), int(b10)


# ---------------- 样本效率曲线 ----------------
def few_shot_curve(all_img_feats, labels, sizes=(4,8,12,16,20), repeats=200, seed=42, out_dir=None):
    rng=np.random.RandomState(seed); X=np.asarray(all_img_feats); y=np.asarray(labels); N=len(y)
    rows=[]
    for s in sizes:
        if s>=N: continue
        aucs=[]; sens=[]; spes=[]
        for _ in range(repeats):
            # 分层抽样 s 个训练（尽量保持类别比）
            idx_pos=np.where(y==1)[0]; idx_neg=np.where(y==0)[0]
            n_pos=max(1, int(round(s * (y.mean())))); n_neg=s-n_pos
            tr_pos=rng.choice(idx_pos, size=min(n_pos,len(idx_pos)), replace=len(idx_pos)<n_pos)
            tr_neg=rng.choice(idx_neg, size=min(n_neg,len(idx_neg)), replace=len(idx_neg)<n_neg)
            tr=np.concatenate([tr_pos,tr_neg]); te=np.array([i for i in range(N) if i not in set(tr.tolist())])
            clf=LogisticRegression(max_iter=200,class_weight='balanced',C=1.0,solver='liblinear')
            clf.fit(X[tr], y[tr])
            prob=clf.predict_proba(X[te])[:,1]
            aucs.append(roc_auc_score(y[te], prob))
            yhat=(prob>=0.5).astype(int)
            tn,fp,fn,tp=confusion_matrix(y[te],yhat,labels=[0,1]).ravel()
            sens.append(tp/max(1,tp+fn)); spes.append(tn/max(1,tn+fp))
        rows.append({'train_n':s,'auc_mean':np.mean(aucs),'auc_ci_lo':np.percentile(aucs,2.5),'auc_ci_hi':np.percentile(aucs,97.5),
                     'sens_mean':np.mean(sens),'spec_mean':np.mean(spes)})
    df=pd.DataFrame(rows)
    if out_dir:
        df.to_csv(os.path.join(out_dir,'fewshot_curve.csv'),index=False)
        # 画图
        plt.figure()
        plt.plot(df['train_n'], df['auc_mean'], marker='o'); 
        plt.fill_between(df['train_n'], df['auc_ci_lo'], df['auc_ci_hi'], alpha=0.2)
        plt.xlabel('Train size'); plt.ylabel('AUC'); plt.title('Few-shot learning curve (CLIP+LR)')
        plt.tight_layout(); plt.savefig(os.path.join(out_dir,'fewshot_curve.png'),dpi=200); plt.close()
    return df

# ---------------- 鲁棒性测试 ----------------
def _pil_to_tensor(img_pil, test_tf): return test_tf(img_pil).unsqueeze(0)

def _global_lr_fit_predict(X, y):
    clf=LogisticRegression(max_iter=200,class_weight='balanced',C=1.0,solver='liblinear'); clf.fit(X,y); return clf

def _perturbations():
    # name, lambda PIL->PIL
    return [
        ('noise_0.02', lambda im: Image.fromarray(np.uint8(np.clip(
            np.array(im).astype(np.float32) + np.random.normal(0, 0.02*255, im.size[::-1] + (3,)), 0, 255)))),
        ('noise_0.05', lambda im: Image.fromarray(np.uint8(np.clip(
            np.array(im).astype(np.float32) + np.random.normal(0, 0.05*255, im.size[::-1] + (3,)), 0, 255)))),
        ('blur_3',     lambda im: im.filter(ImageFilter.GaussianBlur(radius=3))),
        ('blur_5',     lambda im: im.filter(ImageFilter.GaussianBlur(radius=5))),
        ('contrast_0.8', lambda im: transforms.functional.adjust_contrast(im, 0.8)),
        ('contrast_1.2', lambda im: transforms.functional.adjust_contrast(im, 1.2)),
        ('rotate_5',   lambda im: im.rotate(5, fillcolor=0)),
        ('rotate_-5',  lambda im: im.rotate(-5, fillcolor=0)),
        ('down_0.5',   lambda im: im.resize((im.width//2, im.height//2), Image.BILINEAR).resize(im.size, Image.BILINEAR)),
    ]


def robustness_eval(model, dataset, test_tf, feats_all, labels, out_dir, device):
    # 用全数据拟合一个全局 LR，再对扰动图重算概率并评估
    X=np.asarray(feats_all); y=np.asarray(labels)
    clf=_global_lr_fit_predict(X,y)
    base_probs = clf.predict_proba(X)[:,1]
    base_auc = roc_auc_score(y, base_probs)
    rows=[{'variant':'baseline_globalLR','auc':base_auc}]
    for name,aug in _perturbations():
        probs=[]
        for i in range(len(dataset)):
            img,_,_=dataset[i]; img_aug=aug(img.convert('RGB'))
            x=test_tf(img_aug).unsqueeze(0); feat=encode_images(model,x,device).cpu().numpy()[0]
            p=clf.predict_proba(feat.reshape(1,-1))[:,1][0]; probs.append(p)
        auc=roc_auc_score(y, np.array(probs))
        rows.append({'variant':name,'auc':auc})
    df=pd.DataFrame(rows); df.to_csv(os.path.join(out_dir,'robustness_auc.csv'),index=False)
    # 画图
    plt.figure(figsize=(8,3.6))
    labels_x=[r['variant'] for r in rows]; vals=[r['auc'] for r in rows]
    plt.plot(range(len(vals)), vals, marker='o'); plt.xticks(range(len(vals)), labels_x, rotation=45, ha='right')
    plt.ylabel('AUC'); plt.title('Robustness (global LR, no retrain)')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,'robustness_auc.png'),dpi=200); plt.close()
    return df

# ---------------- 遮挡敏感性（基于全局 LR） ----------------
def occlusion_sensitivity(model, dataset, test_tf, feats_all, labels, out_dir, device, win=24, stride=16):
    X=np.asarray(feats_all); y=np.asarray(labels)
    clf=_global_lr_fit_predict(X,y)
    maps=[]
    for i in range(len(dataset)):
        img,label,path=dataset[i]
        img = img.convert('RGB').resize((224,224))
        base_p = clf.predict_proba( encode_images(model, _pil_to_tensor(img,test_tf), device).cpu().numpy() )[:,1][0]
        img_arr=np.array(img)
        H,W=img_arr.shape[:2]
        heat=np.zeros((H,W),dtype=np.float32)
        counts=np.zeros((H,W),dtype=np.float32)
        for y0 in range(0,H-win+1,stride):
            for x0 in range(0,W-win+1,stride):
                patch=img_arr.copy()
                patch[y0:y0+win, x0:x0+win]=0  # 擦除
                p = clf.predict_proba( encode_images(model, _pil_to_tensor(Image.fromarray(patch), test_tf), device).cpu().numpy() )[:,1][0]
                drop = base_p - p
                heat[y0:y0+win, x0:x0+win] += drop; counts[y0:y0+win, x0:x0+win]+=1
        heat = np.divide(heat, np.maximum(counts,1))
        heat = (heat - heat.min())/(heat.max()-heat.min()+1e-12)
        maps.append(heat)
        plt.figure(); plt.imshow(img.convert('L'),cmap='gray'); plt.imshow(heat,cmap='jet',alpha=0.4); plt.axis('off')
        plt.title('Occlusion sensitivity'); plt.tight_layout()
        plt.savefig(os.path.join(out_dir,f'occlusion_{i:03d}.png'),dpi=200,bbox_inches='tight',pad_inches=0); plt.close()
    np.save(os.path.join(out_dir,'occlusion_maps.npy'), np.stack(maps))
    return maps

# ---------------- 主指标保存（加入 Brier/ECE/DCA/阈值敏感性/McNemar） ----------------
def compute_and_save(all_true, all_scores, all_pred, all_paths, all_thr, out_dir,
                     auc_ci='bootstrap', n_bootstrap=2000, seed=42):
    y_true=np.array(all_true); y_score=np.array(all_scores); thr_med=float(np.median(all_thr)) if len(all_thr)>0 else 0.5
    # 三种阈值
    thr_youden = thr_med  # 已按 youden
    thr_05 = 0.5
    thr_f1 = f1_opt_threshold(y_true, y_score)
    # 指标
    res_youden = metrics_from_threshold(y_true,y_score,thr_youden)
    res_05     = metrics_from_threshold(y_true,y_score,thr_05)
    res_f1     = metrics_from_threshold(y_true,y_score,thr_f1)
    # McNemar: youden vs 0.5
    y_pred_youden = (y_score>=thr_youden).astype(int)
    y_pred_05     = (y_score>=thr_05).astype(int)
    mcn_p, b01, b10 = mcnemar_test(y_pred_youden, y_pred_05, y_true)
    # Brier + ECE + DCA
    brier,ece,prob_true,prob_pred = brier_ece(y_true,y_score,n_bins=10)
    dca_df = decision_curve(y_true,y_score, thresholds=np.linspace(0.1,0.9,9))
    dca_df.to_csv(os.path.join(out_dir,'dca_curve.csv'), index=False)
    plt.figure(); plt.plot(dca_df['pt'], dca_df['net_benefit'], marker='o'); plt.xlabel('Threshold probability'); plt.ylabel('Net benefit'); plt.title('Decision Curve (CLIP+LR)')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,'dca_curve.png'),dpi=200); plt.close()
    # 校准曲线
    plt.figure(); plt.plot(prob_pred, prob_true, marker='o'); plt.plot([0,1],[0,1],'--',lw=1)
    plt.xlabel('Predicted probability'); plt.ylabel('Observed positive fraction'); plt.title('Calibration')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,'calibration.png'),dpi=200); plt.close()
    # ROC/PR/CM 与文本（沿用你的写法，略）
    fpr,tpr,_=roc_curve(y_true,y_score); ap=average_precision_score(y_true,y_score)
    try: auc_roc=roc_auc_score(y_true,y_score)
    except: auc_roc=float('nan')
    boot_ci=bootstrap_metrics_ci(y_true, y_pred_youden, n_bootstrap=n_bootstrap, seed=seed)
    tn,fp,fn,tp=confusion_matrix(y_true,y_pred_youden,labels=[0,1]).ravel()
    # 保存 CSV
    pd.DataFrame({'path':all_paths,'y_true':y_true,'y_score':y_score,'thr_youden':thr_youden,'thr_05':thr_05,'thr_f1':thr_f1}).to_csv(os.path.join(out_dir,'oof_predictions.csv'),index=False)
    # 图
    plt.figure(); plt.plot(fpr,tpr,label=f"ROC (AUC={auc_roc:.3f})"); plt.plot([0,1],[0,1],'--',lw=1)
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(out_dir,'roc_curve.png'),dpi=200); plt.close()
    prec,rec,_=precision_recall_curve(y_true,y_score); plt.figure(); plt.plot(rec,prec,label=f"PR (AP={ap:.3f})")
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(out_dir,'pr_curve.png'),dpi=200); plt.close()
    cm=np.array([[tn,fp],[fn,tp]]); plt.figure(); im=plt.imshow(cm,interpolation='nearest',cmap=plt.cm.Blues); plt.colorbar(im)
    plt.xticks([0,1],['normal','absent']); plt.yticks([0,1],['normal','absent']); 
    for i in range(2):
        for j in range(2):
            plt.text(j,i,format(cm[i,j],'d'),ha='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir,'cm.png'),dpi=200); plt.close()
    # 文本
    with open(os.path.join(out_dir,'metrics_summary.txt'),'w',encoding='utf-8') as f:
        f.write(f"ROC-AUC: {auc_roc:.4f}\nPR-AUC (AP): {ap:.4f}\n")
        f.write(f"Thresholds: youden={thr_youden:.4f}, 0.5={thr_05:.4f}, f1={thr_f1:.4f}\n\n")
        for name,res in [('youden',res_youden),('thr0.5',res_05),('f1opt',res_f1)]:
            f.write(f"[{name}] ACC={res['acc']:.4f}, SEN={res['sens']:.4f}, SPEC={res['spec']:.4f}  (TP={res['tp']},FN={res['fn']},TN={res['tn']},FP={res['fp']})\n")
        f.write("\n")
        f.write(f"Brier={brier:.4f}, ECE={ece:.4f}\n")
        f.write(f"McNemar (youden vs 0.5): p={mcn_p:.4f} (b01={b01}, b10={b10})\n")
        ci=bootstrap_metrics_ci(y_true, y_pred_youden, n_bootstrap=n_bootstrap, seed=seed)
        f.write(f"95% bootstrap CI — ACC:{ci['acc'][0]:.3f}-{ci['acc'][1]:.3f}, SEN:{ci['sens'][0]:.3f}-{ci['sens'][1]:.3f}, SPEC:{ci['spec'][0]:.3f}-{ci['spec'][1]:.3f}\n")
    # 供 ablation_summary.csv
    row = {'variant':'baseline_youden','auc':auc_roc,'ap':ap,'acc':res_youden['acc'],'sens':res_youden['sens'],'spec':res_youden['spec'],
           'brier':brier,'ece':ece,'tp':tp,'fn':fn,'tn':tn,'fp':fp}
    return row

# ---------------- Main ----------------
if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data_root',type=str,required=True)
    parser.add_argument('--backbone',type=str,default='ViT-B-16')
    parser.add_argument('--pretrained',type=str,default='laion2b_s34b_b88k')
    parser.add_argument('--image_size',type=int,default=224)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--out_dir',type=str,default=f'out_nbclip_linear_{timestamp()}')
    parser.add_argument('--n_bootstrap',type=int,default=2000)
    # 新增可选开关（默认全部开启；你也可以加 --no_xxx 关掉）
    parser.add_argument('--do_fewshot', action='store_true', default=True)
    parser.add_argument('--do_robust', action='store_true', default=True)
    parser.add_argument('--do_occlusion', action='store_true', default=True)
    args=parser.parse_args()

    set_seed(args.seed); ensure_dir(args.out_dir)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading CLIP {args.backbone} ({args.pretrained}) …")
    model,_,_=open_clip.create_model_and_transforms(args.backbone,pretrained=args.pretrained)
    model=model.to(device)

    _,test_tf=build_transforms(args.image_size)
    print("Indexing dataset …")
    dataset=USImageFolder(args.data_root,None,test_tf)
    print(f"Total images: {len(dataset)}")

    print("Running linear probe (LOOCV) …")
    y_true,y_score,y_pred_foldthr,paths,thrs,all_img_feats,labels = run_linear_probe(model,dataset,test_tf,device)

    print("Computing PCA & t-SNE …")
    _=pca_and_save(all_img_feats,labels,paths,args.out_dir)
    _=tsne_and_save(all_img_feats,labels,paths,args.out_dir,seed=args.seed)

    print("Saving metrics / calibration / DCA / threshold sensitivity …")
    summary_row = compute_and_save(y_true,y_score,y_pred_foldthr,paths,thrs,args.out_dir,auc_ci='bootstrap',n_bootstrap=args.n_bootstrap,seed=args.seed)

    # ---- Few-shot learning curve
    abl_rows=[summary_row]
    if args.do_fewshot:
        print("Few-shot learning curve …")
        df_fs = few_shot_curve(all_img_feats, labels, out_dir=args.out_dir)
        # 记录末端点到 ablation
        if df_fs is not None and len(df_fs):
            abl_rows.append({'variant':'fewshot_last','auc':float(df_fs.iloc[-1]['auc_mean']),
                             'ap':np.nan,'acc':np.nan,'sens':float(df_fs.iloc[-1]['sens_mean']),
                             'spec':float(df_fs.iloc[-1]['spec_mean']),'brier':np.nan,'ece':np.nan,
                             'tp':np.nan,'fn':np.nan,'tn':np.nan,'fp':np.nan})

    # ---- Robustness
    if args.do_robust:
        print("Robustness analysis …")
        df_rb = robustness_eval(model, dataset, test_tf, all_img_feats, labels, args.out_dir, device)
        for _,r in df_rb.iterrows():
            abl_rows.append({'variant':f"robust_{r['variant']}",'auc':float(r['auc']),'ap':np.nan,'acc':np.nan,'sens':np.nan,'spec':np.nan,'brier':np.nan,'ece':np.nan,'tp':np.nan,'fn':np.nan,'tn':np.nan,'fp':np.nan})

    # ---- Occlusion sensitivity maps
    if args.do_occlusion:
        print("Occlusion sensitivity …")
        _ = occlusion_sensitivity(model, dataset, test_tf, all_img_feats, labels, args.out_dir, device)

    # ---- 汇总
    df_ablation = pd.DataFrame(abl_rows)
    df_ablation.to_csv(os.path.join(args.out_dir,'ablation_summary.csv'), index=False)
    print(json.dumps({k: _to_py(v) for k, v in abl_rows[0].items()},
                 indent=2, ensure_ascii=False))

    print(f"Done. Results saved to: {args.out_dir}")
