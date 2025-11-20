import matplotlib.pyplot as plt
import matplotlib.transforms as transforms  # 新增

# Data...
models = [
    "CLIP(ViT-B/16)+LR",
    "ResNet18+LR",
    "VGG16+LR",
    "CLIP(ViT-B/16)+SVM",
    "CLIP(ViT-B/16)+MLP",
    "HOG+PCA+LR"
]

auc = [0.9545, 0.9091, 0.8182, 0.9091, 0.8636, 0.5455]
ci_low = [0.8636, 0.7727, 0.6364, 0.7727, 0.7273, 0.3182]
ci_high = [1.0000, 1.000, 0.9545, 1.000, 1.000, 0.7273]

err_low = [a - l for a, l in zip(auc, ci_low)]
err_high = [h - a for a, h in zip(auc, ci_high)]
ypos = list(range(len(models)))

title_fontsize = 16
axis_label_fontsize = 14
tick_fontsize = 12
annotation_fontsize = 10

fig, ax = plt.subplots(figsize=(8, 3))  # 用面向对象写法更清晰
ax.errorbar(auc, ypos, xerr=[err_low, err_high],
            fmt='o', capsize=2, markersize=3)

ax.set_yticks(ypos)
ax.set_yticklabels(models, fontsize=tick_fontsize)
ax.set_xlabel("Accuracy (95% CI)", fontsize=axis_label_fontsize)
ax.set_title("Forest plot of Accuracy",
             fontsize=title_fontsize, pad=10)
ax.set_xlim(0.25, 1.005)  # 这里只需要到 1.0

ax.tick_params(axis='x', labelsize=tick_fontsize)

# ---- 关键部分：在黑框右侧标注 AUC [CI] ----
# x 用轴坐标（0左，1右），y 用数据坐标
trans = transforms.blended_transform_factory(ax.transAxes, ax.transData)

for y, a, lo, hi in zip(ypos, auc, ci_low, ci_high):
    label = f"{a:.4f} [{lo:.4f}-{hi:.4f}]"
    # x=1.01 表示略微在右侧黑框外一点点
    ax.text(1.01, y, label,
            transform=trans,
            va='center', ha='left',
            fontsize=annotation_fontsize,
            clip_on=False)  # 不被坐标轴裁剪

plt.tight_layout(pad=1.0)
out_path = "./forest_auc.png"
fig.savefig(out_path, dpi=1200, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)

out_path
