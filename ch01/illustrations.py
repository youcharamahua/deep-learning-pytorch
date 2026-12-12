"""第 1 讲配图。使用学生包中的 MNIST 原始 IDX 和 examples/cat.jpg。"""
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from torch.nn.functional import conv2d

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "review"
INK, GREEN, RUST = "#163149", "#006963", "#AE4920"
mpl.rcParams.update({"font.family": "Microsoft YaHei",
                     "text.color": INK, "axes.titlecolor": INK,
                     "font.size": 12, "axes.unicode_minus": False})


def sheet(title, subtitle):
    fig = plt.figure(figsize=(12, 6.45), dpi=140, facecolor="#f7f8f5")
    fig.text(.05, .90, title, size=20, weight="bold")
    fig.text(.05, .84, subtitle, size=12, color=GREEN)
    return fig


def panel(fig, xywh, a, title, **kwargs):
    ax = fig.add_axes(xywh)
    ax.imshow(a, interpolation="nearest", **kwargs)
    ax.set_axis_off()
    ax.set_title(title, fontsize=12, pad=9)
    return ax


def digit():
    root = DATA / "MNIST" / "raw"
    x = np.fromfile(root / "t10k-images-idx3-ubyte", "u1", offset=16).reshape(-1, 28, 28)
    y = np.fromfile(root / "t10k-labels-idx1-ubyte", "u1", offset=8)
    keep = ~x[:, :, -4:].any(axis=(1, 2))
    right = np.zeros_like(x)
    right[:, :, 4:] = x[:, :, :-4]
    fig = sheet("1.1   固定位置的加权求和", "人工规则  /  框内亮度达到满分的一半就通过。橙框固定，笔画向右移动。")
    toy = np.tile([0, 0, 1, 0, 0], (3, 1))
    for i, (tiny, images) in enumerate([(toy, x), (np.roll(toy, 1, axis=1), right)]):
        ax = panel(fig, [.05 + i*.23, .47, .205, .31], tiny,
                   ["示意图 · 原位置", "示意图 · 右移一格"][i], cmap="gray", vmin=0, vmax=1)
        for r, c in np.ndindex(tiny.shape):
            ax.text(c, r, str(tiny[r, c]), color="black" if tiny[r, c] else "white",
                    ha="center", va="center", fontsize=12)
        ax.add_patch(Rectangle((1.5, -.47), 1, 2.94, ec="#ff9c48", fill=False, lw=2))
        score = tiny[:, 2].sum()
        fig.text(.1525+i*.23, .44, f"框内得分   {score} / 3", ha="center", color=RUST)
        ax = panel(fig, [.515+i*.23, .41, .205, .35], images[2],
                   ["MNIST · 原图", "MNIST · 右移四格"][i], cmap="gray", vmin=0, vmax=255)
        ax.add_patch(Rectangle((13.5, 9.5), 1, 8, ec="#ff9c48", fill=False, lw=1.6))
        scores = images[:, 10:18, 14].sum(axis=1)
        fig.text(.6175+i*.23, .35, f"框内得分   {scores[2]} / 2040", ha="center", color=RUST)
        for group in [y == 1, y != 1]:
            print("Shift", i*4, "digit", "1" if group[2] else "other",
                  "pass/total", (scores[keep & group] >= 1020).sum(), (keep & group).sum())
    fig.text(.05, .226, "观察位置", weight="bold", color=GREEN)
    fig.text(.16, .226, "左侧只看中间一列。右侧只看第 14 列、第 10 至 17 行的八个像素，行列从 0 算起。")
    fig.text(.05, .15, "判断依据", weight="bold", color=GREEN)
    fig.text(.16, .15, "右图笔画完整，框内却已全黑。分数告诉我们这个位置有多亮，无法单独确定数字类别。")
    fig.text(.05, .055, "数据来源    MNIST 测试集 · 样本索引 2，标签 1     /     右移时左侧补零", fontsize=10, color="#52687a")
    fig.savefig(OUT / "01-position.png")
    plt.close(fig)


def response(a):
    k = np.tile([-1, 2, -1], (3, 1))
    image, kernel = (torch.tensor(z, dtype=torch.float32)[None, None] for z in (a, k))
    return conv2d(image, kernel)[0, 0].numpy()


def photograph():
    rgb = Image.open(DATA / "examples" / "cat.jpg").convert("RGB")
    a = np.asarray(rgb.convert("L"), dtype=np.int32)
    x, y = 952, 838
    patch = a[y-1:y+2, x-1:x+2]
    rows = patch @ np.array([-1, 2, -1])
    z = response(a)
    assert z[y-1, x-1] == rows.sum()
    toy = np.tile([0, 0, 1, 0, 0], (3, 1))
    print("toy", response(toy), response(np.roll(toy, 1, 1)))
    print("pixels", patch, "rows", rows, "sum", rows.sum())
    fig = sheet("1.3   卷积运算与局部特征提取", "固定卷积核  /  每行用中间像素的两倍减去左右像素，再将三行的结果相加。")
    ax = panel(fig, [.04, .315, .185, .427], rgb, "原图与取样区域")
    radius = 100
    ax.add_patch(Rectangle((x-radius, y-radius), 201, 201, ec="#ffb644", lw=2, fill=False))
    ax = panel(fig, [.255, .325, .218, .406], a[y-100:y+101, x-100:x+101],
               "局部灰度图", cmap="gray", vmin=0, vmax=255)
    ax.plot(100, 100, "o", ms=13, mec="#ffb644", mfc="none", mew=2)
    ax = panel(fig, [.501, .325, .218, .406], patch, "圆心处的九个灰度值",
               cmap="gray", vmin=0, vmax=255)
    for r, c in np.ndindex(3, 3):
        ax.text(c, r, str(patch[r, c]), color="white", ha="center", va="center", size=16)
    ax.add_patch(Rectangle((.5, -.48), 1, 2.96, ec="#ffb644", lw=2, fill=False))
    ax = panel(fig, [.747, .325, .218, .406], z[y-101:y+100, x-101:x+100],
               "同一区域的卷积响应", cmap="RdBu_r", vmin=-150, vmax=150)
    ax.plot(100, 100, "o", ms=13, mec=INK, mfc="none", mew=2)
    fig.text(.05, .215, "逐行计算", color=GREEN, weight="bold")
    fig.text(.16, .215, "     ".join(f"2 × {b} − {l} − {r} = {v}" for (l,b,r),v in zip(patch, rows)))
    fig.text(.05, .141, "输出数值", color=GREEN, weight="bold")
    fig.text(.16, .141, f"{rows[0]} + {rows[1]} + {rows[2]} = {rows.sum()}。右图红色为正，蓝色为负。圆心处中间一列比两侧亮。")
    fig.text(.05, .05, "教师提供的猫照    /    像素中心 (x, y) = (952, 838)，左上角为 (0, 0)    /    显示范围 −150 至 150", size=10, color="#52687a")
    fig.savefig(OUT / "02-convolution.png")
    plt.close(fig)


def preview():
    """由仓库中的同一份正文生成本地带图讲义，避免把样本传到 GitHub。"""
    source = (DATA.parent / "README.md").read_text(encoding="utf-8")
    lesson = source[source.index("### 第 1 讲"):source.index("### 第 2 至")]
    lesson = lesson.replace("### 第 1 讲", "# 第 1 讲").replace("#### 1.", "## 1.")
    lesson = lesson.replace("(ch01/illustrations.py)", "(../../ch01/illustrations.py)")
    for where, name, caption in [
        ("测试集里索引为 2", "01-position", "图 1　固定观察位置与手写数字平移"),
        ("合起来是 118。", "02-convolution", "图 2　窗边猫照的局部卷积响应"),
    ]:
        assert where in lesson
        lesson = lesson.replace(where, f"![{caption}]({name}.png)\n\n{where}", 1)
    (OUT / "lesson-01.md").write_text(lesson.strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    digit()
    photograph()
    preview()
