"""plotstyle.py — 统一绘图风格（IEEE 单双栏近似，可被 PGFPlots 数据源复用）"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def apply():
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": ":",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def savefig(fig, path):
    """保存图。设 OJVT_VECTOR=1 时除原 PNG 外再落一份同目录矢量 PDF（IEEE 终稿用）。"""
    import os
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(path)
    if os.environ.get("OJVT_VECTOR") == "1" and str(path).lower().endswith(".png"):
        fig.savefig(str(path)[:-4] + ".pdf")
    plt.close(fig)
