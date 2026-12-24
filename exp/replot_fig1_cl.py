"""replot_fig1_cl.py — CL 版 Fig. 1 矢量重绘（只用 out/data 存档数据）。

与 a2_kappa_scan.plot_all 的区别：
  * 去掉图内标题（信息移入 caption），统一横轴为 Δu/Δu_grid，纵轴注明方差比；
  * 用 matplotlib PGF 后端 + pdflatex 生成 PDF，字体为 Type 1 Computer Modern，
    满足 IEEE 对矢量图内嵌字体的要求（本机 matplotlib 的 TrueType 导出会被
    CJK 字体回退补丁替换成 CID 字体，故不走 pdf 后端）。
"""
import csv
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

DATA = os.path.join(ROOT, "out", "data")
FIG = os.path.join(ROOT, "out", "fig")


def main():
    import matplotlib
    matplotlib.use("pgf")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": ":",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.1,
        "lines.markersize": 3,
        "pgf.rcfonts": True,
    })
    rows = list(csv.DictReader(open(os.path.join(DATA, "a2_kappa_vs_angle.csv"))))
    band = list(csv.DictReader(open(os.path.join(DATA, "a5_phase_band.csv"))))
    dphis = sorted({float(r["dphi_in_grid"]) for r in rows})
    dtaus = sorted({float(r["dtau_in_grid"]) for r in rows})
    by = {(float(r["dphi_in_grid"]), float(r["dtau_in_grid"])): r for r in rows}

    import numpy as np
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for dt in dtaus:
        y5 = np.array([float(by[(d, dt)]["kappa_max_five"]) for d in dphis])
        y6 = np.array([float(by[(d, dt)]["kappa_max_six"]) for d in dphis])
        ax.semilogy(dphis, y5, "-", marker=".", label=f"$\\Delta\\tau$={dt:g} cell")
        ax.semilogy(dphis, y6, "--", lw=0.8, color=ax.lines[-1].get_color())
    for dt in (0.0, 0.25):
        b = [r for r in band if abs(float(r["dtau_in_grid"]) - dt) < 1e-9]
        if not b:
            continue
        col = ax.lines[dtaus.index(dt) * 2].get_color()
        x = [float(r["dphi_in_grid"]) for r in b]
        lo = [min(float(r["kmax_five_min"]), 3e4) for r in b]
        hi = [min(float(r["kmax_five_max"]), 3e4) for r in b]
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axhline(1.1, color="0.4", ls=":", lw=0.8)
    ax.set_xlabel(r"angular separation $\Delta u/\Delta u_{\mathrm{grid}}$")
    ax.set_ylabel(r"$\kappa_{\max}$ (variance ratio)")
    ax.set_xlim(0, 2)
    ax.set_ylim(1, 3e4)
    ax.legend(loc="upper right")
    fig.tight_layout()

    os.makedirs(FIG, exist_ok=True)
    pgf = os.path.join(FIG, "a2_kappa_vs_angle.pgf")
    fig.savefig(pgf)
    plt.close(fig)

    with tempfile.TemporaryDirectory() as td:
        tex = os.path.join(td, "fig.tex")
        with open(tex, "w") as f:
            f.write("\\documentclass[border=1pt]{standalone}\n"
                    "\\usepackage{pgf}\n\\begin{document}\n"
                    f"\\input{{{pgf}}}\n\\end{{document}}\n")
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig.tex"],
                           cwd=td, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out = os.path.join(FIG, "a2_kappa_vs_angle.pdf")
        subprocess.run(["cp", os.path.join(td, "fig.pdf"), out], check=True)
    print("[replot] Fig.1 ->", os.path.join(FIG, "a2_kappa_vs_angle.pdf"))


if __name__ == "__main__":
    main()