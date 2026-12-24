"""replot_fig1_v4.py — 第 4 轮 Fig.1（两面板，统一几何 M=N=8, Nt=Nr=8, G=8, 20 dB）

(a) κmax vs Δu/Δu_grid，Δτ = 0 / 0.25 / 0.5 / 1 / 2 cell，六参数集（含 u_t）；
    曲线为 36 个载波相位的包络（Δτ = 0.25 与 0）；
(b) Δτ = 0.25 固定，三种参数集在同一孔径下的比较：
    六参数（u_r 与 u_t 各自估）、五参数单站（约束 u_t = u_r）、
    五参数估计器侧（Nt = 1，只估 u_r）。
"""
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "out", "data")
FIG = os.path.join(ROOT, "out", "fig")

STYLE = {0.0: ("-", "C0"), 0.25: ("-", "C3"), 0.5: ("-", "C1"),
         1.0: ("-", "C2"), 2.0: ("-", "C4")}


def crossings(x, y, thr=1.1):
    """κ 首次降到 thr 的 Δu（线性内插），找不到返回 None。"""
    for i in range(1, len(y)):
        if y[i] <= thr <= y[i - 1]:
            t = (y[i - 1] - thr) / (y[i - 1] - y[i])
            return x[i - 1] + t * (x[i] - x[i - 1])
    return None


def main():
    import matplotlib
    matplotlib.use("pgf")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "pgf.texsystem": "pdflatex", "font.family": "serif", "font.size": 8,
        "axes.labelsize": 8, "legend.fontsize": 5.6, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.3,
        "grid.linestyle": ":", "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.0,
        "lines.markersize": 2.2, "pgf.rcfonts": True,
    })
    a = list(csv.DictReader(open(os.path.join(DATA, "a12_fig1_a.csv"))))
    b = list(csv.DictReader(open(os.path.join(DATA, "a12_fig1_b.csv"))))
    band = list(csv.DictReader(open(os.path.join(DATA, "a12_band.csv"))))

    du = sorted({float(r["dphi_in_grid"]) for r in a})
    dtaus = sorted({float(r["dtau_in_grid"]) for r in a})
    A = {(float(r["dphi_in_grid"]), float(r["dtau_in_grid"])): float(r["kmax_six"])
         for r in a}

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
    ax = axes[0]
    for dt in dtaus:
        y = np.array([min(A[(d, dt)], 3e4) for d in du])
        ls, c = STYLE[dt]
        ax.semilogy(du, y, ls, color=c, marker=".",
                    label=rf"$\Delta\tau={dt:g}$ cell")
    for dt, col in ((0.0, "C0"), (0.25, "C3")):
        rows = [r for r in band if abs(float(r["dtau_in_grid"]) - dt) < 1e-9]
        if rows:
            x = [float(r["dphi_in_grid"]) for r in rows]
            lo = [min(float(r["kmax_six_min"]), 3e4) for r in rows]
            hi = [min(float(r["kmax_six_max"]), 3e4) for r in rows]
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
    ax.axhline(1.1, color="0.25", ls=":", lw=1.1)
    ax.text(1.62, 1.25, r"$\kappa_{\max}=1.1$", fontsize=5.6, color="0.25")
    ax.set_xlabel(r"$\Delta u/\Delta u_{\mathrm{grid}}$")
    ax.set_ylabel(r"$\kappa_{\max}$ (variance ratio)")
    ax.set_xlim(0, 2)
    ax.set_ylim(1, 1e4)
    ax.legend(loc="upper right", handlelength=1.4, borderpad=0.3,
              labelspacing=0.25)
    ax.set_title("(a) $\\Delta\\tau$ sweep (six param.)", fontsize=6.5)

    ax = axes[1]
    x = [float(r["dphi_in_grid"]) for r in b]
    for key, lab, c, ls in (("kmax_six", "six param. ($u_r,u_t$)", "C3", "-"),
                            ("kmax_five_mono", "5p, $u_t=u_r$", "C0", "--"),
                            ("kmax_five_est", "5p, $N_t=1$", "C2", "-.")):
        y = np.array([min(float(r[key]), 3e4) for r in b])
        ax.semilogy(x, y, ls, color=c, label=lab, marker=".", ms=2.0)
    ax.axhline(1.1, color="0.25", ls=":", lw=1.1)
    ax.set_xlabel(r"$\Delta u/\Delta u_{\mathrm{grid}}$")
    ax.set_ylabel(r"$\kappa_{\max}$")
    ax.set_xlim(0, 2)
    ax.set_ylim(1, 1e4)
    ax.legend(loc="upper center", handlelength=1.6, borderpad=0.25,
              labelspacing=0.2, bbox_to_anchor=(0.62, 1.0), fontsize=5.2)
    ax.set_title(r"(b) parameter sets, $\Delta\tau$=0.25", fontsize=6.5)

    fig.tight_layout(pad=0.2, w_pad=0.6)
    os.makedirs(FIG, exist_ok=True)
    pgf = os.path.join(FIG, "a2_kappa_vs_angle.pgf")
    fig.savefig(pgf)
    plt.close(fig)

    with tempfile.TemporaryDirectory() as td:
        tex = os.path.join(td, "fig.tex")
        open(tex, "w").write("\\documentclass[border=1pt]{standalone}\n"
                             "\\usepackage{pgf}\n\\begin{document}\n"
                             f"\\input{{{pgf}}}\n\\end{{document}}\n")
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig.tex"],
                           cwd=td, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        subprocess.run(["cp", os.path.join(td, "fig.pdf"),
                        os.path.join(FIG, "a2_kappa_vs_angle.pdf")], check=True)
    print("[replot] ->", os.path.join(FIG, "a2_kappa_vs_angle.pdf"))

    for dt in dtaus:
        y = [A[(d, dt)] for d in du]
        print(f"  dt={dt}: kappa(du=0)={y[0]:.2f} crossing(1.1)={crossings(du, y)}")
    for key in ("kmax_six", "kmax_five_mono", "kmax_five_est"):
        y = [float(r[key]) for r in b]
        print(f"  b/{key}: kappa(0)={y[0]:.2f} crossing(1.1)={crossings(x, y)}")


if __name__ == "__main__":
    main()
