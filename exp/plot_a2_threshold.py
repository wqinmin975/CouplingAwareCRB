"""重绘 Fig.1：加 κ_max=1.1 阈值线与 >10 的禁用法区域（数据来自 a2_kappa_vs_angle.csv）。"""
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import _bootstrap as B
from utils import plotstyle

def main():
    plotstyle.apply()
    rows = list(csv.DictReader(
        open(os.path.join(B.DATA, "a2_kappa_vs_angle.csv"))))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    groups = {}
    for r in rows:
        d = float(r["dtau_in_grid"])
        groups.setdefault(d, []).append((float(r["dphi_in_grid"]),
                                         float(r["kappa_max"])))
    ax.axhspan(10, 1e4, color="0.9", zorder=0)
    ax.text(0.02, 300, r"$\kappa_{\max}>10$: decoupled CRB must not be used",
            fontsize=7, color="0.35")
    for d in sorted(groups):
        arr = np.array(sorted(groups[d]))
        k = np.clip(arr[:, 1], 1.0, 1e4)
        ax.semilogy(arr[:, 0], k, "o-", ms=3,
                    label=rf"$\Delta\tau={d:g}$ cell")
    ax.axhline(1.1, color="k", ls="--", lw=1.0)
    ax.text(1.55, 1.18, r"$\kappa_{\max}=1.1$", fontsize=7)
    ax.set_xlabel(r"angular sep. $\Delta u/\Delta u_{\rm grid}$ ($u=\sin\theta$)")
    ax.set_ylabel(r"coupling factor $\kappa_{\max}$")
    ax.set_ylim(0.9, 1e3); ax.set_xlim(0, 2.0)
    ax.legend(fontsize=7, loc="upper right")
    p = os.path.join(B.FIG, "a2_kappa_vs_angle.png")
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    print("fig:", p)

if __name__ == "__main__":
    main()
