"""
A1 — 解析 FIM 自检（方案 §一 A1）

目的：确认 atoms/fim 的解析导数与全数值差分一致；给出 FIM 条件数，
      并对"完全重合 -> F 秩亏 -> kappa 发散"这一物理事实做显式标注。
输出：out/data/a1_fim_selfcheck.json、out/fig/a1_fim_selfcheck.png
"""

import time

import numpy as np

import _bootstrap as B
from core.fim import (build_jacobian, fim_from_jacobian, fim_numeric,
                      two_path_config)

M, N, nt, nr = 32, 8, 8, 8
CASES = {
    # 名称: (dphi, dtau, dnu, 说明)
    "on_grid_separate": (0.4, 0.5, 0.4, "两路径均落在网格点，角度已分开"),
    "off_grid_separate": (0.35, 0.42, 0.31, "离网、小间隔泄漏"),
    "partial_overlap": (0.05, 0.5, 0.4, "角度近重合，FIM 高度病态"),
}


def main():
    t0 = time.time()
    results = {}
    for name, (dphi, dtau, dnu, desc) in CASES.items():
        paths = two_path_config(dphi=dphi, dtau=dtau, dnu=dnu, dG_dB=20.0)
        F_num, _ = fim_numeric(paths, nr, nt, M, N, h=1e-5)
        J = build_jacobian(paths, nr, nt, M, N)
        F_ana = fim_from_jacobian(J)
        rel = float(np.linalg.norm(F_ana - F_num) / np.linalg.norm(F_num))
        sym = float(np.max(np.abs(F_ana - F_ana.T)))
        eig = np.linalg.eigvalsh(F_ana)
        cond = float(eig[-1] / max(abs(eig[0]), 1e-30))
        results[name] = dict(desc=desc, rel_err=rel, sym_err=sym,
                             cond=cond, eig_min=float(eig[0]),
                             eig_max=float(eig[-1]),
                             rank_deficient=bool(abs(eig[0]) < 1e-8 * abs(eig[-1])))
        flag = "OK" if rel < 1e-5 else "CHECK"
        print(f"[A1] {name:20s} rel={rel:.2e} sym={sym:.1e} "
              f"cond={cond:.2e} -> {flag}")

    # A1 通过判据：离网/分开场景必须 < 1e-5；重合场景允许病态但必须自洽
    ok = all(results[k]["rel_err"] < 1e-5 for k in results)
    print(f"[A1] analytic vs numeric FIM: {'PASS' if ok else 'FAIL'}")
    print(f"[A1] 用时 {time.time() - t0:.1f}s")

    B.dump_json("a1_fim_selfcheck", results)

    try:
        from utils.plotstyle import apply, savefig
        import matplotlib.pyplot as plt
        apply()
        names = list(results)
        rels = [results[n]["rel_err"] for n in names]
        conds = [results[n]["cond"] for n in names]
        fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
        ax[0].bar(range(len(names)), rels, color="#4C72B0")
        ax[0].set_yscale("log"); ax[0].set_xticks(range(len(names)))
        ax[0].set_xticklabels(names, rotation=20, ha="right")
        ax[0].axhline(1e-5, color="r", ls="--", lw=0.8)
        ax[0].set_ylabel("relative FIM error")
        ax[0].set_title("(a) analytic vs numeric")
        ax[1].bar(range(len(names)), conds, color="#C44E52")
        ax[1].set_yscale("log"); ax[1].set_xticks(range(len(names)))
        ax[1].set_xticklabels(names, rotation=20, ha="right")
        ax[1].set_ylabel("cond(F)")
        ax[1].set_title("(b) conditioning")
        savefig(fig, B.FIG + "/a1_fim_selfcheck.png")
    except Exception as e:      # 绘图失败不影响数据产出
        print(f"[A1] 绘图跳过：{e}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
