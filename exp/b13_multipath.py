"""
b13_multipath.py — 成对叠加假设的检验（P = 2..5）

论文对 P>2 的处理是把每个弱路径与强散射体"成对"分析：用两路径模型的耦合因子
κ_i 乘上单路径解耦 CRB，作为该弱路径联合 CRB 的预测。这一节检验该假设。

做法（全部在界一级，避免与估计器误差混淆）：
  1. 精确：构造 P 路径的联合 FIM（N_t=1，每路径 5 参数：tau,nu,phi,Re g,Im g），
     直接求逆，取每个弱路径 tau 的联合 CRB。
  2. 预测：对每个弱路径 i，只用 (强, i) 两路径模型求 κ_{tau,i}，乘以其单路径
     解耦 CRB_{tau,i}。
  3. 报告 exact/predicted 的比值：=1 表示成对叠加精确成立。

另跑一组"弱-弱相撞"的算例（两条弱路径彼此靠得很近），用来定位该假设失效的边界。
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.fim import (build_jacobian_keys, coupling_factor_keys,  # noqa: E402
                     fim_from_jacobian, real_jacobian)

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")

NR, NT, M, N = 8, 1, 32, 8
KEYS = ("tau", "nu", "phi")
NPAR = len(KEYS) + 2          # 每路径：3 几何 + 2 增益实部/虚部
DU = 2.0 / NR                 # 角向格步


def crb_tau(paths, i, sigma2=1.0):
    """P 路径联合 FIM 中第 i 个路径 tau 的边际 CRB（i 从 1 开始，0 是强路径）。"""
    J = build_jacobian_keys(paths, NR, NT, M, N, KEYS)
    F = fim_from_jacobian(J, sigma2)
    C = np.linalg.inv(F)
    return C[i * NPAR + 0, i * NPAR + 0]


def dec_crb_tau(path, sigma2=1.0):
    """单路径（增益被 profile 掉）的 tau CRB。"""
    return crb_tau([path], 0, sigma2)


def pair_kappa(strong, weak, sigma2=1.0):
    """只用 (强, 弱) 两路径模型求弱路径 tau 的耦合因子。"""
    k, det = coupling_factor_keys([strong, weak], NR, NT, M, N, keys=KEYS,
                                  sigma2=sigma2, weak_index=1)
    return float(k["tau"]), det


def build_case(P, dphi, dtau, dg_db=-20.0, weak_spread=1.0):
    """1 条强路径 + (P-1) 条弱路径，弱路径沿 (dphi, dtau) 方向等间隔排开。"""
    paths = [dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=1.0)]
    gw = 10 ** (dg_db / 20.0)
    for i in range(1, P):
        paths.append(dict(tau=dtau * weak_spread * i, nu=0.0,
                          phi=dphi * weak_spread * i, theta=0.0, g=gw))
    return paths


def main():
    rows, detail = [], []

    # ---- (a) 弱路径与强路径成对分离：检验叠加是否成立 ---------------------
    for dphi_g, dtau_g in ((0.5, 0.25), (1.0, 0.5), (2.0, 1.0)):
        for P in (2, 3, 4, 5):
            paths = build_case(P, dphi_g * DU, dtau_g)
            for i in range(1, P):
                ex = crb_tau(paths, i)
                pr = pair_kappa(paths[0], paths[i])[0] * dec_crb_tau(paths[i])
                rows.append(dict(case="pairwise", P=P, dphi=dphi_g, dtau=dtau_g,
                                 index=i, exact=ex, predicted=pr, ratio=ex / pr))

    # ---- (b) 两条弱路径彼此靠得很近：成对假设应当失效 ---------------------
    for sep in (0.5, 1.0, 2.0):
        paths = [
            dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=1.0),
            dict(tau=0.25, nu=0.0, phi=0.6 * DU, theta=0.0, g=0.1),
            dict(tau=0.25 + sep * 0.2, nu=0.0, phi=0.6 * DU + sep * DU,
                 theta=0.0, g=0.1),
        ]
        for i in (1, 2):
            ex = crb_tau(paths, i)
            pr = pair_kappa(paths[0], paths[i])[0] * dec_crb_tau(paths[i])
            rows.append(dict(case="weak-weak", P=3, dphi=sep, dtau=0.2 * sep,
                             index=i, exact=ex, predicted=pr, ratio=ex / pr))

    # ---- 汇总 ----
    summary = []
    for case in ("pairwise", "weak-weak"):
        sub = [r for r in rows if r["case"] == case]
        for P in sorted({r["P"] for r in sub}):
            ss = [r for r in sub if r["P"] == P]
            rr = np.array([r["ratio"] for r in ss])
            summary.append(dict(case=case, P=P, n=len(rr),
                                ratio_mean=float(np.mean(rr)),
                                ratio_min=float(np.min(rr)),
                                ratio_max=float(np.max(rr)),
                                err_max=float(np.max(np.abs(rr - 1.0)))))
            print(f"[B13] {case:9s} P={P}: ratio mean {np.mean(rr):.3f} "
                  f"range [{np.min(rr):.3f},{np.max(rr):.3f}] "
                  f"max|err| {np.max(np.abs(rr - 1.0)):.3f}")

    os.makedirs(OUT_DATA, exist_ok=True)
    with open(os.path.join(OUT_DATA, "b13_multipath.json"), "w") as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=1)
    with open(os.path.join(OUT_DATA, "b13_multipath.csv"), "w") as f:
        f.write("case,P,dphi_in_grid,dtau_in_grid,index,exact,predicted,ratio\n")
        for r in rows:
            f.write(f"{r['case']},{r['P']},{r['dphi']:g},{r['dtau']:g},{r['index']},"
                    f"{r['exact']:.6e},{r['predicted']:.6e},{r['ratio']:.4f}\n")
    print("[B13] done ->", os.path.join(OUT_DATA, "b13_multipath.json"))


if __name__ == "__main__":
    main()
