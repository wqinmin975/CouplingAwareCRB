"""
b13b_pairwise_diag.py — 成对叠加 baseline 的诊断量（回应第 4 轮 2.7）

对 b13 的三档几何 (Δu, Δτ) 与 P=3,4,5：
  * 成对 baseline 的定义：predicted_i = κ_{pair(strong, weak_i)} × CRB_dec(weak_i)，
    即"把每条弱路径单独与强路径成对处理、其余弱路径忽略"。
  * 精确值：P 路径联合 FIM 里第 i 条弱路径 τ 的边际 CRB。
  * ratio = exact / predicted（>1 表示成对 baseline 乐观）。
另报：κ 在 (τ, ν, u) 三个参数上的取值、κ 最大者；
     强路径实雅可比的条件数 cond(J_R,1)；
     耦合 Schur 补的 λmin(S_W)/λmax(F22)（与 1e-9 数值秩阈值对照）。

输出: out/data/b13b_pairwise_diag.json
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap as B  # noqa: E402
from core.fim import (build_jacobian_keys, coupling_factor_keys,  # noqa: E402
                      fim_from_jacobian, real_jacobian, schur_real)

NR, NT, M, N = 8, 1, 32, 8
KEYS = ("tau", "nu", "phi")
NPAR = len(KEYS) + 2
DU = 2.0 / NR


def crb_tau(paths, i):
    J = build_jacobian_keys(paths, NR, NT, M, N, KEYS)
    C = np.linalg.inv(fim_from_jacobian(J, 1.0))
    return float(C[i * NPAR, i * NPAR])


def build_case(P, dphi, dtau, dg_db=-20.0):
    paths = [dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=1.0)]
    gw = 10 ** (dg_db / 20.0)
    for i in range(1, P):
        paths.append(dict(tau=dtau * i, nu=0.0, phi=dphi * i, theta=0.0, g=gw))
    return paths


def pair_kappa(strong, weak):
    k, det = coupling_factor_keys([strong, weak], NR, NT, M, N, keys=KEYS,
                                  sigma2=1.0, weak_index=1)
    return k, det


def main():
    rows = []
    for dphi_g, dtau_g in ((0.5, 0.25), (1.0, 0.5), (2.0, 1.0)):
        for P in (2, 3, 4, 5):
            paths = build_case(P, dphi_g * DU, dtau_g)
            # 强路径实雅可比的条件数（投影算子的数值健康度）
            JR1 = real_jacobian(build_jacobian_keys(paths[:1], NR, NT, M, N, KEYS))
            cond1 = float(np.linalg.cond(JR1))
            for i in range(1, P):
                ex = crb_tau(paths, i)
                kap, det = pair_kappa(paths[0], paths[i])
                pr = kap["tau"] * crb_tau([paths[i]], 0)
                rows.append(dict(dphi=dphi_g, dtau=dtau_g, P=P, index=i,
                                 exact=ex, predicted=pr, ratio=ex / pr,
                                 kappa=kap, kappa_argmax=max(kap, key=lambda k: kap[k]),
                                 kappa_max=float(max(kap.values())),
                                 schur_min_over_F22_max=det.get("schur_min_over_F22_max"),
                                 cond_strong_real_jac=cond1))

    agg = {}
    for (dphi, dtau) in ((0.5, 0.25), (1.0, 0.5), (2.0, 1.0)):
        for P in (2, 3, 4, 5):
            sel = [r for r in rows if r["dphi"] == dphi and r["dtau"] == dtau
                   and r["P"] == P]
            rs = np.array([r["ratio"] for r in sel])
            agg[f"{dphi}|{dtau}|P{P}"] = dict(
                ratio_min=float(rs.min()), ratio_max=float(rs.max()),
                ratio_median=float(np.median(rs)),
                kappa_max=float(max(r["kappa_max"] for r in sel)),
                kappa_argmax=sel[0]["kappa_argmax"],
                schur_ratio_min=float(min(r["schur_min_over_F22_max"] for r in sel)),
                cond_strong_real_jac=float(sel[0]["cond_strong_real_jac"]),
                n=int(len(sel)))

    for k, v in agg.items():
        print(f"{k}: ratio max={v['ratio_max']:.3g} min={v['ratio_min']:.3g} "
              f"kappa_max={v['kappa_max']:.1f} ({v['kappa_argmax']}) "
              f"schur_ratio={v['schur_ratio_min']:.3g} cond1={v['cond_strong_real_jac']:.1f}")

    B.dump_json("b13b_pairwise_diag", dict(rows=rows, agg=agg,
                                           config=dict(NR=NR, NT=NT, M=M, N=N,
                                                       keys=list(KEYS), DU=DU)))


if __name__ == "__main__":
    main()
