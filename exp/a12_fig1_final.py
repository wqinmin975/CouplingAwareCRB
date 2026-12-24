"""
a12_fig1_final.py — Fig.1 的统一几何重算（回应第 4 轮 1.5 / 2.3）

统一几何：M = N = 8（与 A7 的 CRB 蒙特卡洛同一 DD 孔径），Nt = Nr = 8，
G = 8（Δu_grid = 2/Nr = 0.25），功率差 20 dB。

三条参数集（同一物理场景，不同"要估哪些参数"）：
  six_p   : (τ, ν, u_r, u_t) + 复增益        —— 双基地/多基地上可分辨
  five_mono: (τ, ν, u) + 复增益，约束 u_t = u_r —— 单站（monostatic）
  five_est : (τ, ν, u_r) + 复增益，Nt = 1     —— 估计器实际估的参数集

输出：
  out/data/a12_fig1.csv        —— (a) 面板：Δu 扫描 × 5 个 Δτ（six_p）
                                  (b) 面板：Δτ=0.25 下三种参数集
  out/data/a12_band.csv        —— 36 个载波相位的 κ 包络（Δτ=0, 0.25）
"""
import json
import os
import sys

import numpy as np

import _bootstrap as B
from core.fim import (coupling_factor, coupling_factor_keys, two_path_config)

M, N = 8, 8
NT, NR = 8, 8
DU = 2.0 / NR
KEYS = ("tau", "nu", "phi")


def kmax_six(dphi, dtau):
    paths = two_path_config(dphi=dphi, dtau=dtau, dG_dB=20.0)
    k, _ = coupling_factor(paths, NR, NT, M, N)
    return max(k.values()), k


def kmax_five(dphi, dtau, mono):
    paths = two_path_config(dphi=dphi, dtau=dtau, dG_dB=20.0)
    nt = NT if mono else 1
    k, d = coupling_factor_keys(paths, NR, nt, M, N, keys=KEYS)
    return max(k.values()), k


def main():
    dphis = np.linspace(0.0, 2.0, 33)
    dtaus = [0.0, 0.25, 0.5, 1.0, 2.0]

    rows_a = []
    for dt in dtaus:
        for d in dphis:
            k, _ = kmax_six(d * DU, dt)
            rows_a.append([float(d), dt, float(k)])
    B.dump_csv("a12_fig1_a", ["dphi_in_grid", "dtau_in_grid", "kmax_six"], rows_a)

    rows_b = []
    for d in dphis:
        ks, _ = kmax_six(d * DU, 0.25)
        kfm, kfmd = kmax_five(d * DU, 0.25, mono=True)
        kfe, _ = kmax_five(d * DU, 0.25, mono=False)
        rows_b.append([float(d), float(ks), float(kfm), float(kfe),
                       kfmd.get("schur_min_over_F22_max")])
    B.dump_csv("a12_fig1_b",
               ["dphi_in_grid", "kmax_six", "kmax_five_mono", "kmax_five_est",
                "schur_ratio_five_mono"], rows_b)

    # 36 相位包络（Δτ = 0, 0.25），six_p 与 five_est 都给
    psis = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    rows_p = []
    for dt in (0.0, 0.25):
        for d in dphis[1:]:
            v6, v5 = [], []
            for psi in psis:
                paths = two_path_config(dphi=d * DU, dtau=dt, dG_dB=20.0)
                paths[1]["g"] = np.exp(1j * psi)
                k6, _ = coupling_factor(paths, NR, NT, M, N)
                k5, _ = coupling_factor_keys(paths, NR, 1, M, N, keys=KEYS)
                m6 = max(k6.values())
                m5 = max(k5.values())
                if np.isfinite(m6) and np.isfinite(m5):
                    v6.append(m6); v5.append(m5)
            if not v6:
                continue
            rows_p.append([float(d), dt, min(v6), max(v6), min(v5), max(v5)])
    B.dump_csv("a12_band", ["dphi_in_grid", "dtau_in_grid", "kmax_six_min",
                            "kmax_six_max", "kmax_five_min", "kmax_five_max"],
               rows_p)

    summary = dict(M=M, N=N, Nt=NT, Nr=NR, du_grid=DU,
                   kmax_six_vs_dtau_at_zero_angle=[
                       [r[1], r[2]] for r in rows_a if r[0] == 0.0],
                   param_sets_at_du0=dict(
                       six=[r[1] for r in rows_b if r[0] == 0.0][0],
                       five_mono=[r[2] for r in rows_b if r[0] == 0.0][0],
                       five_est=[r[3] for r in rows_b if r[0] == 0.0][0]))
    B.dump_json("a12_fig1_summary", summary)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
