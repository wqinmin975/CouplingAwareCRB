"""
A11 — 数值秩阈值 1e-9 的敏感性（第二轮审稿意见 5）

量：rho = lambda_min(S_W) / lambda_max(F_22)，正是论文判据使用的相对量。
对 A2 配置（M=32, N=8, Nt=Nr=8, dtau=0, 20 dB 功率差）沿角间隔扫描，
给出 (1) 已报告有限 kappa 中 rho 的最小值；(2) rho 降到 1e-6/1e-9/1e-12
所对应的角间隔，用于说明阈值取 1e-9 不改变任何已报告的有限 kappa。
输出：out/data/a11_rank_threshold.json
"""
import json
import numpy as np

import _bootstrap as B
from core.fim import (build_jacobian, fim_from_jacobian, real_jacobian,
                      schur_real, cramer_rao, two_path_config, PARAM_NAMES)

M, N, nt, nr = 32, 8, 8, 8
G_STEP = 2.0 / nr


def rho_and_kappa(dphi_grid, dtau=0.0, dnu=0.0, dG_dB=20.0):
    paths = two_path_config(dphi=dphi_grid * G_STEP, dtau=dtau, dnu=dnu,
                            dG_dB=dG_dB)
    J = build_jacobian(paths, nr, nt, M, N)
    F = fim_from_jacobian(J)
    base = 6
    F22 = F[base:base + 6, base:base + 6]
    JR = real_jacobian(J)
    S = schur_real(JR[:, :base], JR[:, base:base + 6])
    eigS = np.linalg.eigvalsh(S)
    scale = float(abs(np.linalg.eigvalsh(F22)[-1]))
    rho = float(eigS[0] / scale)
    if rho < 1e-9:
        return rho, float("inf")
    cj, _ = cramer_rao(S)
    cd, _ = cramer_rao(F22)
    kmax = max(float(cj[j, j] / cd[j, j]) for j in range(4))
    return rho, kmax


def main():
    scan = [[float(d), *map(float, rho_and_kappa(d))]
            for d in np.linspace(0, 2, 33)]
    fine = [[float(d), *map(float, rho_and_kappa(d))]
            for d in np.concatenate([[0.0], np.logspace(-4, -0.2, 25)])]
    finite = [r for r in scan if np.isfinite(r[2])]
    res = {
        "config": {"M": M, "N": N, "Nt": nt, "Nr": nr, "dtau": 0.0,
                   "dG_dB": 20.0, "quantity": "lambda_min(S_W)/lambda_max(F22)"},
        "scan_0_to_2_grid": scan,
        "fine_near_coincidence": fine,
        "min_rho_among_finite": {
            "rho": float(min(r[1] for r in finite)),
            "at_dphi_grid": float(min(finite, key=lambda r: r[1])[0]),
        },
        "crossing_dphi_grid": {
            str(t): next((float(r[0]) for r in fine if r[1] < t), 0.0)
            for t in (1e-6, 1e-9, 1e-12)
        },
        "kappa_at_one_percent_grid": None,
    }
    # 1e-2 格处 kappa，说明边界移动对报告值的实际影响
    rho, kmax = rho_and_kappa(0.01)
    res["kappa_at_one_percent_grid"] = [rho, kmax]
    B.dump_json("a11_rank_threshold", res)
    print(json.dumps({k: res[k] for k in ("min_rho_among_finite",
                                         "crossing_dphi_grid",
                                         "kappa_at_one_percent_grid")}, indent=1))
    for r in fine:
        print("dphi=%.6f rho=%.4e kmax=%.4f" % tuple(r))


if __name__ == "__main__":
    main()
