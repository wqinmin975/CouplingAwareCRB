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


def diag_probe(dphi_grid, dtau=0.0, dG_dB=20.0):
    """(i) 直接对 F 求逆 vs (ii) QR-Schur 的差异；(iii) 对角归一化后的判据。"""
    paths = two_path_config(dphi=dphi_grid * G_STEP, dtau=dtau, dG_dB=dG_dB)
    J = build_jacobian(paths, nr, nt, M, N)
    F = fim_from_jacobian(J)
    base = 6
    F22 = F[base:base + 6, base:base + 6]
    JR = real_jacobian(J)
    S = schur_real(JR[:, :base], JR[:, base:base + 6])
    scale = float(abs(np.linalg.eigvalsh(F22)[-1]))
    rho = float(np.linalg.eigvalsh(S)[0] / scale)

    # (iii) 对角归一化：kappa 与 1e-9 判据都不是尺度不变的
    d = np.sqrt(np.maximum(np.diag(F22), 1e-300))
    S_pre = S / d[:, None] / d[None, :]
    F22_pre = F22 / d[:, None] / d[None, :]
    rho_pre = float(np.linalg.eigvalsh(S_pre)[0]
                    / abs(np.linalg.eigvalsh(F22_pre)[-1]))

    # (i) 直接求逆整块 F 得到的"朴素"比率（未做 Schur 消去也可比）
    try:
        C = np.linalg.inv(F)
        cj_direct = np.array([C[base + j, base + j] for j in range(4)]).real
    except np.linalg.LinAlgError:
        cj_direct = np.full(4, np.inf)
    cd = np.diag(np.linalg.inv(F22)).real
    qr = np.array([(np.diag(cramer_rao(S)[0])[j].real) for j in range(4)])
    return dict(dphi_grid=float(dphi_grid), rho=rho, rho_pre=rho_pre,
                kappa_qr=[float(qr[j] / cd[j]) for j in range(4)],
                kappa_direct=[float(cj_direct[j] / cd[j]) for j in range(4)],
                max_rel_diff=float(np.max(np.abs(qr - cj_direct) / np.abs(qr))),
                cond_real_jac_strong=float(np.linalg.cond(JR[:, :base])),
                cond_F22=float(np.linalg.cond(F22)))


def main():
    scan = [[float(d), *map(float, rho_and_kappa(d))]
            for d in np.linspace(0, 2, 33)]
    fine = [[float(d), *map(float, rho_and_kappa(d))]
            for d in np.concatenate([[0.0], np.logspace(-4, -0.2, 25)])]
    finite = [r for r in scan if np.isfinite(r[2])]
    probes = [diag_probe(d) for d in (0.0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)]
    res = {
        "diag_probe": probes,
        "crossing_preconditioned": {
            str(t): min((p["dphi_grid"] for p in probes
                         if p["dphi_grid"] > 0 and p["rho_pre"] < t), default=None)
            for t in (1e-6, 1e-9, 1e-12)},
        "crossing_raw_probe": {
            str(t): min((p["dphi_grid"] for p in probes
                         if p["dphi_grid"] > 0 and p["rho"] < t), default=None)
            for t in (1e-6, 1e-9, 1e-12)},
        "config": {"M": M, "N": N, "Nt": nt, "Nr": nr, "dtau": 0.0,
                   "dG_dB": 20.0, "quantity": "lambda_min(S_W)/lambda_max(F22)"},
        "scan_0_to_2_grid": scan,
        "fine_near_coincidence": fine,
        "min_rho_among_finite": {
            "rho": float(min(r[1] for r in finite)),
            "at_dphi_grid": float(min(finite, key=lambda r: r[1])[0]),
        },
        "crossing_dphi_grid": {
            str(t): min((float(r[0]) for r in fine
                         if float(r[0]) > 0 and r[1] < t), default=None)
            for t in (1e-6, 1e-9, 1e-12)
        },
        "kappa_at_one_percent_grid": None,
    }
    # 1e-2 格处 kappa，说明边界移动对报告值的实际影响
    rho, kmax = rho_and_kappa(0.01)
    res["kappa_at_one_percent_grid"] = [rho, kmax]
    # 边界二分：rho 从"重合处 ~1e-35" 单调升到有限值，求 rho = 1e-9 的穿越点
    def boundary(key, thr=1e-9):
        lo, hi = 1e-4, 5.0
        if diag_probe(hi)[key] < thr:
            return None
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if diag_probe(mid)[key] < thr:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    res["boundary_at_1e9"] = {"raw": boundary("rho"),
                              "preconditioned": boundary("rho_pre")}
    B.dump_json("a11_rank_threshold", res)
    print(json.dumps({k: res[k] for k in ("min_rho_among_finite",
                                         "crossing_dphi_grid",
                                         "kappa_at_one_percent_grid")}, indent=1))
    for r in fine:
        print("dphi=%.6f rho=%.4e kmax=%.4f" % tuple(r))


if __name__ == "__main__":
    main()
