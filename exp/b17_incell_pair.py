"""
b17_incell_pair.py — 核心耦合场景（两条路径同粗 DD cell、同方位、Δτ=0.25 格）
是否落在估计器的模型类内？

场景（与 CRB 侧完全对齐）：Nt=1, Nr=8, M=N=16, G=8,
    strong (tau=0, nu=0, u=0, g=10)，weak (tau=0.25, nu=0, u=0, g=1)   -> 20 dB 功率差
两条路径的整数 DD 单元相同 (m,n)=(0,0)，方位相同 (Δu/Δugrid=0)。

三个估计器：
  (1) pipeline : ADMM -> fill-swap -> SCA 离网精修（论文声称的那条管线）。
      其模型类是"每个 (cell, 角度网格点) 一个原子 + 每块一个连续参数/增益"，
      即原子数 <= |S| * G，且同一 cell 内只有一个离网偏移，故同 cell 同角度的
      两条路径在结构上不可分 —— 这条实验把"不可分"作为结论报出来。
  (2) ml2      : oracle-init 的两路径局部 ML（10 参数）。能够表示该对，用来给出
      "若有先验把两条路径拆开，参数能估到什么程度"，与 sqrt(CRB_joint/dec) 对照。
  (3) ml1      : oracle-init 的单原子 ML（5 参数，tau 自由）。检查"用一个原子去拟合
      两条路径"的残差是否显著高于噪声底 —— 若显著高，则 pipeline 的合并解在观测域
      也是失配的（不仅是参数域错）。

输出: out/data/b17_incell.json
"""

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap as B  # noqa: E402
from algorithms.admm_implicit import (BlockSparseADMM,  # noqa: E402
                                      ImplicitDictOperator,
                                      make_leakage_kernel)
from algorithms.fill_swap import FillSwap  # noqa: E402
from algorithms.sca_refine import SCARefiner, rebuild  # noqa: E402
from core.atoms import path_atom  # noqa: E402
from core.fim import crb_abs_keys  # noqa: E402
from core.geometry import steering_u  # noqa: E402

M = N = 16
G, NR, NT = 8, 8, 1
DU = 2.0 / NR
D = NR * M * N
KEYS = ("tau", "nu", "phi")

STRONG = dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=10.0)
WEAK = dict(tau=0.25, nu=0.0, phi=0.0, theta=0.0, g=1.0)


def mu(paths):
    """Nt=1 观测均值，形状 (Nr,M,N)。"""
    y = np.zeros((NR, M, N), dtype=complex)
    for p in paths:
        y += p["g"] * path_atom(p["tau"], p["nu"], p["phi"], p["theta"],
                                NR, NT, M, N)[0]
    return y


def pack(paths):
    return np.array([[p["tau"], p["nu"], p["phi"], p["g"].real, p["g"].imag]
                     for p in paths]).ravel()


def resid(v, y, P, sigma2):
    paths = [dict(tau=v[5 * i], nu=v[5 * i + 1], phi=v[5 * i + 2], theta=0.0,
                  g=v[5 * i + 3] + 1j * v[5 * i + 4]) for i in range(P)]
    d = mu(paths) - y
    return np.concatenate([d.real.ravel(), d.imag.ravel()]) / np.sqrt(sigma2)


def local_ml(y, v0, P, sigma2, max_nfev=800):
    r = least_squares(resid, v0, args=(y, P, sigma2), method="lm",
                      x_scale="jac", max_nfev=max_nfev)
    return r.x, float(r.cost)


def sigma2_of(snr_db):
    y0 = mu([STRONG, WEAK])
    return float(np.sum(np.abs(y0) ** 2) / D / 10 ** (snr_db / 10))


def nmse(yh, y0):
    return float(np.sum(np.abs(yh - y0) ** 2) / np.sum(np.abs(y0) ** 2))


def pipeline(y):
    """ADMM -> fill-swap -> SCA；返回原子列表、支撑、耗时与 NMSE。"""
    ug = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    op = ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                              steering_u(ug, NR))
    t0 = time.perf_counter()
    adm = BlockSparseADMM(op, rho=1.0, lam_rel=0.01, max_iter=300, tol=1e-6)
    x, hist = adm.fit(y)
    bn = np.linalg.norm(x, axis=0)
    S0 = sorted({(int(m), int(n)) for m, n in np.argwhere(bn > 0.1 * bn.max())})
    fs = FillSwap(op, max_add=6, max_swap=6, verbose=False)
    x_fs, _hist_fs = fs.fit(y, S0)
    S_fs = fs.support
    ref = SCARefiner(op, ug, max_iter=12)
    out = ref.fit(y, x_fs, S_fs, nt=1)
    t = time.perf_counter() - t0
    return dict(atoms=out["params"], S_admm=[list(map(int, s)) for s in S0],
                S_fs=[list(map(int, s)) for s in S_fs],
                n_atoms=len(out["params"]), t=t,
                nmse=nmse(out["y_hat"], mu([STRONG, WEAK])),
                n_iter=len(hist["obj"]))


def main():
    snrs = [0, 10, 20]
    mc = 12
    rec = dict(config=dict(M=M, N=N, G=G, Nr=NR, Nt=NT, du=DU,
                           strong={k: float(np.real(v)) for k, v in STRONG.items()},
                           weak={k: float(np.real(v)) for k, v in WEAK.items()}),
               snr_db=[], pipe=[], ml2=[], ml1=[])

    for si, snr in enumerate(snrs):
        s2 = sigma2_of(snr)
        cj, cd, sing = crb_abs_keys([STRONG, WEAK], NR, NT, M, N, keys=KEYS,
                                    sigma2=s2, weak_index=1)
        sj, sd = np.sqrt(np.maximum(cj, 0)), np.sqrt(np.maximum(cd, 0))
        kappa = {k: float(cj[j] / cd[j]) for j, k in enumerate(KEYS)}
        y0 = mu([STRONG, WEAK])
        rng = np.random.default_rng(4100 + si)

        # ---- 干净观测的管线 -------------------------------------------------
        p0 = pipeline(y0)

        # ---- 蒙特卡洛 -------------------------------------------------------
        e2, e1, e_pipe, nfail = [], [], [], 0
        for _ in range(mc):
            y = y0 + np.sqrt(s2 / 2) * (rng.standard_normal(y0.shape)
                                        + 1j * rng.standard_normal(y0.shape))
            vt = pack([STRONG, WEAK])
            # (2) 两路径局部 ML：初值 = 真值 + 3 sigma（oracle 支撑/拆解）
            v0 = vt.copy()
            for j in range(3):
                v0[5 + j] += rng.normal(scale=max(3.0 * sj[j], 1e-4))
                v0[j] += rng.normal(scale=max(3.0 * sj[j], 1e-4))
            try:
                v2, c2 = local_ml(y, v0, 2, s2)
                e2.append(np.abs(v2[5:8] - vt[5:8]))
            except Exception:
                nfail += 1
            # (3) 单原子 ML：初值取"合并"解（tau≈0.12, |g|≈11），检查观测域失配
            try:
                v1, c1 = local_ml(y, np.array([0.12, 0.0, 0.0, 11.0, 0.0]), 1, s2)
                e1.append(dict(tau=float(v1[0]), u=float(v1[2]),
                               gain=float(np.hypot(v1[3], v1[4])),
                               resid_var=c1 / (2 * D)))
            except Exception:
                nfail += 1

        d2 = np.array(e2) if e2 else np.zeros((0, 3))
        rmse2 = np.sqrt(np.mean(d2 ** 2, axis=0)).tolist() if len(d2) else None
        rat_j = None
        rat_d = None
        if len(d2):
            ok = [j for j in range(3) if np.isfinite(sj[j]) and sj[j] > 0]
            rat_j = float(np.sqrt(np.mean([(rmse2[j] / sj[j]) ** 2 for j in ok])))
            rat_d = float(np.sqrt(np.mean([(rmse2[j] / sd[j]) ** 2 for j in ok])))
        rec["snr_db"].append(snr)
        big = [a for a in p0["atoms"]
               if abs(a["g"]) > 0.01 * max(abs(b["g"]) for b in p0["atoms"])]
        rec["pipe"].append(dict(snr=snr, n_atoms=p0["n_atoms"],
                                n_iter=p0["n_iter"], S_admm=p0["S_admm"],
                                nmse=p0["nmse"], t=p0["t"],
                                atoms_big=[dict(tau=float(a["tau"]),
                                                nu=float(a["nu"]),
                                                u=float(a["phi"]),
                                                gain=float(abs(a["g"])))
                                           for a in big]))
        rec["ml2"].append(dict(snr=snr, sigma2=s2, singular=bool(sing),
                               kappa=kappa,
                               std_joint=[float(x) for x in sj],
                               std_dec=[float(x) for x in sd],
                               rmse=rmse2, ratio_joint=rat_j, ratio_dec=rat_d,
                               n_ok=int(len(d2)), n_fail=int(nfail)))
        rec["ml1"].append(dict(snr=snr, tau=[r["tau"] for r in e1],
                               u=[r["u"] for r in e1],
                               gain=[r["gain"] for r in e1],
                               resid_var=[r["resid_var"] for r in e1],
                               sigma2=s2))
        print(f"\n== SNR={snr} dB (sigma2={s2:.3e}) ==")
        print(f"  CRB: sqrt(joint)={np.round(sj,5)} sqrt(dec)={np.round(sd,5)} "
              f"kappa={ {k: round(v,2) for k,v in kappa.items()} }")
        print(f"  pipeline(clean): atoms={p0['n_atoms']} S_admm={p0['S_admm']} "
              f"S_fs={p0['S_fs']} nmse={p0['nmse']:.3e} t={p0['t']:.2f}s")
        for a in big:
            print(f"    atom tau={a['tau']:.3f} nu={a['nu']:.3f} u={a['phi']:.3f} "
                  f"|g|={abs(a['g']):.3f}")
        print(f"  ML2: rmse={np.round(rmse2, 5) if rmse2 else None} "
              f"RMSE/sqrt(CRB_j)={rat_j} RMSE/sqrt(CRB_d)={rat_d} n_ok={len(d2)}")
        if e1:
            print(f"  ML1(merged init): tau="
                  f"{np.median([r['tau'] for r in e1]):.3f} "
                  f"u={np.median([r['u'] for r in e1]):.3f} "
                  f"|g|={np.median([r['gain'] for r in e1]):.2f} "
                  f"resid_var={np.median([r['resid_var'] for r in e1]):.2e} "
                  f"vs sigma2={s2:.2e}")

    B.dump_json("b17_incell", rec)


if __name__ == "__main__":
    main()
