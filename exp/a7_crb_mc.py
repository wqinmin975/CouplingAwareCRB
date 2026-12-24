"""
a7_crb_mc.py — CRB 紧致性蒙特卡洛台架（对应方案 A7）

目的：验证 CRB 不只是纸面下界，而是**可达**的；并验证两路径场景下实测误差贴的是
**联合 CRB** 而不是过乐观的**解耦 CRB**——这是论文 Figure 2（耦合使解耦 CRB 乐观
数十倍）的实验侧证据。

估计器：局部最小二乘精修，初值 = 真值 + 与 CRB 同量级的扰动，路径标签固定；
两路径试验中增益相位固定为实增益（与 CRB 求值点一致）。
因此结论适用范围需如实标注：它检验的是"给定正确初值后局部估计量的效率"，
而非全局盲估计的 MSE；两路径场景等价于 oracle-init，用于隔离"耦合信息损失"。

输出：out/data/a7_mc_crb.json
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.atoms import path_atom  # noqa: E402
from core.fim import build_jacobian, crb_abs, fim_from_jacobian, cramer_rao  # noqa: E402

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")
OUT_FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "fig")

NT, NR, NM, NN = 4, 4, 8, 8
D = NT * NR * NM * NN
GRID_U = 2.0 / NR          # 角度网格步长（u 空间）


def mu(v, P):
    z = np.zeros((NT, NR, NM, NN), dtype=complex)
    for i in range(P):
        b = 6 * i
        g = v[b + 4] + 1j * v[b + 5]
        z += g * path_atom(v[b], v[b + 1], v[b + 2], v[b + 3], NR, NT, NM, NN)
    return z


def pack(paths):
    return np.array([[p["tau"], p["nu"], p["phi"], p["theta"],
                      p["g"].real, p["g"].imag] for p in paths]).ravel()


def resid(v, y, P, sigma2):
    d = mu(v, P) - y
    return np.concatenate([d.real.ravel(), d.imag.ravel()]) / np.sqrt(sigma2)


def refine(y, v0, P, sigma2, rng, restarts=3):
    best = None
    for k in range(restarts):
        x0 = v0.copy() if k == 0 else v0 + rng.normal(scale=0.05, size=v0.size)
        try:
            r = least_squares(resid, x0, args=(y, P, sigma2), method="lm",
                              x_scale="jac", max_nfev=500)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return None if best is None else best.x


def sigma2_of(y0, snr_db):
    return float(np.sum(np.abs(y0) ** 2) / D / 10 ** (snr_db / 10))


def perturb(v_true, std_geom, rng, scale=3.0):
    """只在几何参数上加扰动（增益初值给真值，避免相位缠绕带来的伪失败）。"""
    v = v_true.copy()
    for i, s in enumerate(std_geom):
        v[i] += rng.normal(scale=max(scale * s, 1e-3))
    return v


def single_path_case(snr_db, mc, seed):
    true_path = dict(tau=0.37, nu=-0.22, phi=0.6, theta=-0.45, g=1.0)
    rng = np.random.default_rng(seed)
    y0 = mu(pack([true_path]), 1)
    s2 = sigma2_of(y0, snr_db)
    J = build_jacobian([true_path], NR, NT, NM, NN)
    crb = np.diag(cramer_rao(fim_from_jacobian(J, s2))[0]).real
    std = np.sqrt(np.maximum(crb, 0))

    errs = []
    for _ in range(mc):
        ph = rng.uniform(0, 2 * np.pi)
        vt = pack([true_path]).copy()
        vt[4], vt[5] = np.cos(ph), np.sin(ph)
        y = mu(vt, 1) + np.sqrt(s2 / 2) * (rng.standard_normal(y0.shape)
                                           + 1j * rng.standard_normal(y0.shape))
        v0 = perturb(vt, std[:4], rng)
        r = refine(y, v0, 1, s2, rng)
        if r is None or not np.all(np.isfinite(r)):
            continue
        errs.append(np.abs(r[:4] - vt[:4]))
    e = np.array(errs)
    rmse = np.sqrt(np.mean(e ** 2, axis=0))
    ratio = float(np.sqrt(np.mean((rmse / std[:4]) ** 2)))
    return dict(snr_db=snr_db, sigma2=s2, std=std.tolist(), rmse=rmse.tolist(),
                ratio=ratio, n_ok=int(e.shape[0]))


def two_path_case(snr_db, dphi, dtau, mc, seed):
    """强散射体（g=10，通信） + 弱目标（g=1，雷达）。"""
    paths = [dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=10.0),
             dict(tau=dtau, nu=0.0, phi=dphi, theta=dphi, g=1.0)]
    rng = np.random.default_rng(seed)
    y0 = mu(pack(paths), 2)
    s2 = sigma2_of(y0, snr_db)
    cj, cd, sing = crb_abs(paths, NR, NT, NM, NN, sigma2=s2, weak_index=1)
    sj, sd = np.sqrt(np.maximum(cj, 0)), np.sqrt(np.maximum(cd, 0))

    kappa_i = {}
    for j, nm in enumerate(("tau", "nu", "u_r", "u_t")):
        kappa_i[nm] = (float(cj[j] / cd[j]) if (np.isfinite(cj[j]) and cd[j] > 0)
                       else float("inf"))
    errs, n_fail = [], 0
    for _ in range(mc):
        # Gains held real: the FIM/CRB is evaluated at the same operating point
        # (zero relative phase) as the Monte-Carlo trials. Randomising the phases
        # while normalising by a fixed-phase CRB would mix phase mismatch into the
        # ratio and violate rho_D / rho_J <= sqrt(kappa_max).
        vt = pack(paths).copy()
        y = mu(vt, 2) + np.sqrt(s2 / 2) * (rng.standard_normal(y0.shape)
                                           + 1j * rng.standard_normal(y0.shape))
        std_w = [sj[j] if np.isfinite(sj[j]) else 0.0 for j in range(4)]
        v0 = vt.copy()
        for j in range(4):
            v0[6 + j] += rng.normal(scale=max(3.0 * std_w[j], 1e-4))
        r = refine(y, v0, 2, s2, rng)
        if r is None or not np.all(np.isfinite(r)):
            n_fail += 1
            continue
        errs.append(np.abs(r[6:10] - vt[6:10]))
    if not errs:
        return dict(snr_db=snr_db, dphi=dphi, dtau=dtau, singular=bool(sing),
                    n_ok=0, n_fail=n_fail, ratio_joint=None, ratio_dec=None)
    e = np.array(errs)
    rmse = np.sqrt(np.mean(e ** 2, axis=0))
    ok_j = [j for j in range(4) if np.isfinite(sj[j]) and sj[j] > 0]
    ok_d = [j for j in range(4) if np.isfinite(sd[j]) and sd[j] > 0]
    rj = float(np.sqrt(np.mean([(rmse[j] / sj[j]) ** 2 for j in ok_j]))) if ok_j else None
    rd = float(np.sqrt(np.mean([(rmse[j] / sd[j]) ** 2 for j in ok_d]))) if ok_d else None
    # 逐 trial 的归一化误差（用于给出离散度而不只是均值）
    per_trial_j = np.sqrt(np.mean((e[:, ok_j] / sj[ok_j]) ** 2, axis=1))
    per_trial_d = np.sqrt(np.mean((e[:, ok_d] / sd[ok_d]) ** 2, axis=1))
    q = lambda a, pr: float(np.quantile(a, pr))  # noqa: E731
    return dict(snr_db=snr_db, dphi=dphi, dtau=dtau, singular=bool(sing),
                rmse=rmse.tolist(), std_joint=sj.tolist(), std_dec=sd.tolist(),
                kappa_param=kappa_i,
                kappa_argmax=max(kappa_i, key=lambda k: kappa_i[k]),
                kappa_max=float(max(kappa_i.values())),
                ratio_joint=rj, ratio_dec=rd,
                ratio_joint_iqr=[q(per_trial_j, 0.25), q(per_trial_j, 0.75)],
                ratio_dec_iqr=[q(per_trial_d, 0.25), q(per_trial_d, 0.75)],
                n_ok=int(e.shape[0]), n_fail=n_fail)


def make_figure(single, strong, coupled, separated, snrs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotstyle import apply
    apply()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))

    ax[0].plot([r["snr_db"] for r in single], [r["ratio"] for r in single],
               "o-", lw=2, color="C0", label="single path (P=1)")
    ax[0].axhline(1.0, color="k", ls="--", lw=1.2, label="CRB reference (=1)")
    ax[0].set_xlabel("SNR (dB)")
    ax[0].set_ylabel("normalised RMSE  RMSE / sqrt(CRB)")
    ax[0].set_title("(a) CRB tightness, single path")
    ax[0].set_ylim(0.6, 1.4)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    for rows, tag, col, ls in ((strong, "dphi=0, dtau=0.25 cell (strong coupling)", "C3", "-"),
                               (coupled, "dphi=0, dtau=1 cell", "C1", "-."),
                               (separated, "dphi=1.6 cells, dtau=1 cell", "C2", ":")):
        s = [r["snr_db"] for r in rows if r.get("ratio_joint") is not None]
        rj = [r["ratio_joint"] for r in rows if r.get("ratio_joint") is not None]
        rd = [r["ratio_dec"] for r in rows if r.get("ratio_dec") is not None]
        ax[1].semilogy(s, rd, "s", ls=ls, mfc="none", color=col,
                       label=tag + ": vs decoupled CRB")
        ax[1].semilogy(s, rj, "o", ls=ls, color=col, label=tag + ": vs joint CRB")
    ax[1].axhline(1.0, color="k", ls="--", lw=1.2)
    ax[1].set_xlabel("SNR (dB)")
    ax[1].set_ylabel("normalised RMSE  (weak path)")
    ax[1].set_title("(b) Joint vs decoupled CRB, two paths")
    ax[1].legend(fontsize=7, ncol=1)
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    _p = os.path.join(OUT_FIG, "a7_crb_tightness.png")
    fig.savefig(_p, dpi=160)
    fig.savefig(_p[:-4] + ".pdf")
    plt.close(fig)


def main():
    os.makedirs(OUT_DATA, exist_ok=True)
    os.makedirs(OUT_FIG, exist_ok=True)
    snrs = [-5, 0, 5, 10, 15, 20]

    single = [single_path_case(s, 400, 1000 + i) for i, s in enumerate(snrs)]
    print("== single path: RMSE / sqrt(CRB) ==")
    for r in single:
        print(f"  SNR={r['snr_db']:3d} ratio={r['ratio']:.3f} n_ok={r['n_ok']} "
              f"rmse={np.round(r['rmse'], 4)} std={np.round(r['std'][:4], 4)}")

    strong = [two_path_case(s, 0.0, 0.25, 60, 4000 + i) for i, s in enumerate(snrs)]
    coupled = [two_path_case(s, 0.0, 1.0, 60, 2000 + i) for i, s in enumerate(snrs)]
    separated = [two_path_case(s, 1.6 * GRID_U, 1.0, 60, 3000 + i)
                 for i, s in enumerate(snrs)]

    for tag, rows in (("dphi=0, dtau=0.25", strong), ("dphi=0, dtau=1", coupled),
                      ("dphi=1.6 cells", separated)):
        print(f"\n== two path ({tag}) ==")
        for r in rows:
            rj = "None" if r["ratio_joint"] is None else f"{r['ratio_joint']:.2f}"
            rd = "None" if r["ratio_dec"] is None else f"{r['ratio_dec']:.2f}"
            print(f"  SNR={r['snr_db']:3d} joint={rj} dec={rd} "
                  f"n_ok={r['n_ok']} n_fail={r['n_fail']}")

    with open(os.path.join(OUT_DATA, "a7_mc_crb.json"), "w") as f:
        json.dump(dict(single=single, strong=strong, coupled=coupled,
                       separated=separated, snrs=snrs, note="local LS estimator, oracle init"), f, indent=1)

    make_figure(single, strong, coupled, separated, snrs)


if __name__ == "__main__":
    main()
