"""
A10 — 耦合因子 kappa 对"估计参数集"的依赖

问题：论文 Fig.1/Table 3 的 kappa 是六参数（tau,nu,phi,theta + 增益）模型下的量，
而第 4 节的估计器（Nt=1）只估 (tau,nu,u_r)。kappa 是"联合 CRB / 解耦 CRB"之比，
两个矩阵都随参数集变化，因此 kappa 不是纯几何量，而是"相对于某个估计目标"的量。
本脚本把两种参数集并列算出，并给三个自检：

  自检 A：解析导数 vs 中心差分（逐列相对误差）
  自检 B：投影式 Schur 补（core.fim.coupling_factor）vs 直接对全 FIM 求逆
  自检 C：五参数集下 kappa 对 Nt 的不变性（两路径共享发射方向时应有此性质）

输出：out/data/a10_kappa_estimand.csv, out/data/a10_kappa_estimand.json,
      out/fig/a10_kappa_estimand.png
"""

import json

import numpy as np

import _bootstrap as B
from core.atoms import path_atom, path_derivs
from core.fim import coupling_factor, two_path_config

M, N, nt, nr = 32, 8, 8, 8
DTHETA_GRID = 2.0 / nr
DTAU_GRID = 1.0
FIVE = ("tau", "nu", "phi")
SIX = ("tau", "nu", "phi", "theta")


def build_J(paths, keys, nt_use, M, N, numeric=False, h=1e-6):
    """J 的列顺序：(每路径) 各几何参数, Re g, Im g。numeric=True 用中心差分。"""
    cols = []
    for p in paths:
        g = complex(p["g"])
        if not numeric:
            d = path_derivs(p["tau"], p["nu"], p["phi"], p["theta"], nr, nt_use, M, N)
            for k in keys:
                cols.append((g * d[k]).ravel())
            a = d["atom"].ravel()
        else:
            def mu(v):
                return (v[4] + 1j * v[5]) * path_atom(v[0], v[1], v[2], v[3],
                                                      nr, nt_use, M, N).ravel()
            base = np.array([p["tau"], p["nu"], p["phi"], p["theta"],
                             p["g"].real, p["g"].imag], dtype=float)
            for k in keys:
                j = {"tau": 0, "nu": 1, "phi": 2, "theta": 3}[k]
                vp = base.copy(); vp[j] += h
                vm = base.copy(); vm[j] -= h
                cols.append((mu(vp) - mu(vm)) / (2 * h))
            a = path_atom(p["tau"], p["nu"], p["phi"], p["theta"],
                          nr, nt_use, M, N).ravel()
        cols.append(a); cols.append(1j * a)
    return np.stack(cols, axis=1)


def kappa_realproj(paths, keys, nt_use, M, N, weak=-1):
    """实数正交投影版 Schur 补。

    注意：不能用 J1 的"复"列空间做投影。复增益对 (a, i a) 使 J1 的复秩比实数
    自由度少 1，复数投影会把 i*psi 这类"模型切空间之外"的方向也一并扣掉，
    从而过度扣除强路径可解释成分、把 kappa 抬高（实测 1.1--2.1 倍）。
    """
    J = build_J(paths, keys, nt_use, M, N)
    JR = np.vstack([J.real, J.imag])
    m = len(keys) + 2
    b = (weak % len(paths)) * m
    JR1, JR2 = JR[:, :b], JR[:, b:b + m]
    Q, _ = np.linalg.qr(JR1)
    S = 2.0 * (JR2.T @ (JR2 - Q @ (Q.T @ JR2)))
    S = 0.5 * (S + S.T)
    F22 = 2.0 * (JR2.T @ JR2)
    F22 = 0.5 * (F22 + F22.T)
    if np.linalg.eigvalsh(S)[0] < 1e-12 * np.linalg.eigvalsh(F22)[-1]:
        return None, dict(singular=True)
    return {n: float(np.linalg.inv(S)[j, j] / np.linalg.inv(F22)[j, j])
            for j, n in enumerate(keys)}, dict(singular=False)


def kappa_direct(paths, keys, nt_use, M, N, weak=-1):
    """kappa_i = inv(F)[i,i] / inv(F22)[i,i]，直接用块逆公式，不经投影。"""
    J = build_J(paths, keys, nt_use, M, N)
    F = 2.0 * (J.conj().T @ J)
    F = 0.5 * (F + F.conj().T).real
    m = len(keys) + 2
    P = len(paths)
    b = (weak % P) * m
    F22 = F[b:b + m, b:b + m]
    ev = np.linalg.eigvalsh(F22)
    if np.linalg.eigvalsh(F)[0] < 1e-9 * ev[-1]:
        return None, dict(singular=True, cond_F22=float("inf"))
    Fi = np.linalg.inv(F)
    Fi22 = np.linalg.inv(F22)
    k = {}
    for j, name in enumerate(keys):
        k[name] = float(Fi[b + j, b + j] / Fi22[j, j])
    return k, dict(singular=False, cond_F22=float(np.linalg.cond(F22)),
                   cond_F=float(np.linalg.cond(F)))


def selfcheck_A():
    """解析 vs 数值导数，逐列相对误差（取几个代表几何）。"""
    worst = 0.0
    for dphi, dtau in [(0.0625, 0.0), (0.1, 0.25), (0.25, 0.5)]:
        p = two_path_config(dphi, dtau=dtau, dG_dB=20.0)
        for keys, nt_use in ((SIX, 8), (FIVE, 1)):
            Ja = build_J(p, keys, nt_use, M, N)
            Jn = build_J(p, keys, nt_use, M, N, numeric=True)
            den = np.linalg.norm(Jn, axis=0)
            rel = np.linalg.norm(Ja - Jn, axis=0) / np.maximum(den, 1e-30)
            worst = max(worst, float(rel.max()))
    return worst


def selfcheck_B():
    """实数投影 vs 直接求逆（应一致到 1e-12）；同时给出论文旧复数投影的偏差。"""
    worst_eq, worst_paper = 0.0, 0.0
    for dphi, dtau in [(0.025, 0.25), (0.1, 0.25), (0.25, 0.25), (0.5, 0.5)]:
        p = two_path_config(dphi, dtau=dtau, dG_dB=20.0)
        kr, _ = kappa_realproj(p, SIX, nt, M, N)
        kd, _ = kappa_direct(p, SIX, nt, M, N)
        kp, _ = coupling_factor(p, nr, nt, M, N)
        for name in SIX:
            worst_eq = max(worst_eq, abs(kr[name] - kd[name]) / max(abs(kd[name]), 1e-30))
            worst_paper = max(worst_paper, (kp[name] - kr[name]) / max(abs(kr[name]), 1e-30))
    return dict(realproj_vs_inverse=worst_eq, paper_projection_inflation=worst_paper)


def selfcheck_C():
    """五参数集下 kappa 与 Nt 无关（两路径共享 u_t）。"""
    worst = 0.0
    for dphi, dtau in [(0.1, 0.25), (0.25, 0.25), (0.5, 0.0), (1.0, 0.5)]:
        p = two_path_config(dphi, dtau=dtau, dG_dB=20.0)
        k8, _ = kappa_realproj(p, FIVE, 8, M, N)
        k1, _ = kappa_realproj(p, FIVE, 1, M, N)
        for name in FIVE:
            worst = max(worst, abs(k8[name] - k1[name]) / max(abs(k1[name]), 1e-30))
    return worst


def main():
    chk = dict(A_analytic_vs_numeric=selfcheck_A(),
               B_projection_vs_inverse=selfcheck_B(),
               C_nt_invariance_five=selfcheck_C())
    print("self-checks:", json.dumps(chk, indent=1))

    dphis = np.linspace(0, 2 * DTHETA_GRID, 33)[1:]      # 跳过完全重合
    delays = [0.0, 0.25, 0.5, 1.0, 2.0]
    rows, summary = [], {}
    for dtau in delays:
        for dphi in dphis:
            p = two_path_config(dphi, dtau=dtau, dG_dB=20.0)
            k6, d6 = kappa_realproj(p, SIX, 8, M, N)
            k5, d5 = kappa_realproj(p, FIVE, 1, M, N)
            x = dphi / DTHETA_GRID
            if k6 is None or k5 is None:
                rows.append([x, dtau, np.inf, np.inf, np.nan, np.nan])
                continue
            m6, m5 = max(k6.values()), max(k5.values())
            rows.append([x, dtau, m6, m5, m5 / m6, k6["tau"]])
        seq6 = [(r[0], r[2]) for r in rows if r[1] == dtau]
        seq5 = [(r[0], r[3]) for r in rows if r[1] == dtau]
        def cross(seq):
            for x, v in sorted(seq):
                if np.isfinite(v) and v < 1.1:
                    return round(float(x), 3)
            return None
        summary[str(dtau)] = dict(cross_six=cross(seq6), cross_five=cross(seq5),
                                  kmax6_at_first=round(float(seq6[0][1]), 1),
                                  kmax5_at_first=round(float(seq5[0][1]), 1))
    B.dump_csv("a10_kappa_estimand",
               ["dphi_in_grid", "dtau_in_grid", "kmax_six", "kmax_five",
                "ratio_five_over_six", "kappa_tau_six"], rows)
    with open(B.DATA + "/a10_kappa_estimand.json", "w") as f:
        json.dump(dict(selfcheck=chk, summary=summary), f, indent=1)
    for k, v in summary.items():
        print(f"dtau={k}: six cross={v['cross_six']}  five cross={v['cross_five']}"
              f"  (kmax at 0.25 step: {v['kmax6_at_first']} vs {v['kmax5_at_first']})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for dtau in delays:
        s = [r for r in rows if r[1] == dtau]
        x = [r[0] for r in s]
        ax[0].plot(x, [r[2] for r in s], "-", lw=1.2)
        ax[0].plot(x, [r[3] for r in s], "--", lw=1.0)
        ax[1].plot(x, [r[4] for r in s], "-", lw=1.2, label=rf"$\Delta\tau={dtau}$")
    ax[0].set_yscale("log"); ax[0].axhline(1.1, color="k", lw=0.6, ls=":")
    ax[0].set_xlabel(r"angular separation (grid steps)")
    ax[0].set_ylabel(r"$\kappa_{\max}$")
    ax[0].set_title("solid: six-parameter, dashed: five-parameter")
    ax[1].set_xlabel(r"angular separation (grid steps)")
    ax[1].set_ylabel(r"$\kappa_{\max}^{(5)}/\kappa_{\max}^{(6)}$")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(B.FIG + "/a10_kappa_estimand.png", dpi=170)
    print("figure ->", B.FIG + "/a10_kappa_estimand.png")


if __name__ == "__main__":
    main()
