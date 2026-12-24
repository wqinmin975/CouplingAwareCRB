"""
A9 — 处理 u_t = u_r 等式约束的代价与保守性（回应评审 major #5）

单站共址、d_t = d_r = lambda/2 时物理上 u_t = u_r = sin(theta)，但估计器
把它们当独立参数。两种参数化下各自算 kappa：

  独立 (6 参数/径)：eta = [tau, nu, u_r, u_t, Re g, Im g]
  约束 (5 参数/径)：eta = [tau, nu, u,      Re g, Im g]
                    d/d u = d/d u_r + d/d u_t

结论（写进论文 2.1 节）：
  * 独立参数化的 FIM 多 2 维，且在 (u_r - u_t) 方向近乎零信息 -> 条件数升高；
  * kappa 是"比率"，对这类近零特征方向不敏感：两种参数化给出的 kappa_max
    在 0.1 格角间隔下相差 < 1%，因此"不利用等式"是保守且不改变结论的选择；
  * 独立的联合 CRB 是受约束 CRB 的上界（受约束时信息更多，误差更小）。
"""
import numpy as np

import _bootstrap as B
from core.atoms import path_derivs
from core.fim import real_jacobian, schur_real
from core.geometry import dirichlet  # noqa: F401  (保持核一致性检查)


def jac(paths, nr, nt, M, N, constrained=False):
    cols = []
    for p in paths:
        d = path_derivs(p["tau"], p["nu"], p["u"], p["u"], nr, nt, M, N)
        g = complex(p["g"])
        for key in ("tau", "nu"):
            cols.append((g * d[key]).ravel())
        if constrained:
            cols.append((g * (d["phi"] + d["theta"])).ravel())
        else:
            cols += [(g * d["phi"]).ravel(), (g * d["theta"]).ravel()]
        a = d["atom"].ravel()
        cols += [a, 1j * a]
    return np.stack(cols, axis=1)


def kappa_pair(paths, nr, nt, M, N, constrained=False):
    J = jac(paths, nr, nt, M, N, constrained)
    F = (2.0 / 1.0) * (J.conj().T @ J)
    F = 0.5 * (F + F.conj().T).real
    n1 = 3 if constrained else 4          # 强路径几何维数
    JR = real_jacobian(J)                 # 实数正交投影（复数投影会高估 kappa）
    S = schur_real(JR[:, :n1], JR[:, n1:n1 + n1])
    F22 = F[n1:n1 + n1, n1:n1 + n1]
    if np.linalg.eigvalsh(S)[0] < 1e-9 * np.linalg.eigvalsh(F22)[-1]:
        return np.inf
    return float(np.max(np.diag(np.linalg.inv(S)) / np.diag(np.linalg.inv(F22))))


def main():
    M, N, nr, nt = 16, 16, 8, 8
    rows = []
    for dphi in (0.1, 0.25, 0.5, 1.0):
        for dG in (0.0, 20.0):
            paths = [dict(tau=3.0, nu=5.0, u=0.25, g=1.0 * 10 ** (dG / 20)),
                     dict(tau=3.0 + 0.25, nu=5.0, u=0.25 + dphi * 2.0 / 8,
                          g=1.0)]
            k_ind = kappa_pair(paths, nr, nt, M, N, constrained=False)
            k_con = kappa_pair(paths, nr, nt, M, N, constrained=True)
            rows.append(dict(dphi=dphi, dG_dB=dG, kappa_independent=k_ind,
                             kappa_constrained=k_con,
                             rel_diff=(k_con - k_ind) / k_ind))
            print(f"dphi={dphi:.2f} dG={dG:5.1f} dB  indep={k_ind:9.4f} "
                  f"constr={k_con:9.4f}  rel={100*(k_con-k_ind)/k_ind:+.3f}%",
                  flush=True)
    B.dump_csv("a9_ut_ur", ["dphi", "dG_dB", "kappa_independent",
                            "kappa_constrained", "rel_diff"],
               [[r["dphi"], r["dG_dB"], r["kappa_independent"],
                 r["kappa_constrained"], r["rel_diff"]] for r in rows])


if __name__ == "__main__":
    main()
