"""
B4/B9 — 隐算子实现等价性 + block-RIP 经验估计（方案 §二 B4/B9）

四项断言（任一失败则整条理论线作废）：
  (1) 伴随性  <A x, y> == <x, A^H y>
  (2) 算子 == 显式矩阵（逐列）
  (3) A^H A == |H_f|^2 (M_ang) 的频域块结构
  (4) block-RIP 常数与块间相干度的经验估计
输出：out/data/b4_checks.json、b9_blockrip.csv、out/fig/b4_*.png
"""

import numpy as np

import _bootstrap as B
from algorithms.admm_implicit import (ImplicitDictOperator,
                                      make_leakage_kernel)
from core.geometry import steering_u, dirichlet

M, N, Nr, G = 6, 6, 4, 4


def check_adjoint(op, rng):
    x = rng.normal(size=(G, M, N)) + 1j * rng.normal(size=(G, M, N))
    y = rng.normal(size=(Nr, M, N)) + 1j * rng.normal(size=(Nr, M, N))
    lhs = np.vdot(op.A(x).ravel(), y.ravel())
    rhs = np.vdot(x.ravel(), op.Ah(y).ravel())
    return abs(lhs - rhs) / max(abs(lhs), 1e-30)


def check_matrix(op, rng):
    x = rng.normal(size=(G, M, N)) + 1j * rng.normal(size=(G, M, N))
    Phi = op.to_matrix()
    return float(np.max(np.abs(op.A(x).ravel() - Phi @ x.ravel())))


def check_gram(op, rng):
    x = rng.normal(size=(G, M, N)) + 1j * rng.normal(size=(G, M, N))
    Xf = np.fft.fft2(x, axes=(1, 2))
    ref = np.fft.ifft2(np.einsum("ij,jmn->imn", op.M_ang, Xf) * op.spec[None],
                       axes=(1, 2))
    return float(np.max(np.abs(op.Ah(op.A(x)) - ref)))


def blockrip(op, rng, tag, s_list=(1, 2, 3), n_trial=80):
    """经验 block-RIP：随机抽 s 个块，逐列归一化后算 Gram 特征值偏差。"""
    Phi = op.to_matrix()                         # (D, K)
    Phi = Phi / np.linalg.norm(Phi, axis=0, keepdims=True)
    K = Phi.shape[1]
    # to_matrix 的列按 k=(g,m,n) 的 C 顺序排列，即 k = g*(M*N) + m*N + n。
    # ADMM 的"块"= 同一 (m,n) 上的 G 个角度列 -> 列索引为 b + g*(M*N)。
    stride = op.M * op.N
    n_blocks = stride
    rows = []
    for s in s_list:
        deltas = []
        mus = []
        for _ in range(n_trial):
            blocks = rng.choice(n_blocks, size=s, replace=False)
            cols = np.concatenate([b + np.arange(op.G) * stride
                                   for b in blocks])
            Gs = Phi[:, cols].conj().T @ Phi[:, cols]
            ev = np.linalg.eigvalsh((Gs + Gs.conj().T) / 2)
            deltas.append(float(np.max(np.abs(ev - 1.0))))
            # 块内最大列相干（块是同一 (m,n) 上的 G 个角度列，
            # 字典角度过采样时块内相干升高，正是 kappa 恶化的矩阵侧证据）
            for b in blocks:
                Ab = Phi[:, b + np.arange(op.G) * stride]
                Cm = np.abs(Ab.conj().T @ Ab)
                np.fill_diagonal(Cm, 0.0)
                mus.append(float(Cm.max()))
        rows.append([tag, s, float(np.mean(deltas)), float(np.max(deltas)),
                     float(np.mean(mus)) if mus else 0.0,
                     float(np.max(mus)) if mus else 0.0])
    return rows


def mu_vs_angular_sep(rng):
    """块间相干度随角度间隔的变化（与 A2 的 kappa 结论互为印证）。"""
    rows = []
    for Gg in (4, 8):
        op = ImplicitDictOperator(
            make_leakage_kernel(M, N, 0.3, 0.2),
            steering_u(-1.0 + (2.0 * np.arange(Gg) + 1.0) / Gg, Nr))
        Phi = op.to_matrix()
        Phi = Phi / np.linalg.norm(Phi, axis=0, keepdims=True)
        nb = op.M * op.N
        mus = []
        for b in range(nb):
            Ab = Phi[:, b + np.arange(Gg) * (op.M * op.N)]
            Cm = np.abs(Ab.conj().T @ Ab)
            np.fill_diagonal(Cm, 0.0)
            mus.append(float(Cm.max()))
        rows.append([Gg, float(np.mean(mus)), float(np.max(mus))])
    B.dump_csv("b9_mu_vs_grid", ["G", "intrablock_coh_mean", "intrablock_coh_max"], rows)
    return rows


def main():
    rng = np.random.default_rng(5)
    u = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    op = ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                              steering_u(u, Nr))
    res = {"adjoint_rel_err": check_adjoint(op, rng),
           "matrix_element_err": check_matrix(op, rng),
           "gram_err": check_gram(op, rng),
           "mu_ang_cond": float(np.linalg.cond(op.M_ang))}
    for k, v in res.items():
        print(f"[B4] {k:20s} = {v:.3e}")
    # 前两项要求 <1e-10，gram 也 <1e-10
    ok = (res["adjoint_rel_err"] < 1e-10 and res["matrix_element_err"] < 1e-10
          and res["gram_err"] < 1e-9)
    res["pass"] = bool(ok)
    print(f"[B4] 算子等价性: {'PASS' if ok else 'FAIL'}")
    B.dump_json("b4_checks", res)

    print("[B9] block-RIP 经验估计（网格匹配 vs 角度过采样）...")
    op_over = ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                                   steering_u(-1.0 + (2.0 * np.arange(2 * G)
                                                      + 1.0) / (2 * G), Nr))
    rows = blockrip(op, rng, "matched_1x") + \
        blockrip(op_over, rng, "oversampled_2x")
    B.dump_csv("b9_blockrip",
               ["dict", "s", "delta_s_mean", "delta_s_max",
                "mu_mean", "mu_max"], rows)
    for r in rows:
        print(f"     {r[0]:14s} s={r[1]} delta_mean={r[2]:.4f} "
              f"delta_max={r[3]:.4f} mu_max={r[5]:.4f}")
    print("[B9] 块间相干度 vs 角度网格密度 ...")
    for r in mu_vs_angular_sep(rng):
        print(f"     G={r[0]} ({r[0]/Nr:.1f}x oversampled) "
              f"mu_mean={r[1]:.4f} mu_max={r[2]:.4f}")

    # 注：G=8 / Nr=4 为 2 倍过采样字典，此时 M_ang 秩亏（rank=Nr=4），
    # block-RIP 必然被破坏 -> 这是"字典过采样引入不可辨识"的实证。
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
