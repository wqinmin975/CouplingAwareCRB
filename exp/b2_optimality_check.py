"""
B2 — 凸子问题的独立对拍（方案 §二 B2，Level-1 收敛证明的实验支点）

做什么：同一块稀疏问题，用两套完全独立的求解路径
  (i) 本文的隐算子闭式 ADMM
  (ii) FISTA（加速近端梯度，与 ADMM 无共享实现）
比较最终目标值与支撑集，验证 ADMM 确实解到凸最优，而不是"停在某个
看似收敛的点"。

输出：out/data/b2_optimality.csv、out/fig/b2_optimality.png
"""

import numpy as np

import _bootstrap as B
from algorithms.admm_implicit import (BlockSparseADMM, ImplicitDictOperator,
                                      generate_scene, make_leakage_kernel)
from core.geometry import steering_u

G, M, N, Nr = 4, 8, 8, 4


def block_soft(x, thr):
    """对 (G,M,N) 按 (m,n) 的 G 维块做软阈值。"""
    nrm = np.linalg.norm(x, axis=0)
    shrink = np.maximum(1.0 - thr / np.maximum(nrm, 1e-15), 0.0)
    return x * shrink[None]


def fista(op, y, lam, n_iter=3000, tol=1e-12):
    """块稀疏 LASSO 的 FISTA（独立参照解）。"""
    L = float(op.spec.max() * np.max(np.linalg.eigvalsh(op.M_ang)))
    step = 1.0 / L
    x = np.zeros((op.G, op.M, op.N), dtype=complex)
    z = x.copy(); t = 1.0
    hist = []
    for _ in range(n_iter):
        grad = op.Ah(op.A(z) - y)
        xn = block_soft(z - step * grad, lam * step)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = xn + ((t - 1) / tn) * (xn - x)
        if np.linalg.norm(xn - x) / max(np.linalg.norm(xn), 1e-30) < tol:
            x = xn
            break
        x = xn; t = tn
        hist.append(np.sum(np.linalg.norm(op.A(x) - y) ** 2) / 2
                    + lam * np.sum(np.linalg.norm(x, axis=0)))
    return x, hist


def objective(op, x, y, lam):
    return 0.5 * np.sum(np.abs(op.A(x) - y) ** 2) + lam * np.sum(
        np.linalg.norm(x, axis=0))


def support(x, thr=1e-3):
    return set(map(tuple, np.argwhere(np.linalg.norm(x, axis=0) > thr)))


def main():
    u = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    op = ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                              steering_u(u, Nr))
    x0 = generate_scene(G, M, N, P=3, seed=7)
    rng = np.random.default_rng(21)
    snr = 15.0
    p = np.mean(np.abs(op.A(x0)) ** 2)
    sig = np.sqrt(p / 10 ** (snr / 10))
    y = op.A(x0) + sig / np.sqrt(2) * (rng.normal(size=(Nr, M, N))
                                       + 1j * rng.normal(size=(Nr, M, N)))

    rows = []
    for lam in (0.3, 1.0, 3.0):
        admm = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=1200, tol=1e-12)
        xa, ha = admm.fit(y)
        xf, hf = fista(op, y, lam, n_iter=4000)
        fa, ff = objective(op, xa, y, lam), objective(op, xf, y, lam)
        rel = abs(fa - ff) / max(abs(ff), 1e-30)
        Sa, Sf = support(xa), support(xf)
        f1 = (len(Sa & Sf) / max(len(Sa | Sf), 1))
        rows.append([lam, float(fa), float(ff), float(rel),
                     len(Sa), len(Sf), float(f1), admm.iters])
        print(f"[B2] lam={lam:4.1f}  f_admm={fa:.6f} f_fista={ff:.6f} "
              f"rel={rel:.2e} |S|={len(Sa)}/{len(Sf)} F1={f1:.3f}")
    B.dump_csv("b2_optimality",
               ["lam", "f_admm", "f_fista", "rel_diff",
                "support_admm", "support_fista", "f1", "admm_iters"], rows)

    ok = all(r[3] < 1e-5 for r in rows)
    print(f"[B2] ADMM 与独立 FISTA 的最优值一致 (rel<1e-5): "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
