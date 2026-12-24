"""
fill_swap.py — 贪心支撑修复（论文 fill-swap 的骨架实现，对应方案 §二 B6）

在 ADMM 给出的块支撑上做两件事：
  add  : 贪心加入使残差下降最多的新块
  swap : 用最佳候选块替换最弱的已有块
两种操作都要求**残差严格下降**才接受，因此残差序列单调，这是 B6 要验证的
第一条性质（Level-2 收敛证明的实验前提）。

关键加速：候选块增益一次算出。
  A^HA 的块结构使  Phi_b^H Phi_b = ||h||^2 * M_ang（与块位置无关），
  故对全部 (m,n) 的候选增益可以只做一次 Ah(r) 得到
      g_b = u_b^H M_ang^{-1} u_b,   u_b = Ah(r)[:, m, n]
排序不分量纲，常数 ||h||^2 直接略去。256 个候选项只花 1 次 FFT。
"""

import numpy as np


def _phi_block(op, pos, rng_g=None):
    """块 pos=(m,n) 对应的 G 列（每列一个角度的原子），形状 (D, G)。"""
    G, M, N, Nr = op.G, op.M, op.N, op.Nr
    e = np.zeros((G, M, N), dtype=complex)
    if rng_g is None:
        rng_g = range(G)
    cols = []
    for g in rng_g:
        e[:] = 0.0
        e[g, pos[0], pos[1]] = 1.0
        cols.append(op.A(e).ravel())
    return np.stack(cols, axis=1)


def build_phi(op, S):
    """支撑集 S（块位置列表）对应的显式算子，形状 (D, len(S)*G)。"""
    return np.concatenate([_phi_block(op, pos) for pos in S], axis=1)


def ls_on_support(op, S, y):
    """在固定支撑上做最小二乘，返回 (x_blocks (len(S),G), 残差范数)。"""
    if not S:
        return np.zeros((0, op.G), dtype=complex), float(np.linalg.norm(y))
    Phi = build_phi(op, S)
    x, *_ = np.linalg.lstsq(Phi, y.ravel(), rcond=None)
    r = y.ravel() - Phi @ x
    return x.reshape(len(S), op.G), float(np.linalg.norm(r))


def candidate_gains(op, r_vec, M_ang_inv):
    """一次 FFT 得到所有 (m,n) 块的增益，形状 (M,N)。"""
    z = op.Ah(r_vec.reshape(op.Nr, op.M, op.N))          # (G,M,N)
    # g[m,n] = u^H M_ang^{-1} u
    u = z.reshape(op.G, -1)
    quad = np.real(np.einsum("ik,ij,jk->k", u.conj(), M_ang_inv, u))
    return quad.reshape(op.M, op.N)


class FillSwap:
    """贪心 add / swap 支撑修复。"""

    def __init__(self, op, max_add=10, max_swap=10, drop_tol=1e-9,
                 penalty=0.0, n_weakest=3, verbose=True):
        """penalty: 接受一次 add/swap 所需的最小残差平方下降。

        这是防止"贪心吃噪声"的关键：无惩罚时每个候选块都能让残差降一点点
        （拟合噪声），支撑会一路膨胀到 F1 崩掉。取 penalty ~ 2*sigma^2*G
        （块自由度 × 噪声功率）即等价于一次约 2 倍噪声能量的显著性检验。
        """
        self.op = op
        self.max_add = max_add
        self.max_swap = max_swap
        self.drop_tol = drop_tol
        self.penalty = penalty
        self.n_weakest = n_weakest
        self.verbose = verbose
        self.M_ang_inv = np.linalg.inv(op.M_ang)
        self.hist = {"iters": [], "residual": [], "action": [], "support": []}

    # ---------- 主流程 ----------
    def fit(self, y, S_init):
        op = self.op
        S = [tuple(map(int, p)) for p in S_init]
        xb, res = ls_on_support(op, S, y)
        yv = y.ravel()
        self._log("init", res, S)

        n_add = n_swap = 0
        while n_add < self.max_add or n_swap < self.max_swap:
            r_vec = yv - build_phi(op, S) @ xb.ravel() if S else yv.copy()
            gains = candidate_gains(op, r_vec, self.M_ang_inv)

            # 候选（排除已在 S 的块），按增益降序
            mask = np.ones_like(gains, dtype=bool)
            for (m, n) in S:
                mask[m, n] = False
            sel = np.where(mask, gains, -np.inf).ravel()
            order = np.argsort(sel)[::-1]
            n_cand = max(1, self.n_weakest * 2)
            cands = [tuple(map(int, np.unravel_index(int(idx), gains.shape)))
                     for idx in order[:n_cand]
                     if np.isfinite(sel[idx])]

            improved = False

            # --- add ---
            if n_add < self.max_add and cands:
                best, best_res = None, res
                for c in cands[:3]:
                    S2 = S + [c]
                    _, r2 = ls_on_support(op, S2, y)
                    drop = best_res ** 2 - r2 ** 2
                    if drop > self.penalty and r2 < best_res - self.drop_tol:
                        best, best_res = c, r2
                if best is not None:
                    S.append(best)
                    xb, res = ls_on_support(op, S, y)
                    n_add += 1
                    improved = True
                    self._log(f"add{best}", res, S)

            # --- swap（add 无改进时才尝试）---
            if not improved and n_swap < self.max_swap and S:
                weak_idx = np.argsort(np.linalg.norm(xb, axis=1))[:self.n_weakest]
                best = None
                for wi in weak_idx:
                    trial_base = [p for k, p in enumerate(S) if k != wi]
                    for c in cands[:3]:
                        if tuple(c) in trial_base:
                            continue
                        S2 = trial_base + [tuple(c)]
                        _, r2 = ls_on_support(op, S2, y)
                        drop = res ** 2 - r2 ** 2
                        if (drop > self.penalty and r2 < res - self.drop_tol
                                and (best is None or r2 < best[1])):
                            best = (S2, r2, wi, tuple(c))
                if best is not None:
                    S = best[0]
                    xb, res = ls_on_support(op, S, y)
                    n_swap += 1
                    improved = True
                    self._log(f"swap{best[2]}->{best[3]}", res, S)

            if not improved:
                break

        self.support = S
        self.x_blocks = xb
        self.residual = res
        return self._to_grid(xb, S), self.hist

    # ---------- 工具 ----------
    def _to_grid(self, xb, S):
        G, M, N = self.op.G, self.op.M, self.op.N
        x = np.zeros((G, M, N), dtype=complex)
        for k, (m, n) in enumerate(S):
            x[:, m, n] = xb[k]
        return x

    def _log(self, action, res, S):
        self.hist["iters"].append(len(self.hist["iters"]) + 1)
        self.hist["residual"].append(float(res))
        self.hist["action"].append(action)
        self.hist["support"].append(len(S))
        if self.verbose:
            print(f"     [{action:>12s}] residual={res:.6f} |S|={len(S)}")


def support_f1(x_est, x_true, thr=1e-3):
    """块支撑的 F1（以 (m,n) 位置为块，块能量是否超阈）。"""
    Se = set(map(tuple, np.argwhere(np.linalg.norm(x_est, axis=0) > thr)))
    St = set(map(tuple, np.argwhere(np.linalg.norm(x_true, axis=0) > 1e-12)))
    if not Se and not St:
        return 1.0
    inter = len(Se & St)
    prec = inter / max(len(Se), 1)
    rec = inter / max(len(St), 1)
    return 2 * prec * rec / max(prec + rec, 1e-30)
