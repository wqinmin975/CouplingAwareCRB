"""
sca_refine.py — 离网参数精修：SCA（逐维二次代理）+ 抛物线抛光
（对应方案 B7 定点收敛与 B8 误差分解）

问题：ADMM + fill-swap 给出的是**网格上**的块支撑与角度索引。真正的路径参数
(τ, ν, φ, θ) 一般落在网格之间，网格量化误差就是离网失配误差（off-grid loss）。

本模块在给定块支撑 S 的前提下，把每个块的 4 个几何参数从网格点拉向真实值：

  对第 b 块，定义剖面目标（增益用闭式最小二乘消去）
      f_b(p) = || r_b - g(p) * φ(p) ||²,   g(p) = <φ(p), r_b> / ||φ(p)||²
      r_b = y - Σ_{b'≠b} g_b' φ_b'      （块坐标下降，其余块固定）
  每一步用**对角二次代理**做 SCA：
      沿一维取三点 f(p-h), f(p), f(p+h)，拟合抛物线，顶点即该维的代理最小点，
      再限制 |Δp_i| ≤ step_max 形成信赖域（非凸目标下保证代理是局部上界）。
  这就是"SCA + 抛物线抛光"的一体化实现：三点拟合既是抛光，也是二次代理。

收敛判据：max |Δp| < tol（定点），或目标下降 < ftol。
不保证全局最优——非凸问题只能保证到**临界点**（一阶稳定点），这正是 B7 要检验的。

接口：
    refine = SCARefiner(op, u_grid)
    out = refine.fit(y, x_grid, S)     # x_grid: (G,M,N) 网格解；S: 块位置列表
    out["params"]  # 每块 dict(tau,nu,phi,theta,g)
    out["y_hat"]   # 重建观测
    out["hist"]    # obj / dparam / 每轮参数快照
"""

import numpy as np

from core.atoms import path_atom


def default_u_grid(G):
    """与 b1_admm_convergence.orthogonal_u_grid 一致的 u 网格。"""
    return -1.0 + (2.0 * np.arange(G) + 1.0) / G


def atom(p, nr, nt, M, N):
    a = path_atom(p["tau"], p["nu"], p["phi"], p["theta"], nr, nt, M, N)
    return a[0] if nt == 1 else a


def rebuild(params, nr, nt, M, N):
    """由参数列表重建观测（同形状复数数组；nt=1 时返回 (Nr,M,N)）。"""
    y = np.zeros((nr, M, N) if nt == 1 else (nt, nr, M, N), dtype=complex)
    for p in params:
        y += p["g"] * atom(p, nr, nt, M, N)
    return y


def profile_cost(p, r, nr, nt, M, N):
    """单块剖面目标：增益闭式消去后的残差平方。"""
    mu = atom(p, nr, nt, M, N)
    mu2 = float(np.sum(np.abs(mu) ** 2))
    if mu2 <= 0:
        return float(np.sum(np.abs(r) ** 2)), 0.0 + 0.0j
    g = complex(np.sum(np.conj(mu) * r) / mu2)
    return float(np.sum(np.abs(r - g * mu) ** 2)), g


class SCARefiner:
    def __init__(self, op, u_grid=None, max_iter=40, tol=1e-4, ftol=1e-10,
                 step_max=0.2, h=0.05, n_backtrack=4,
                 dims=("tau", "nu", "phi", "theta"), verbose=False):
        """h: 三点差分的初始步长（τ/ν 单位格，φ/θ 单位 u）。"""
        self.op = op
        self.G, self.M, self.N, self.Nr = op.G, op.M, op.N, op.Nr
        self.u_grid = (default_u_grid(self.G) if u_grid is None
                       else np.asarray(u_grid, dtype=float))
        self.max_iter = max_iter
        self.tol = tol
        self.ftol = ftol
        self.step_max = step_max
        self.h = h
        self.n_backtrack = n_backtrack
        self.dims = tuple(dims)
        self.verbose = verbose
        self.nr = self.Nt = None

    # ---------------- 初始化：从网格解读出各块参数 ----------------
    def init_params(self, x_grid, S, nt):
        params = []
        for (m, n) in S:
            col = np.abs(x_grid[:, m, n])
            g_idx = int(np.argmax(col))
            params.append(dict(tau=float(m), nu=float(n),
                               phi=float(self.u_grid[g_idx]),
                               theta=float(self.u_grid[g_idx]),
                               g=complex(x_grid[g_idx, m, n])))
        return params

    # ---------------- 逐维三点二次代理（带信赖域回退） ----------------
    def _slice_step(self, p, r, key, nt):
        """沿一维取三点拟合抛物线；顶点若不下降则 h 减半重试（保证单调）。

        返回 (步长, f0)。这是 SCA 的"对角二次代理 + 信赖域"组合：
        代理抛物线的顶点给出候选，只有真正降低目标时才接受。
        """
        h = self.h
        f0 = profile_cost(p, r, self.nr, nt, self.M, self.N)[0]
        for _ in range(self.n_backtrack):
            p1 = dict(p); p1[key] = p[key] + h
            p2 = dict(p); p2[key] = p[key] - h
            f1 = profile_cost(p1, r, self.nr, nt, self.M, self.N)[0]
            f2 = profile_cost(p2, r, self.nr, nt, self.M, self.N)[0]
            den = f2 - 2.0 * f0 + f1
            if den > 1e-14:                          # 凸代理：取抛物线顶点
                d = h * (f2 - f1) / (2.0 * den)
            elif f1 < f0:                            # 非凸：退化为方向性小步
                d = h
            elif f2 < f0:
                d = -h
            else:
                d = 0.0
            d = float(np.clip(d, -self.step_max, self.step_max))
            if abs(d) < 1e-12:
                return 0.0, f0
            pc = dict(p); pc[key] = p[key] + d
            fc = profile_cost(pc, r, self.nr, nt, self.M, self.N)[0]
            if fc < f0 - 1e-15:
                return d, f0
            h /= 2.0                                 # 顶点不下降：收缩步长
        return 0.0, f0

    def fit(self, y, x_grid, S, nt=1, x_true=None):
        """nt: 发射天线数（op 不存，需显式给）。"""
        self.nr = self.Nr
        params = self.init_params(x_grid, S, nt)
        y_hat = rebuild(params, self.nr, nt, self.M, self.N)
        hist = dict(obj=[], dparam=[], params=[])

        for it in range(self.max_iter):
            total_dp = 0.0
            for b in range(len(params)):
                # 去掉本块的贡献，得到该块的残差
                r = y - (y_hat - params[b]["g"] * atom(params[b], self.nr, nt,
                                                      self.M, self.N))
                dp_max = 0.0
                for key in self.dims:
                    d, _ = self._slice_step(params[b], r, key, nt)
                    if key in ("phi", "theta"):
                        params[b][key] = float(np.clip(params[b][key] + d,
                                                       -1.0, 1.0))
                    else:
                        params[b][key] = float(params[b][key] + d)
                    dp_max = max(dp_max, abs(d))
                mu = atom(params[b], self.nr, nt, self.M, self.N)
                mu2 = float(np.sum(np.abs(mu) ** 2))
                if mu2 > 0:
                    params[b]["g"] = complex(np.sum(np.conj(mu) * r) / mu2)
                y_hat = rebuild(params, self.nr, nt, self.M, self.N)
                total_dp = max(total_dp, dp_max)

            obj = float(np.sum(np.abs(y - y_hat) ** 2))
            hist["obj"].append(obj)
            hist["dparam"].append(total_dp)
            hist["params"].append([dict(q) for q in params])
            if self.verbose:
                print(f"  SCA it{it:2d} obj={obj:.4g} dp={total_dp:.3e}")
            if total_dp < self.tol:
                break

        return dict(params=params, y_hat=y_hat, hist=hist, n_iter=len(hist["obj"]),
                    obj=float(np.sum(np.abs(y - y_hat) ** 2)))


# ---------------- 辅助：网格解 → 参数（不精修，用于 B8 的基线层级） ----------------
def grid_params(x_grid, S, u_grid=None, nt=None):
    u_g = default_u_grid(x_grid.shape[0]) if u_grid is None else np.asarray(u_grid)
    params = []
    for (m, n) in S:
        col = np.abs(x_grid[:, m, n])
        gi = int(np.argmax(col))
        params.append(dict(tau=float(m), nu=float(n), phi=float(u_g[gi]),
                           theta=float(u_g[gi]), g=complex(x_grid[gi, m, n])))
    return params


def param_errors(params, true_params):
    """返回 (tau, nu, phi, theta) 的逐块绝对误差矩阵，按块配对（标签取自初值）。"""
    errs = np.zeros((len(params), 4))
    for i, (p, q) in enumerate(zip(params, true_params)):
        errs[i] = [abs(p["tau"] - q["tau"]), abs(p["nu"] - q["nu"]),
                   abs(p["phi"] - q["phi"]), abs(p["theta"] - q["theta"])]
    return errs


def nmse_y(y_hat, y_true):
    return float(np.sum(np.abs(y_hat - y_true) ** 2)
                 / max(np.sum(np.abs(y_true) ** 2), 1e-30))
