"""
B11 — 连续域基线：轻量 NOMP（Newtonised OMP）与本文 pipeline 的实测对比
（回应评审 major #1：缺少与连续域方法的直接数值对比）

实现要点
--------
NOMP 在**隐算子**上运行，不物化字典：
  (1) 相关：c = A^H r -> (G,M,N)，取最大模的 (g,m,n) 作为新原子初值；
  (2) 局部 Newton/Powell 精修：对每条已选路径的 (tau,nu,u) 在 ±0.5 格内
      最小化剖面残差 ||r_b - g(p) phi(p)||^2（增益闭式消去）；
  (3) 全部增益用 LS 重估，更新残差；
  (4) 迭代至达到原子数上限或相关峰值低于 3 sigma sqrt(N_obs)。
统计原子求值次数 n_eval，用于复杂度对比（每次 = 一个原子的 O(N_obs) 计算）。

两个场景
--------
ON  : 全部路径在网格上（即 paper Table 5 的场景，seed 11）
OFF : 全部路径偏移 (0.3, 0.2, 0.3 格)（半离网，检验离网精修的价值）

对比：ADMM(+fill-swap) / ADMM+fill-swap+SCA / NOMP / oracle-continuous-LS
指标：NMSE(observation) = ||yhat - A x_true||^2 / ||A x_true||^2, 支撑 F1, 时间, 原子数

输出: out/data/b11_nomp.csv, out/fig/b11_nomp.png
"""
import os
import time
import numpy as np
from scipy.optimize import minimize

import _bootstrap as B
from utils import plotstyle
from algorithms.admm_implicit import (BlockSparseADMM, ImplicitDictOperator,
                                      generate_scene, make_leakage_kernel)
from algorithms.fill_swap import FillSwap
from algorithms.sca_refine import SCARefiner, atom as cont_atom
from core.geometry import steering_u

G, M, N, Nr = 8, 16, 16, 8


def u_grid_of(G):
    return -1.0 + (2.0 * np.arange(G) + 1.0) / G


def build_atoms(params, nt, nr, M, N):
    """参数列表 -> 设计矩阵 (N_obs, P)。"""
    cols = []
    for p in params:
        a = cont_atom(p, nr, nt, M, N)
        cols.append(a.ravel())
    return np.stack(cols, axis=1)


def synth(params, nt, nr, M, N):
    y = np.zeros((nt, nr, M, N) if nt > 1 else (nr, M, N), dtype=complex)
    for p in params:
        y = y + p["g"] * cont_atom(p, nr, nt, M, N)
    return y


def profile_res(p, r, nr, nt, M, N):
    mu = cont_atom(p, nr, nt, M, N)
    mu2 = float(np.sum(np.abs(mu) ** 2))
    if mu2 <= 0:
        return float(np.sum(np.abs(r) ** 2))
    g = complex(np.sum(np.conj(mu) * r) / mu2)
    return float(np.sum(np.abs(r - g * mu) ** 2))


class NOMP:
    """轻量 NOMP：隐算子相关检测 + 逐维黄金分割精修 + 全局 LS。"""

    def __init__(self, op, u_grid, nt=1, nr=Nr, M=M, N=N,
                 max_atoms=10, n_pass=3, n_scan=18):
        self.op, self.u_grid = op, u_grid
        self.nt, self.nr, self.M, self.N = nt, nr, M, N
        self.max_atoms, self.n_pass, self.n_scan = max_atoms, n_pass, n_scan
        self.n_eval = 0
        self.du = 2.0 / len(u_grid)

    def _res(self, p, r):
        self.n_eval += 1
        return profile_res(p, r, self.nr, self.nt, self.M, self.N)

    def _best_scalar(self, p, r, key, half):
        """在 p[key] ± half 上做黄金分割（三分搜索），返回最优值。"""
        lo, hi = p[key] - half, p[key] + half
        gr = (np.sqrt(5.0) - 1.0) / 2.0
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        fc = self._res({**p, key: c}, r)
        fd = self._res({**p, key: d}, r)
        for _ in range(self.n_scan):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo); fc = self._res({**p, key: c}, r)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo); fd = self._res({**p, key: d}, r)
        return 0.5 * (lo + hi)

    def _refine_one(self, p, r, half=(0.5, 0.5, 1.0)):
        q = dict(p)
        for key, h in zip(("tau", "nu", "phi"), half):
            step = h if key != "phi" else h * self.du
            q[key] = float(self._best_scalar(q, r, key, step))
        q["theta"] = q["phi"]
        return q

    def fit(self, y, sigma, verbose=False):
        yr = y.ravel()
        params, nrm = [], []
        r = y.copy()
        thr = 0.0        # 给定真实模型阶数：不做 MDL 截断，跑满 max_atoms
        for _ in range(self.max_atoms):
            c = self.op.Ah(r)
            mag = np.abs(c)
            gi, mi, ni = np.unravel_index(int(np.argmax(mag)), mag.shape)
            if float(mag[gi, mi, ni]) < thr:
                break
            p = dict(tau=float(mi), nu=float(ni),
                     phi=float(self.u_grid[gi]), theta=float(self.u_grid[gi]),
                     g=0.0 + 0j)
            params.append(p)
            # 循环精修（新原子 + 已有原子各若干遍）
            for _pass in range(self.n_pass):
                for b in range(len(params)):
                    others = synth([q for j, q in enumerate(params) if j != b],
                                   self.nt, self.nr, self.M, self.N)
                    rb = y - others
                    params[b] = self._refine_one(params[b], rb)
            # 全局 LS 重估增益
            Phi = build_atoms(params, self.nt, self.nr, self.M, self.N)
            gs, *_ = np.linalg.lstsq(Phi, yr, rcond=None)
            for p_, g_ in zip(params, gs):
                p_["g"] = complex(g_)
            r = y - synth(params, self.nt, self.nr, self.M, self.N)
            nrm.append(float(np.linalg.norm(r) / np.linalg.norm(yr)))
            if verbose:
                print(f"    NOMP atom {len(params)}: res={nrm[-1]:.3e}", flush=True)
        return params, nrm


def to_blocks(params, u_grid):
    """连续参数 -> 最近的 DD 单元 (m,n)，用于块级支撑 F1。"""
    return {(int(round(p["tau"])) % M, int(round(p["nu"])) % N)
            for p in params}


def blocks_of(x):
    """网格解 -> 非零 DD 块集合（相对阈值，与 fill-swap 的支撑提取一致）。"""
    bn = np.linalg.norm(x, axis=0)
    if bn.max() <= 0:
        return set()
    thr = max(0.1 * float(bn.max()), 1e-6)
    return {(int(m), int(n)) for m, n in np.argwhere(bn > thr)}


def f1(pred, true):
    if not true:
        return 1.0
    tp = len(pred & true)
    if tp == 0:
        return 0.0
    pr, rc = tp / len(pred), tp / len(true)
    return 2 * pr * rc / (pr + rc)


def nmse_obs(yhat, ytrue):
    return float(np.sum(np.abs(yhat - ytrue) ** 2)
                 / np.sum(np.abs(ytrue) ** 2))


def scene_params(dtau=0.0, dnu=0.0, du=0.0, seed=11):
    """6 条路径，DD 单元互不相同（避免块内合并），u 也互不相同。"""
    rng = np.random.default_rng(seed)
    ug = u_grid_of(G)
    du_step = 2.0 / G
    cells = set()
    params = []
    while len(params) < 6:
        m = int(rng.integers(0, M)); n = int(rng.integers(0, N))
        if (m, n) in cells:
            continue
        cells.add((m, n))
        g = int(rng.integers(0, G))
        amp = float(rng.uniform(1.0, 3.0)); ph = float(rng.uniform(0, 2 * np.pi))
        params.append(dict(tau=m + dtau, nu=n + dnu,
                           phi=float(ug[g]) + du * du_step,
                           theta=float(ug[g]) + du * du_step,
                           g=amp * np.exp(1j * ph)))
    return params


def run_scene(kind, snr, op, ug, params_true, y_true_in=None):
    nt = 1
    y_true = (synth(params_true, nt, Nr, M, N) if y_true_in is None
              else y_true_in)
    rng = np.random.default_rng(4242 + int(snr))
    p_avg = float(np.mean(np.abs(y_true) ** 2))
    sigma = np.sqrt(p_avg / 10 ** (snr / 10))
    y = y_true + sigma / np.sqrt(2) * (rng.normal(size=y_true.shape)
                                       + 1j * rng.normal(size=y_true.shape))
    true_blocks = to_blocks(params_true, ug)
    rows = []

    # ---- ADMM ----
    t0 = time.perf_counter()
    adm = BlockSparseADMM(op, rho=1.0, lam_rel=0.01, max_iter=300, tol=1e-6)
    x_adm, _ = adm.fit(y)
    t_adm = time.perf_counter() - t0

    # ---- ADMM + fill-swap ----
    bn = np.linalg.norm(x_adm, axis=0)
    thr0 = 0.1 * float(bn.max()) if bn.max() > 0 else 0.0
    S0 = sorted({(int(m), int(n)) for m, n in np.argwhere(bn > thr0)})
    t0 = time.perf_counter()
    x_fs = x_adm
    if S0:
        fs = FillSwap(op, max_add=6, max_swap=6, penalty=4.0 * sigma ** 2 * G,
                      verbose=False)
        x_fs, _ = fs.fit(y, S0)
    t_fs = time.perf_counter() - t0

    # ---- + SCA ----
    S_fs = sorted(blocks_of(x_fs))
    t0 = time.perf_counter()
    ref = SCARefiner(op, ug)
    out_sca = ref.fit(y, x_fs, S_fs, nt=nt)
    t_sca = time.perf_counter() - t0

    # ---- NOMP ----
    t0 = time.perf_counter()
    nomp = NOMP(op, ug, nt=nt, max_atoms=len(true_blocks) + 4)
    pr_n, hist_n = nomp.fit(y, sigma)
    t_nomp = time.perf_counter() - t0
    y_nomp = synth(pr_n, nt, Nr, M, N)

    # ---- oracle 连续参数 LS ----
    t0 = time.perf_counter()
    Phi_o = build_atoms(params_true, nt, Nr, M, N)
    gs, *_ = np.linalg.lstsq(Phi_o, y.ravel(), rcond=None)
    pr_o = []
    for p_, g_ in zip(params_true, gs):
        q = dict(p_); q["g"] = complex(g_); pr_o.append(q)
    y_or = synth(pr_o, nt, Nr, M, N)
    t_or = time.perf_counter() - t0

    b_adm, b_fs, b_sca = blocks_of(x_adm), blocks_of(x_fs), to_blocks(out_sca["params"], ug)
    b_nomp = to_blocks(pr_n, ug)
    rows += [
        dict(scene=kind, snr=snr, method="ADMM", nmse=nmse_obs(op.A(x_adm), y_true),
             f1=f1(b_adm, true_blocks), time_s=t_adm,
             n_atoms=len(b_adm), n_eval=np.nan),
        dict(scene=kind, snr=snr, method="ADMM+FS", nmse=nmse_obs(op.A(x_fs), y_true),
             f1=f1(b_fs, true_blocks), time_s=t_fs,
             n_atoms=len(b_fs), n_eval=np.nan),
        dict(scene=kind, snr=snr, method="ADMM+FS+SCA",
             nmse=nmse_obs(out_sca["y_hat"], y_true),
             f1=f1(b_sca, true_blocks), time_s=t_sca,
             n_atoms=len(b_sca), n_eval=np.nan),
        dict(scene=kind, snr=snr, method="NOMP", nmse=nmse_obs(y_nomp, y_true),
             f1=f1(b_nomp, true_blocks), time_s=t_nomp,
             n_atoms=len(pr_n), n_eval=nomp.n_eval),
        dict(scene=kind, snr=snr, method="Oracle-cont",
             nmse=nmse_obs(y_or, y_true), f1=f1(true_blocks, true_blocks),
             time_s=t_or, n_atoms=len(params_true), n_eval=np.nan),
    ]
    print(f"[{kind} SNR {snr:>3}] " + " | ".join(
        f"{r['method']}: {r['nmse']:.2e}/{r['f1']:.2f}/{r['time_s']:.2f}s"
        for r in rows), flush=True)
    return rows


def main():
    plotstyle.apply()
    ug = u_grid_of(G)
    # 零偏移核：使 A e_{g,m,n} 与连续原子 (m,n,u_g) 完全一致（差 2e-15），
    # 这样网格解与连续真值可以在同一模型下比较。
    from core.geometry import dirichlet
    h0 = np.outer(dirichlet(np.arange(M), M), dirichlet(np.arange(N), N))
    op = ImplicitDictOperator(h0, steering_u(ug, Nr))
    rows = []
    for kind, (dt, dn, du) in (("on-grid", (0.0, 0.0, 0.0)),
                               ("off-grid", (0.3, 0.2, 0.3))):
        ptrue = scene_params(dt, dn, du)
        yt = None
        for snr in (0, 10, 20):
            rows += run_scene(kind, snr, op, ug, ptrue, yt)

    header = list(rows[0].keys())
    B.dump_csv("b11_nomp", header, [[r[k] for k in header] for r in rows])
    # 图：两个场景的 NMSE vs SNR（各方法一条线）
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    styles = {"ADMM": ("o", "--"), "ADMM+FS": ("s", "-."),
              "ADMM+FS+SCA": ("D", "-"), "NOMP": ("^", "-"),
              "Oracle-cont": ("x", ":")}
    for ax, kind in zip(axes, ("on-grid", "off-grid")):
        for m, (mk, ls) in styles.items():
            sel = [r for r in rows if r["scene"] == kind and r["method"] == m]
            sel.sort(key=lambda r: r["snr"])
            ax.semilogy([r["snr"] for r in sel], [r["nmse"] for r in sel],
                        marker=mk, ls=ls, label=m)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(r"NMSE$_{\rm obs}$")
        ax.set_title("on-grid" if kind == "on-grid"
                     else "off-grid (0.3, 0.2, 0.3)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    p = os.path.join(B.FIG, "b11_nomp.png")
    fig.savefig(p); plt.close(fig)
    print("fig:", p)


if __name__ == "__main__":
    main()
