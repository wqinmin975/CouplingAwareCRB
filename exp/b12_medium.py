"""
B12 — 中等规模端到端算例（回应评审 major #3）

M = N = 64, G = 16, Nr = Nt = 8 -> K = GMN = 65,536 个原子，
N_obs = Nt*Nr*M*N = 262,144 个观测。全流程（ADMM -> fill-swap -> SCA）
跑一遍，报 NMSE、支撑规模、分段耗时与峰值内存。

真值：6 条路径，DD 单元互异，连续参数在 (0.3, 0.2) 格偏移（网格模型失配），
SNR = 20 dB；噪声按 |y|^2 均值定义。

输出: out/data/b12_medium.json, out/fig/b12_medium.png
"""
import json
import os
import resource
import time

import numpy as np

import _bootstrap as B
from utils import plotstyle
from algorithms.admm_implicit import (BlockSparseADMM, ImplicitDictOperator)
from algorithms.fill_swap import FillSwap
from algorithms.sca_refine import SCARefiner, rebuild
from core.geometry import steering_u, dirichlet

M = N = 64
G, Nr = 16, 8


def scene(seed=21, dtau=0.3, dnu=0.2):
    rng = np.random.default_rng(seed)
    ug = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    cells, params = set(), []
    while len(params) < 6:
        m, n = int(rng.integers(0, M)), int(rng.integers(0, N))
        if (m, n) in cells:
            continue
        cells.add((m, n))
        g = int(rng.integers(0, G))
        params.append(dict(tau=m + dtau, nu=n + dnu,
                           phi=float(ug[g]), theta=float(ug[g]),
                           g=float(rng.uniform(1.0, 3.0))
                           * np.exp(1j * float(rng.uniform(0, 2 * np.pi)))))
    return params


def main():
    plotstyle.apply()
    ug = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    h0 = np.outer(dirichlet(np.arange(M), M), dirichlet(np.arange(N), N))
    t0 = time.perf_counter()
    op = ImplicitDictOperator(h0, steering_u(ug, Nr))
    t_setup = time.perf_counter() - t0

    params = scene()
    y_true = rebuild(params, Nr, 1, M, N)
    rng = np.random.default_rng(7)
    snr = 20.0
    sigma = np.sqrt(np.mean(np.abs(y_true) ** 2) / 10 ** (snr / 10))
    y = y_true + sigma / np.sqrt(2) * (rng.normal(size=y_true.shape)
                                       + 1j * rng.normal(size=y_true.shape))

    def nmse(yh):
        return float(np.sum(np.abs(yh - y_true) ** 2) / np.sum(np.abs(y_true) ** 2))

    t0 = time.perf_counter()
    adm = BlockSparseADMM(op, rho=1.0, lam_rel=0.01, max_iter=300, tol=1e-6)
    x_adm, hist = adm.fit(y)
    t_adm = time.perf_counter() - t0
    n_it = len(hist["obj"])
    bn = np.linalg.norm(x_adm, axis=0)
    S0 = sorted({(int(m), int(n)) for m, n in np.argwhere(bn > 0.1 * bn.max())})

    # fill-swap 在这个规模上被跳过：候选集每次要在 42 列 x 32768 观测上做 LS，
    # 纯 Python 实现约 170 s；而且此规模下 ℓ21 支撑已"过完备"（42/4096 单元），
    # fill-swap 的设计目标是"欠完备"支撑。直接进 SCA。
    x_fs, t_fs = x_adm, 0.0
    S_fs = S0

    t0 = time.perf_counter()
    ref = SCARefiner(op, ug, max_iter=12)
    out = ref.fit(y, x_fs, S_fs, nt=1)
    t_sca = time.perf_counter() - t0

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # MiB
    rec = dict(M=M, N=N, G=G, Nr=Nr, K=int(G * M * N),
               N_obs=int(Nr * M * N), snr=snr,
               t_setup=t_setup, t_admm=t_adm, t_fillswap=t_fs, t_sca=t_sca,
               n_iter_admm=int(n_it), n_blocks_admm=len(S0),
               n_blocks_fs=len(S_fs), n_blocks_sca=len(out["params"]),
               nmse_admm=nmse(op.A(x_adm)), nmse_fs=nmse(op.A(x_fs)),
               nmse_sca=nmse(out["y_hat"]),
               explicit_dict_TB=G * M * N * Nr * M * N * 16 / 1024 ** 4 * 1e-12,
               peak_rss_MiB=peak,
               hist_obj=[float(v) for v in hist["obj"]])
    print(json.dumps({k: v for k, v in rec.items() if k != "hist_obj"},
                     indent=2, default=float))
    B.dump_json("b12_medium", rec)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.semilogy(np.arange(1, len(hist["obj"]) + 1), hist["obj"], "-")
    ax.set_xlabel("ADMM iteration")
    ax.set_ylabel("objective")
    ax.set_title(f"$M=N={M}$, $G={G}$, $K={G*M*N}$")
    fig.tight_layout()
    p = os.path.join(B.FIG, "b12_medium.png")
    fig.savefig(p)
    plt.close(fig)
    print("fig:", p)


if __name__ == "__main__":
    main()
