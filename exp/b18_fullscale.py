"""
b18_fullscale.py — 全尺寸可运行性（回应第 4 轮 1.6b）

M=N=256, G=16, Nr=8, Nt=1 -> K = GMN = 1,048,576 个原子，
N_obs = Nr*M*N = 524,288 个观测。跑 ADMM -> SCA（fill-swap 的固定支撑最小二乘
在 256^2 规模上需要 O(D|S|G) 内存，故此处跳过并如实报告），给出耗时、目标值、
NMSE 与峰值 RSS；显式字典的字节数只按解析式给出、不实际分配。

真值：6 条路径，DD 单元互异，连续偏移 (0.3, 0.2) cell，SNR = 20 dB。
输出: out/data/b18_fullscale.json
"""
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import _bootstrap as B  # noqa: E402
from algorithms.admm_implicit import (BlockSparseADMM,  # noqa: E402
                                      ImplicitDictOperator,
                                      make_leakage_kernel)
from algorithms.sca_refine import SCARefiner, rebuild  # noqa: E402
from core.geometry import steering_u  # noqa: E402


def run(M, N, G, Nr, P=6, snr=20.0, seed=31, max_iter=120):
    ug = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    rng = np.random.default_rng(seed)
    cells, params = set(), []
    while len(params) < P:
        m, n = int(rng.integers(0, M)), int(rng.integers(0, N))
        if (m, n) in cells:
            continue
        cells.add((m, n))
        g = int(rng.integers(0, G))
        params.append(dict(tau=m + 0.3, nu=n + 0.2, phi=float(ug[g]),
                           theta=float(ug[g]),
                           g=float(rng.uniform(1.0, 3.0))
                           * np.exp(1j * float(rng.uniform(0, 2 * np.pi)))))
    y_true = rebuild(params, Nr, 1, M, N)
    sigma = np.sqrt(np.mean(np.abs(y_true) ** 2) / 10 ** (snr / 10))
    y = y_true + sigma / np.sqrt(2) * (rng.normal(size=y_true.shape)
                                      + 1j * rng.normal(size=y_true.shape))

    op = ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                              steering_u(ug, Nr))
    t0 = time.perf_counter()
    adm = BlockSparseADMM(op, rho=1.0, lam_rel=0.01, max_iter=max_iter, tol=1e-6)
    x, hist = adm.fit(y)
    t_adm = time.perf_counter() - t0
    bn = np.linalg.norm(x, axis=0)
    S = sorted({(int(m), int(n)) for m, n in np.argwhere(bn > 0.1 * bn.max())})

    t0 = time.perf_counter()
    ref = SCARefiner(op, ug, max_iter=8)
    out = ref.fit(y, x, S, nt=1)
    t_sca = time.perf_counter() - t0

    nmse = lambda yh: float(np.sum(np.abs(yh - y_true) ** 2)  # noqa: E731
                            / np.sum(np.abs(y_true) ** 2))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rec = dict(M=M, N=N, G=G, Nr=Nr, K=int(G * M * N), N_obs=int(Nr * M * N),
               snr=snr, t_admm=t_adm, t_sca=t_sca, n_iter=len(hist["obj"]),
               n_blocks_admm=len(S), n_blocks_sca=len(out["params"]),
               nmse_admm=nmse(op.A(x)), nmse_sca=nmse(out["y_hat"]),
               explicit_bytes=float(G * M * N * Nr * M * N * 16),
               explicit_TiB=float(G * M * N * Nr * M * N * 16 / 1024 ** 4),
               peak_rss_MiB=float(peak))
    print(json.dumps(rec, indent=1, default=float))
    return rec


def main():
    recs = [run(128, 128, 16, 8), run(256, 256, 16, 8, max_iter=80)]
    B.dump_json("b18_fullscale", dict(runs=recs))


if __name__ == "__main__":
    main()
