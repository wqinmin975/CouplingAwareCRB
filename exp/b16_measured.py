"""
b16_measured.py — 实测数据回放：一条命令把实测多径表灌进估计器

用 法：
    python3 exp/b16_measured.py                       # 跑内置 mock（合成 PDP，仅验证通路）
    python3 exp/b16_measured.py path/to/scenario.mat  # 跑真实 DeepSense 风格 .mat
    python3 exp/b16_measured.py path/to/paths.csv     # 跑物理单位参数表

输出：out/data/b16_measured.json（来源标注 mock / 实测文件路径，绝不混用措辞）
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.admm_implicit import BlockSparseADMM  # noqa: E402
from algorithms.fill_swap import FillSwap  # noqa: E402
from algorithms.sca_refine import nmse_y  # noqa: E402
from b1_admm_convergence import G, M, N, Nr, build_op, universal_threshold  # noqa: E402
from b7_sca_convergence import TOL, run_sca  # noqa: E402
from core.atoms import path_atom  # noqa: E402
from core.measured import load_deepsense_mat, load_param_csv, make_mock_mat  # noqa: E402

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")
OUT_FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "fig")


def synth(paths, snr_db=20.0, seed=5):
    y0 = sum(p["g"] * path_atom(p["tau"], p["nu"], p["phi"], p["theta"],
                                Nr, 1, M, N)[0] for p in paths)
    rng = np.random.default_rng(seed)
    sig = float(np.sqrt(np.mean(np.abs(y0) ** 2)) / 10 ** (snr_db / 20.0))
    y = y0 + sig / np.sqrt(2) * (rng.standard_normal(y0.shape)
                                 + 1j * rng.standard_normal(y0.shape))
    return y0, y, sig


def run(paths, snr_db=20.0):
    """实测参数 -> 观测 -> ADMM -> fill--swap -> SCA。

    真实 I/Q 到手时，把 y 换成实测观测、跳过 synth 即可；其余不动。
    """
    op = build_op()
    y0, y, sig = synth(paths, snr_db)
    lam = 6.0 * universal_threshold(sig, G * M * N)
    xa, _ = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9).fit(y)
    blk = np.linalg.norm(xa, axis=0)
    thr = max(1e-3, 0.05 * float(blk.max()))
    Sa = [tuple(map(int, q)) for q in np.argwhere(blk > thr)]
    fs = FillSwap(op, penalty=4 * sig ** 2 * G, max_add=12, max_swap=8, verbose=False)
    xr, _ = fs.fit(y, Sa)
    Sr = [tuple(map(int, q)) for q in fs.support]
    o = run_sca(op, y, xr, Sr, tol=TOL, max_iter=80)
    return dict(nmse_admm=nmse_y(op.A(xa), y0), nmse=nmse_y(o["y_hat"], y0),
                n_support=len(Sr), params=o["params"], S=Sr)


def main(arg=None):
    if arg and arg.endswith(".mat"):
        paths, meta = load_deepsense_mat(arg)
    elif arg and arg.endswith(".csv"):
        paths, meta = load_param_csv(arg)
    else:
        os.makedirs(OUT_DATA, exist_ok=True)
        mock = os.path.join(OUT_DATA, "b16_mock_deepsense.mat")
        peaks = make_mock_mat(mock)
        paths, meta = load_deepsense_mat(mock)
        meta["note"] = "MOCK: 合成 PDP，仅验证接入层，不是实测数据"
        meta["peak_index"] = [int(i) for i in peaks]
        meta["source"] = "mock"

    print(f"[B16] 来源: {meta.get('note', meta['source'])}; 路径数 {len(paths)}")
    res = run(paths)
    print(f"[B16] NMSE: ADMM {res['nmse_admm']:.2e} -> 全链 {res['nmse']:.2e}; "
          f"支撑 {res['n_support']} 个单元")
    cells = {(int(round(p["tau"])), int(round(p["nu"]))) for p in paths}
    print(f"[B16] 输入 {len(paths)} 条路径落在 {len(cells)} 个 DD 单元 -> "
          f"{'可分辨' if len(cells) == len(paths) else '部分塌缩到同一单元'}")
    for p in paths:
        print(f"       tau={p['tau']:6.3f} cell  nu={p['nu']:6.3f}  "
              f"u={p['phi']:+.3f}  |g|={abs(p['g']):.4f}")
    payload = dict(meta=meta, distinct_cells=len(cells), nmse_admm=res["nmse_admm"], nmse=res["nmse"],
                   n_support=res["n_support"],
                   truth=[{k: (float(v.real) if isinstance(v, complex) else v)
                           for k, v in p.items()} for p in paths],
                   recovered=[{k: (float(v.real) if isinstance(v, complex) else v)
                               for k, v in p.items()} for p in res["params"]])
    os.makedirs(OUT_DATA, exist_ok=True)
    out = os.path.join(OUT_DATA, "b16_measured.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=1, default=float)
    print("[B16] ->", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
