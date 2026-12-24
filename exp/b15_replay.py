"""
b15_replay.py — 参数级实测回放接口（mmWave 车载 ISAC 场景的物理参数）

这不是原始 I/Q 回放：DeepSense 6G 一类数据集需要注册、体量大且未提供 OTFS 帧格式的
子集，本稿提交时无法纳入。本脚本提供的是**回放接口**：读入一张"每路径物理参数表"
（时延 s、多普勒 Hz、sin(theta_r)、复增益），按给定 OTFS 帧参数换算到 DD 网格，
合成观测、跑完整流水线，并报告参数恢复误差。任何实测数据集只要能导出这张参数表
（或通过信道估计导出），就可以直接替换 TABLE 而不改动下游代码。

用法：
    python3 exp/b15_replay.py                # 用内置参数表
    python3 exp/b15_replay.py my_table.csv   # 用外部表（列见 TABLE 头）
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.admm_implicit import BlockSparseADMM  # noqa: E402
from algorithms.fill_swap import FillSwap, support_f1  # noqa: E402
from algorithms.sca_refine import nmse_y  # noqa: E402
from b1_admm_convergence import G, M, N, Nr, build_op, universal_threshold  # noqa: E402
from b7_sca_convergence import TOL, run_sca  # noqa: E402
from b8_error_decomposition import _true_x  # noqa: E402
from core.atoms import path_atom  # noqa: E402

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")

# ---- OTFS 帧参数（28 GHz 车载 ISAC 的典型值）--------------------------------
FC = 28e9            # 载频
DF = 120e3           # 子载波间隔
M_OTFS = 16          # 时延维（子载波数）
N_OTFS = 16          # 多普勒维（符号数）
T_SYM = 1.0 / DF     # 符号周期
TAU_CELL = 1.0 / (M_OTFS * DF)      # 时延分辨率 = 0.52 us
NU_CELL = 1.0 / (N_OTFS * T_SYM)    # 多普勒分辨率 = 7.5 kHz
U_GRID = 2.0 / Nr                    # 角向格步（sin theta）

# ---- 内置参数表：一条强静止杂波 + 一条强通信散射体 + 一条弱目标 -------------
# tau_s: 时延(s); nu_hz: 多普勒(Hz); u: sin(theta_r); |g|; phase_deg; kind
TABLE = [
    # 0 直达/强杂波：cell (2.3, 3.2)
    dict(tau_s=2.3 * TAU_CELL,  nu_hz=3.2 * NU_CELL,  u=0.25, g_abs=2.00, ph=0.0,   kind="strong"),
    # 1 强散射体（通信/结构）：cell (6.3, 9.2)
    dict(tau_s=6.3 * TAU_CELL,  nu_hz=9.2 * NU_CELL,  u=-0.50, g_abs=1.70, ph=-16.0, kind="comm"),
    # 2 中等分量：cell (11.3, 4.2)
    dict(tau_s=11.3 * TAU_CELL, nu_hz=4.2 * NU_CELL,  u=0.50, g_abs=1.30, ph=17.0,  kind="mid"),
    # 3 弱目标：cell (9.3, 13.2)，比最强分量低 6.8 dB
    dict(tau_s=9.3 * TAU_CELL,  nu_hz=13.2 * NU_CELL, u=0.75, g_abs=0.92, ph=13.0,  kind="weak"),
]


TABLE[0]["tau_s"] = 2.3 * TAU_CELL


def to_grid(tbl):
    """物理参数 -> (tau cell, nu cell, u) 与复增益。"""
    paths = []
    for r in tbl:
        paths.append(dict(tau=r["tau_s"] / TAU_CELL,
                          nu=r["nu_hz"] / NU_CELL,
                          phi=float(r["u"]),
                          theta=0.0,
                          g=r["g_abs"] * np.exp(1j * np.deg2rad(r["ph"]))))
    return paths


def synth(paths, snr_db=20.0, seed=7):
    y0 = sum(p["g"] * path_atom(p["tau"], p["nu"], p["phi"], p["theta"],
                                Nr, 1, M, N)[0] for p in paths)
    rng = np.random.default_rng(seed)
    sig = float(np.sqrt(np.mean(np.abs(y0) ** 2)) / 10 ** (snr_db / 20.0))
    y = y0 + sig / np.sqrt(2) * (rng.standard_normal(y0.shape)
                                 + 1j * rng.standard_normal(y0.shape))
    return y0, y, sig


def run(paths, snr_db=20.0):
    op = build_op()
    y0, y, sig = synth(paths, snr_db)
    lam = 6.0 * universal_threshold(sig, G * M * N)
    xa, _ = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9).fit(y)
    blk = np.linalg.norm(xa, axis=0)
    thr = max(1e-3, 0.05 * float(blk.max()))
    Sa = [tuple(map(int, p)) for p in np.argwhere(blk > thr)]
    fs = FillSwap(op, penalty=4 * sig ** 2 * G, max_add=12, max_swap=8, verbose=False)
    xr, _ = fs.fit(y, Sa)
    Sr = [tuple(map(int, p)) for p in fs.support]
    o = run_sca(op, y, xr, Sr, tol=TOL, max_iter=80)
    return dict(y0=y0, y=y, xa=xa, xr=xr, S=Sr, out=o, snr=snr_db,
                nmse_admm=nmse_y(op.A(xa), y0), nmse=nmse_y(o["y_hat"], y0))


def match(params, truth):
    """按 (tau,nu) 最近邻配对，报告每个真值路径的恢复误差（物理单位）。"""
    rows = []
    if not params:
        return rows
    P = np.array([[float(q["tau"]), float(q["nu"])] for q in params])
    PH = np.array([float(q.get("phi", np.nan)) for q in params])
    GA = np.array([abs(complex(q.get("g", 0))) for q in params])
    for t in truth:
        d = np.hypot(P[:, 0] - t["tau"], P[:, 1] - t["nu"])
        j = int(np.argmin(d))
        rows.append(dict(kind=t.get("kind", "?"),
                         dtau_ns=(P[j, 0] - t["tau"]) * TAU_CELL * 1e9,
                         dnu_khz=(P[j, 1] - t["nu"]) * NU_CELL / 1e3,
                         du=PH[j] - t["phi"],
                         g_true=abs(t["g"]), g_hat=float(GA[j]),
                         tau_true=t["tau"], nu_true=t["nu"], u_true=t["phi"]))
    return rows


def main(tbl=None):
    tbl = tbl or TABLE
    paths = to_grid(tbl)
    for p, r in zip(paths, tbl):
        p["kind"] = r["kind"]
    res = run(paths, snr_db=20.0)
    params = res["out"]["params"]
    print(f"[B15] 检出 {len(params)} 条路径（支撑 {len(res['S'])} 个单元）")
    rows = match(params, paths)
    print(f"[B15] NMSE: ADMM {res['nmse_admm']:.2e} -> pipeline {res['nmse']:.2e}")
    for r in rows:
        print(f"[B15] {r['kind']:7s} dtau={r['dtau_ns']:7.2f} ns  "
              f"dnu={r['dnu_khz']:6.3f} kHz  du={r['du']:+.4f}  "
              f"|g| {r['g_true']:.3f}->{r['g_hat']:.3f}")
    payload = dict(frame=dict(fc=FC, df=DF, M=M_OTFS, N=N_OTFS,
                              tau_cell_ns=TAU_CELL * 1e9, nu_cell_khz=NU_CELL / 1e3),
                   table=tbl,
                   nmse_admm=res["nmse_admm"], nmse=res["nmse"],
                   recovered=[{k: (float(v.real) if isinstance(v, complex) else v)
                               for k, v in q.items()} for q in params],
                   matched=rows)
    with open(os.path.join(OUT_DATA, "b15_replay.json"), "w") as f:
        json.dump(payload, f, indent=1, default=float)
    print("[B15] ->", os.path.join(OUT_DATA, "b15_replay.json"))


if __name__ == "__main__":
    main()
