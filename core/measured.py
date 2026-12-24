"""
measured.py — 实测数据接入层

论文的估计器只吃一张"每路径参数表"：
    tau [DD cell], nu [DD cell], phi [sin(theta_r)], g [complex]
本模块把两种实测来源转成这张表，下游（ADMM / fill--swap / SCA）完全不变：

  1) 通用 CSV：一行一条路径，列为 tau_s, nu_hz, u, g_abs, phase_deg（物理单位）。
  2) DeepSense-6G 风格的 .mat：从 scenario 的 struct 里找功率时延谱（PDP）或 CIR，
     峰检测出 N 条路径，时延轴按给定带宽换算，角度按 SSB 波束码本换算。
     字段名在不同 scenario 里不一致，因此这里做的是"按名字猜 + 明确的失败信息"，
     猜不到就抛异常而不是静默返回空表。

物理单位的换算需要帧参数（载频、子载波间隔、M、N），默认取论文附录 A 的
28 GHz / 120 kHz / 16 / 16；换帧只改这几个常数。
"""

import csv
import os

import numpy as np

# ---- 默认帧参数（与 exp/b15_replay.py 一致）--------------------------------
FC = 28e9
DF = 120e3
M_OTFS = 16
N_OTFS = 16
TAU_CELL = 1.0 / (M_OTFS * DF)      # 0.52 us
NU_CELL = 1.0 / (N_OTFS * (1.0 / DF))  # 7.5 kHz

_PDP_KEYS = ("pdp", "powerdelayprofile", "power_delay_profile", "powerdelay",
             "cir", "channelimpulseresponse", "h_est", "hest")


def _to_cells(tau_s, nu_hz, u, g):
    return dict(tau=tau_s / TAU_CELL, nu=nu_hz / NU_CELL, phi=float(u),
                theta=0.0, g=complex(g))


def load_param_csv(path):
    """物理单位参数表 -> 网格单位参数表。"""
    paths, rows = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = float(r.get("tau_s", r.get("tau", 0.0)))
            n = float(r.get("nu_hz", r.get("nu", 0.0)))
            u = float(r.get("u", r.get("phi", 0.0)))
            ga = float(r.get("g_abs", r.get("gain", 1.0)))
            ph = float(r.get("phase_deg", r.get("phase", 0.0)))
            g = ga * np.exp(1j * np.deg2rad(ph))
            p = _to_cells(t, n, u, g)
            p["kind"] = r.get("kind", "path")
            paths.append(p)
            rows.append(dict(r))
    return paths, dict(source=os.path.abspath(path), n=len(paths))


def _walk(obj, prefix=""):
    """遍历 loadmat 出来的嵌套 dict/object array，产出 (名字, 数组)。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("__"):
                continue
            yield from _walk(v, f"{prefix}{k}.")
    elif isinstance(obj, np.ndarray):
        if obj.dtype.names:                      # MATLAB struct -> 记录数组
            for k in obj.dtype.names:
                yield from _walk(obj[k], f"{prefix}{k}.")
        elif obj.dtype == object:
            for i, v in enumerate(obj.ravel()):
                yield from _walk(v, f"{prefix}{i}.")
        elif obj.dtype.kind in "fc" and obj.size > 1:
            yield prefix.rstrip("."), obj
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{prefix}{i}.")
    elif hasattr(obj, "_fieldnames"):
        for k in obj._fieldnames:
            yield from _walk(getattr(obj, k), f"{prefix}{k}.")


def load_deepsense_mat(path, frame=0, num_paths=4, bandwidth_hz=4e9,
                       beam_angles=None, power_floor_db=-45.0):
    """DeepSense-6G 风格 .mat -> 参数表。

    bandwidth_hz: 时延轴换算用的带宽（DeepSense 的 mmWave 波形带宽；
                  未知时按 4 GHz 假设并在 meta 里标注 assumed=True）。
    beam_angles:  SSB 码本的角度表（sin(theta) 或弧度由调用方决定，按 sin 处理）。
                  为 None 时角度记为 0 并在 meta 里标注 angle_unknown=True。
    """
    from scipy.io import loadmat
    mat = loadmat(path, squeeze_me=True, struct_as_record=True)
    cand, all_names = None, []
    for name, arr in _walk(mat):
        all_names.append((name, arr.shape))
        low = name.lower()
        if cand is None and any(k in low for k in _PDP_KEYS):
            cand = (name, arr)
    if cand is None:
        raise KeyError(f"{path}: 未找到 PDP/CIR 字段；可用的复数数组: {all_names[:12]}")
    name, arr = cand
    a = np.asarray(arr)
    if a.ndim > 1:
        a = a.reshape(-1)[: a.shape[-1]] if a.shape[-1] > 1 else a.ravel()
        a = np.atleast_1d(a)
    prof = np.abs(np.squeeze(a)).astype(float).ravel()

    # 峰检测：取最强的 num_paths 个局域峰（互相至少间隔 1 个采样）
    order = np.argsort(prof)[::-1]
    picks = []
    for idx in order:
        if prof[idx] <= 0:
            break
        if all(abs(idx - j) > 1 for j in picks):
            picks.append(int(idx))
        if len(picks) == num_paths:
            break
    picks.sort()
    pk = prof[picks]
    keep = pk / pk.max() > 10 ** (power_floor_db / 20.0)

    dt = 1.0 / bandwidth_hz
    paths, rows = [], []
    for i, keep_it in zip(picks, keep):
        if not keep_it:
            continue
        u = 0.0
        if beam_angles is not None:
            u = float(np.asarray(beam_angles).ravel()[min(i, len(beam_angles) - 1)])
        g = np.sqrt(prof[i]) * np.exp(-1j * 2 * np.pi * 0.0)
        p = _to_cells(i * dt, 0.0, u, g)
        p["kind"] = "measured"
        paths.append(p)
        rows.append(dict(index=int(i), delay_ns=i * dt * 1e9,
                         power_dB=20 * np.log10(max(prof[i], 1e-30)), u=u))
    meta = dict(source=os.path.abspath(path), field=name, frame=frame,
                bandwidth_hz=bandwidth_hz, assumed_bandwidth=bandwidth_hz == 4e9,
                angle_unknown=beam_angles is None, n=len(paths))
    return paths, meta


def make_mock_mat(path, num_paths=4, seed=3):
    """生成一个 DeepSense 风格的 .mat（**合成**，只用于验证接入层能跑通）。

    结构与真实文件同形：deepSenseOutput.unit1.powerDelayProfile 为一行实数 PDP，
    另有一个无用的复数矩阵，用来检验字段搜索不会误抓。
    """
    from scipy import io
    rng = np.random.default_rng(seed)
    n = 256
    idx = rng.choice(np.arange(20, n - 20), num_paths, replace=False)
    pdp = np.zeros(n)
    for k, i in enumerate(idx):
        pdp[i] = 1.0 / (2.0 ** k)
    h = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    io.savemat(path, {"deepSenseOutput": {"unit1": {
        "powerDelayProfile": pdp[None, :], "mmWaveChannel": h,
        "gps": np.array([32.0, -110.0])}}})
    return idx
