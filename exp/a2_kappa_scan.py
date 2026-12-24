"""
A2/A3/A4 — 耦合因子 kappa 扫描（方案 §一 A2/A3/A4）

产出：
  (1) kappa vs 角间隔，时延错开 5 档，**两条参数集曲线**：
        实线 = 六参数模型（tau,nu,phi,theta + 增益，Nt=8）
        虚线 = 估计器口径（tau,nu,u_r + 增益，Nt=1）——第 4 节估计器真正估的量
  (2) 角度重合时时延/多普勒错开下的饱和行为（同样两条）
  (3) 功率差 x 角间隔 耦合相图（六参数）
输出：out/data/a2_*.csv/json，out/fig/a2_*.png

注意：kappa 依赖"待估参数集"与 Nt，两者都必须在图注中声明。
"""

import numpy as np

import _bootstrap as B
from core.fim import coupling_factor, coupling_factor_keys, two_path_config

M, N, nt, nr = 32, 8, 8, 8
DTHETA_GRID = 2.0 / nr          # sin(theta) 网格步长（导向矢量正交间隔）
DTAU_GRID = 1.0                 # 时延网格 = 1 个 DD 单元
PHASE_BAND = []                 # 相位包络（由 phase_band() 填充）
KEYS_FIVE = ("tau", "nu", "phi")


def kappa_at(dphi, dtau=0.0, dnu=0.0, dG_dB=20.0):
    """返回 (六参数 kappa dict, 五参数 kappa dict, diag)。

    六参数：Nt=8，含发射方向 u_t；五参数：Nt=1，即估计器配置（只有 u_r）。
    """
    paths = two_path_config(dphi=dphi, dtau=dtau, dnu=dnu, dG_dB=dG_dB)
    k6, diag = coupling_factor(paths, nr, nt, M, N)
    k5, d5 = coupling_factor_keys(paths, nr, 1, M, N, keys=KEYS_FIVE)
    diag.update(d5)
    return k6, k5, diag


def _max(k):
    return max(k.values()) if k else float("inf")


def scan_angle_vs_delay():
    phis = np.linspace(0, 2 * DTHETA_GRID, 33)
    delays = [0.0, 0.25, 0.5, 1.0, 2.0]
    rows, curves6, curves5 = [], {}, {}
    for dtau in delays:
        v6s, v5s = [], []
        for dphi in phis:
            k6, k5, diag = kappa_at(dphi, dtau=dtau)
            s6 = diag.get("singular", False) or not np.isfinite(_max(k6))
            m6 = float("inf") if s6 else _max(k6)
            m5 = _max(k5)
            v6s.append(m6); v5s.append(m5)
            rows.append([dphi / DTHETA_GRID, dtau, m6, m5,
                         k6.get("tau", np.nan), k6.get("phi", np.nan),
                         k5.get("tau", np.nan), k5.get("phi", np.nan)])
        curves6[dtau] = v6s
        curves5[dtau] = v5s
    B.dump_csv("a2_kappa_vs_angle",
               ["dphi_in_grid", "dtau_in_grid", "kappa_max_six", "kappa_max_five",
                "kappa_tau_six", "kappa_phi_six", "kappa_tau_five", "kappa_phi_five"],
               rows)
    return phis / DTHETA_GRID, curves6, curves5


def phase_band(dphis=None, delays=(0.0, 0.25), n_psi=9):
    """相对相位 psi = arg(g1)-arg(g2) 对 kappa 的影响（min/max 包络）。

    解耦 CRB 与相位无关（单路径、增益被 profile 掉），联合 CRB 却依赖相位：
    两条路径的干涉图样随 psi 变化，弱路径可分辨性随之变化。因此 kappa 是
    "几何 + 相对相位"的量，相位不是小效应（实测同一几何可差一个量级）。
    """
    if dphis is None:
        dphis = np.linspace(0, 2 * DTHETA_GRID, 25)[1:]
    psis = np.linspace(0, 2 * np.pi, n_psi, endpoint=False)
    rows = []
    for dtau in delays:
        for dphi in dphis:
            v6, v5 = [], []
            for psi in psis:
                paths = two_path_config(dphi=dphi, dtau=dtau, dG_dB=20.0)
                paths[1]["g"] = np.exp(1j * psi)
                k6, d6 = coupling_factor(paths, nr, nt, M, N)
                k5, _ = coupling_factor_keys(paths, nr, 1, M, N, keys=KEYS_FIVE)
                if not d6.get("singular", False):
                    v6.append(_max(k6)); v5.append(_max(k5))
            if not v6:
                rows.append([dphi / DTHETA_GRID, dtau] + [np.inf] * 4)
                continue
            rows.append([dphi / DTHETA_GRID, dtau,
                         min(v6), max(v6), min(v5), max(v5)])
    B.dump_csv("a5_phase_band",
               ["dphi_in_grid", "dtau_in_grid", "kmax_six_min", "kmax_six_max",
                "kmax_five_min", "kmax_five_max"], rows)
    return rows


def scan_saturation():
    """角度固定重合：kappa 只随时延/多普勒错开变化（两种参数集都给）。"""
    offsets = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 4.0]
    rows = []
    for off in offsets:
        k6t, k5t, d1 = kappa_at(0.0, dtau=off, dG_dB=20.0)
        k6n, k5n, _ = kappa_at(0.0, dnu=off, dG_dB=20.0)
        rows.append([20.0, off, _max(k6t), _max(k6n), _max(k5t), _max(k5n),
                     d1.get("cond_joint", np.nan)])
    B.dump_csv("a3_kappa_saturation",
               ["dG_dB", "offset_in_grid", "kmax_tau_six", "kmax_nu_six",
                "kmax_tau_five", "kmax_nu_five", "cond"], rows)
    return rows


def scan_scale_invariance():
    """kappa 只由几何决定，对功率比尺度不变（交换强弱也不变）。"""
    dGs = [-10, -5, 0, 5, 10, 20, 30, 40]
    geo = dict(dphi=0.12 * DTHETA_GRID, dtau=0.6, dnu=0.0)
    rows = []
    for dG in dGs:
        k6, _, _ = kappa_at(geo["dphi"], dtau=geo["dtau"], dnu=geo["dnu"],
                            dG_dB=max(dG, 0.0))
        k = _max(k6)
        if dG < 0:
            paths = two_path_config(dphi=geo["dphi"], dtau=geo["dtau"],
                                    dnu=geo["dnu"], dG_dB=-dG)
            paths[0], paths[1] = paths[1], paths[0]
            kk, _ = coupling_factor(paths, nr, nt, M, N)
            k = _max(kk)
        rows.append([dG, float(k)])
    B.dump_csv("a3_scale_invariance", ["dG_dB", "kappa_max"], rows)
    return rows


def scan_phase_diagram():
    """耦合相图：横轴角间隔，纵轴时延间隔（两种参数集都存）。"""
    dts = np.linspace(0, 4, 33)
    rel = np.linspace(0, 2, 33)
    Z = np.zeros((len(dts), len(rel)))
    Z5 = np.zeros((len(dts), len(rel)))
    for i, dt in enumerate(dts):
        for j, r in enumerate(rel):
            k6, k5, _ = kappa_at(r * DTHETA_GRID, dtau=dt, dG_dB=20.0)
            v6, v5 = _max(k6), _max(k5)
            Z[i, j] = min(v6, 1e3) if np.isfinite(v6) else 1e3
            Z5[i, j] = min(v5, 1e3) if np.isfinite(v5) else 1e3
    np.savez(B.DATA + "/a4_phase_diagram.npz", dtau_grid=dts, rel=rel,
             kappa_six=Z, kappa_five=Z5)

    table = []
    for dt in (0.0, 0.3, 1.0, 2.0):
        row = [float(dt), None, None]
        for r in np.linspace(0, 2, 201):
            k6, k5, _ = kappa_at(r * DTHETA_GRID, dtau=dt, dG_dB=20.0)
            if row[1] is None and np.isfinite(_max(k6)) and _max(k6) < 1.1:
                row[1] = float(r)
            if row[2] is None and np.isfinite(_max(k5)) and _max(k5) < 1.1:
                row[2] = float(r)
            if row[1] is not None and row[2] is not None:
                break
        table.append(row)
    B.dump_json("a4_safe_threshold", table)
    return dts, rel, Z, Z5


def plot_all(angle_x, curves6, curves5, sat_rows, dts, rel, Z):
    try:
        from utils.plotstyle import apply, savefig
        import matplotlib.pyplot as plt
        apply()

        # (1) kappa vs 角间隔：实线六参数、虚线估计器口径
        fig, ax = plt.subplots(figsize=(3.5, 2.7))
        for dtau in curves6:
            # 头条曲线 = 估计器实际估的参数集 (tau,nu,u_r)，画成实线
            ax.semilogy(angle_x, np.asarray(curves5[dtau], float), "-",
                        marker=".", ms=3,
                        label=f"$\\Delta\\tau$={dtau:g} cell")
            ax.semilogy(angle_x, np.asarray(curves6[dtau], float), "--",
                        lw=0.9, color=ax.lines[-1].get_color())
        ax.set_xlabel(r"angular sep. $\Delta u/\Delta u_{\rm grid}$  ($u=\sin\theta$)")
        ax.set_ylabel(r"coupling factor  $\kappa_{\max}$")
        ax.set_xlim(0, 2); ax.set_ylim(1, 3e4)
        if PHASE_BAND:
            for dtau, col in (("0.0", ax.lines[0].get_color()),
                              ("0.25", ax.lines[2].get_color())):
                b = [r for r in PHASE_BAND if f"{r[1]:g}" == dtau]
                if not b:
                    continue
                ax.fill_between([r[0] for r in b],
                                [min(r[4], 3e4) for r in b],
                                [min(r[5], 3e4) for r in b],
                                color=col, alpha=0.15, lw=0)
        ax.axhline(1.1, color="0.4", ls=":", lw=0.8)
        ax.legend(loc="upper right", fontsize=6)
        ax.set_title("solid: $(\\tau,\\nu,u_r)$ (estimator), dashed: six-parameter", fontsize=7)
        savefig(fig, B.FIG + "/a2_kappa_vs_angle.png")

        # (2) 饱和/非单调行为
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        xs = [s[1] for s in sat_rows]
        ax.semilogy(xs, [min(s[2], 1e3) if np.isfinite(s[2]) else 1e3 for s in sat_rows],
                    "o-", label="delay, six")
        ax.semilogy(xs, [min(s[3], 1e3) if np.isfinite(s[3]) else 1e3 for s in sat_rows],
                    "s-", label="Doppler, six")
        ax.semilogy(xs, [min(s[4], 1e3) if np.isfinite(s[4]) else 1e3 for s in sat_rows],
                    "o--", lw=0.9, label="delay, five")
        ax.semilogy(xs, [min(s[5], 1e3) if np.isfinite(s[5]) else 1e3 for s in sat_rows],
                    "s--", lw=0.9, label="Doppler, five")
        ax.axhline(1.1, color="r", ls=":", lw=0.8)
        ax.set_xlabel("offset [DD grid] (angle co-located)")
        ax.set_ylabel(r"$\kappa$")
        ax.legend(loc="upper right", fontsize=6)
        savefig(fig, B.FIG + "/a3_kappa_saturation.png")

        # (3) 相图
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        im = ax.pcolormesh(rel, dts, np.log10(Z), shading="auto", cmap="viridis")
        cs = ax.contour(rel, dts, Z, levels=[1.1, 2, 10],
                        colors="w", linewidths=0.8)
        ax.clabel(cs, fmt={1.1: "1.1", 2: "2", 10: "10"}, fontsize=7)
        ax.set_xlabel(r"angular sep. $\Delta u/\Delta u_{\rm grid}$")
        ax.set_ylabel(r"delay sep. $\Delta\tau/\Delta\tau_{\rm grid}$")
        fig.colorbar(im, ax=ax, label=r"$\log_{10}\kappa$")
        savefig(fig, B.FIG + "/a4_phase_diagram.png")
        print("[A2] 三张图已输出到 out/fig/")
    except Exception as e:
        print(f"[A2] 绘图跳过：{e}")


def main():
    print("[A2] 扫描 kappa vs 角间隔（5 档时延错开，两种参数集）...")
    ax, curves6, curves5 = scan_angle_vs_delay()
    for name, curves in (("six", curves6), ("five", curves5)):
        thr = next((x for x, v in zip(ax, curves[0.0])
                    if np.isfinite(v) and v < 1.1), None)
        print(f"[A2] {name}: dphi=0 -> inf; kappa_max<1.1 at "
              f"{'n/a' if thr is None else f'{thr:.2f} grid steps'}")

    print("[A2] 扫描角度重合下时延/多普勒错开行为...")
    sat = scan_saturation()
    for r in sat:
        print(f"     off={r[1]:4.1f}cell  six(tau,nu)=({r[2]:8.2f},{r[3]:8.2f})"
              f"  five(tau,nu)=({r[4]:8.2f},{r[5]:8.2f})")

    print("[A2] 检验 kappa 对功率比的尺度不变性...")
    for dG, k in scan_scale_invariance():
        print(f"     dG={dG:4d} dB -> kappa={k:.4f}")

    print("[A2] 相对相位包络（几何固定、只改 arg(g1)-arg(g2)）...")
    global PHASE_BAND
    PHASE_BAND = phase_band()
    for dt in (0.0, 0.25):
        b = sorted([r for r in PHASE_BAND if r[1] == dt], key=lambda r: r[0])
        worse = next((r[0] for r in b if r[3] < 1.1), None)
        nominal = next((r[0] for r in b if r[2] < 1.1), None)
        print(f"     dtau={dt}: five nominal crossing {nominal}, "
              f"worst-phase crossing {worse}")
    ratio = max((r[3] / max(r[2], 1e-12)) for r in PHASE_BAND if np.isfinite(r[3]))
    print(f"     max max/min over phase = {ratio:.2f}x")

    print("[A2] 生成 角间隔 x 时延间隔 耦合相图...")
    dts, rel, Z, Z5 = scan_phase_diagram()
    plot_all(ax, curves6, curves5, sat, dts, rel, Z)
    print("[A2] done")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
