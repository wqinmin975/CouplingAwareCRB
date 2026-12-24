"""
A8 — 相对相位对耦合因子的影响（配合 Proposition 1 的精确表述）

Power scaling 不变（A3 已证）；本脚本检验剩余的相位依赖：
固定几何（Δφ=0.15 格、Δτ=0.25 格），扫相对相位 ψ∈[0,2π)，
记录 κ_max 的最小/最大值与相对变化幅度。

输出: out/data/a8_phase.json
"""
import numpy as np
import _bootstrap as B
from core.fim import coupling_factor

M, N, nt, nr = 32, 8, 8, 8
G = nr
DTH = 2.0 / nr


def kappa(psi, dphi=0.15 * DTH, dtau=0.25, dG=20.0):
    gs = 10 ** (dG / 20.0)
    paths = [dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=gs),
             dict(tau=dtau, nu=0.0, phi=dphi, theta=dphi,
                  g=np.exp(1j * psi))]
    k, diag = coupling_factor(paths, nr, nt, M, N)
    if diag.get("singular", False):
        return float("inf")
    return float(max(k.values()))


def main():
    psis = np.linspace(0, 2 * np.pi, 25, endpoint=False)
    vals = [kappa(p) for p in psis]
    v = np.array(vals)
    rel = float((v.max() - v.min()) / v.min())
    out = dict(psi=psis.tolist(), kappa=vals,
               kappa_min=float(v.min()), kappa_max=float(v.max()),
               rel_variation=rel, dphi_grid=0.15, dtau_grid=0.25)
    B.dump_json("a8_phase", out)
    print(f"kappa in [{v.min():.4f}, {v.max():.4f}]  rel variation {rel*100:.2f}%")
    # 另一几何：更近（0.05 格）
    vals2 = [kappa(p, dphi=0.05 * DTH) for p in psis]
    v2 = np.array(vals2)
    print(f"dphi=0.05: [{v2.min():.2f}, {v2.max():.2f}]  "
          f"rel {(v2.max()-v2.min())/v2.min()*100:.2f}%")
    B.dump_json("a8_phase_near", dict(psi=psis.tolist(), kappa=vals2,
                                      rel_variation=float((v2.max()-v2.min())/v2.min())),
                )


if __name__ == "__main__":
    main()
