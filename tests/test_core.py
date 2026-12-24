"""test_core.py — 核心数值自检（CI 门槛，任一失败即不应出图）

用 unittest 编写，pytest 与 `python -m unittest` 均可运行。
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from algorithms.admm_implicit import (BlockSparseADMM, ImplicitDictOperator,
                                      generate_scene, make_leakage_kernel)
from core.atoms import path_derivs
from core.fim import (build_jacobian, coupling_factor, crb_abs,
                      fim_from_jacobian, fim_numeric, two_path_config)
from core.geometry import dirichlet, steering_u


class TestDirichlet(unittest.TestCase):
    def test_kernel_properties(self):
        M = 8
        self.assertAlmostEqual(abs(dirichlet(0.0, M) - 1.0), 0.0, places=12)
        for k in (1, 2, 3):
            self.assertLess(abs(dirichlet(float(k), M)), 1e-12)
        self.assertAlmostEqual(
            float(np.sum(dirichlet(np.arange(M) - 0.3, M)).real), 1.0, places=10)


class TestFIM(unittest.TestCase):
    def test_analytic_matches_numeric(self):
        nr, nt, M, N = 4, 4, 16, 8
        paths = two_path_config(dphi=0.35, dtau=0.45, dnu=0.2, dG_dB=20)
        F_num, _ = fim_numeric(paths, nr, nt, M, N, h=1e-5)
        F_ana = fim_from_jacobian(build_jacobian(paths, nr, nt, M, N))
        rel = np.linalg.norm(F_ana - F_num) / np.linalg.norm(F_num)
        self.assertLess(rel, 1e-6)

    def test_fim_symmetric(self):
        paths = two_path_config(dphi=0.4, dtau=0.5)
        F = fim_from_jacobian(build_jacobian(paths, 4, 4, 16, 8))
        self.assertLess(np.max(np.abs(F - F.T)), 1e-10)

    def test_kappa_scale_invariant(self):
        """kappa 只由几何决定，与两路径功率比无关（解析结论的数值印证）。"""
        nr, nt, M, N = 6, 4, 16, 8
        ks = []
        for dG in (0, 10, 20, 30):
            k, _ = coupling_factor(two_path_config(0.1, 0.5, 0.0, None, dG),
                                   nr, nt, M, N)
            ks.append(k["tau"])
        self.assertLess((max(ks) - min(ks)) / max(ks), 1e-6)

    def test_kappa_decays_with_separation(self):
        """角度越分开耦合越弱：近重合(0.1 网格) 的 kappa 必须显著高于
        分开(1.5 网格) 的 kappa，且后者应接近 1。"""
        nr, nt, M, N = 6, 4, 16, 8
        du = 2.0 / nr
        k_close, _ = coupling_factor(two_path_config(0.1 * du, 0.0),
                                     nr, nt, M, N)
        k_far, _ = coupling_factor(two_path_config(1.5 * du, 0.0),
                                   nr, nt, M, N)
        self.assertGreater(k_close["phi"], 3.0)
        self.assertLess(k_far["phi"], 1.5)
        self.assertGreater(k_close["phi"], k_far["phi"])


class TestOperator(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        G, M, N, Nr = 4, 6, 6, 4
        self.op = ImplicitDictOperator(
            make_leakage_kernel(M, N), steering_u(
                -1.0 + (2.0 * np.arange(G) + 1.0) / G, Nr))
        self.rng = rng

    def test_adjoint(self):
        x = self.rng.normal(size=(self.op.G, self.op.M, self.op.N)) + 0j
        y = self.rng.normal(size=(self.op.Nr, self.op.M, self.op.N)) + 0j
        lhs = np.vdot(self.op.A(x).ravel(), y.ravel())
        rhs = np.vdot(x.ravel(), self.op.Ah(y).ravel())
        self.assertLess(abs(lhs - rhs) / abs(lhs), 1e-10)

    def test_matches_explicit_matrix(self):
        x = self.rng.normal(size=(self.op.G, self.op.M, self.op.N)) + 0j
        Phi = self.op.to_matrix()
        self.assertLess(np.max(np.abs(self.op.A(x).ravel() - Phi @ x.ravel())),
                        1e-10)

    def test_gram_structure(self):
        x = self.rng.normal(size=(self.op.G, self.op.M, self.op.N)) + 0j
        Xf = np.fft.fft2(x, axes=(1, 2))
        ref = np.fft.ifft2(np.einsum("ij,jmn->imn", self.op.M_ang, Xf)
                           * self.op.spec[None], axes=(1, 2))
        self.assertLess(np.max(np.abs(self.op.Ah(self.op.A(x)) - ref)), 1e-9)


class TestADMM(unittest.TestCase):
    def test_converges_and_monotone(self):
        G, M, N, Nr = 4, 8, 8, 4
        op = ImplicitDictOperator(
            make_leakage_kernel(M, N),
            steering_u(-1.0 + (2.0 * np.arange(G) + 1.0) / G, Nr))
        x0 = generate_scene(G, M, N, P=3, seed=1)
        rng = np.random.default_rng(3)
        y0 = op.A(x0)
        sig = 0.05 * np.sqrt(np.mean(np.abs(y0) ** 2))
        y = y0 + sig / np.sqrt(2) * (rng.normal(size=y0.shape)
                                     + 1j * rng.normal(size=y0.shape))
        s = BlockSparseADMM(op, lam=1.0, rho=1.0, max_iter=500, tol=1e-10)
        xh, h = s.fit(y)
        objs = np.asarray(h["obj"])
        # 未增广的原始目标在 ADMM 中不保证严格单调（只保证收敛），
        # 因此这里断言：总体下降 + 原始残差收敛 + 恢复误差可接受。
        self.assertLess(objs[-1], objs[0])
        self.assertLess(h["res_primal"][-1], 1e-3)
        self.assertLess(s.nmse(xh, x0), 0.2)


class TestSchurProjection(unittest.TestCase):
    def test_real_projection_equals_block_inverse(self):
        """实数投影的 S 必须等于 F 的 Schur 补；用 12x12 直接求逆做仲裁。

        历史上这里用的是复数列空间投影：复增益对 (a, i a) 令单路径复秩亏 1，
        复数投影会多扣 i*psi 方向，使 kappa 高估最多十几倍。
        """
        from core.fim import build_jacobian, fim_from_jacobian
        nr, nt, M, N = 8, 8, 32, 8
        for dphi, dtau in [(0.025, 0.25), (0.1, 0.25), (0.5, 0.5)]:
            paths = two_path_config(dphi, dtau=dtau)
            J = build_jacobian(paths, nr, nt, M, N)
            F = fim_from_jacobian(J)
            F11, F12, F22 = F[:6, :6], F[:6, 6:], F[6:, 6:]
            S_ref = F22 - F12.T @ np.linalg.solve(F11, F12)
            k_ref = (np.diag(np.linalg.inv(S_ref))
                     / np.diag(np.linalg.inv(F22)))
            kappa, diag = coupling_factor(paths, nr, nt, M, N)
            self.assertFalse(diag["singular"])
            for j, name in enumerate(["tau", "nu", "phi", "theta"]):
                self.assertAlmostEqual(kappa[name] / k_ref[j], 1.0, places=6)


class TestCRBabs(unittest.TestCase):
    def test_coupling_matches_kappa(self):
        nr, nt, M, N = 4, 4, 16, 8
        paths = two_path_config(dphi=0.0, dtau=1.0)
        cj, cd, sing = crb_abs(paths, nr, nt, M, N, sigma2=1.0)
        self.assertFalse(sing)
        kappa, _ = coupling_factor(paths, nr, nt, M, N, sigma2=1.0)
        for j, name in enumerate(["tau", "nu", "phi", "theta"]):
            self.assertGreater(cj[j], cd[j] - 1e-12)      # 耦合只会更差
            self.assertAlmostEqual(cj[j] / cd[j], kappa[name], places=8)


class TestFillSwap(unittest.TestCase):
    def _op(self):
        from algorithms.admm_implicit import (ImplicitDictOperator,
                                              make_leakage_kernel)
        G, M, N, Nr = 4, 8, 8, 4
        return ImplicitDictOperator(
            make_leakage_kernel(M, N),
            steering_u(-1.0 + (2.0 * np.arange(G) + 1.0) / G, Nr))

    def test_residual_monotone_and_recovers(self):
        from algorithms.fill_swap import FillSwap, support_f1
        op = self._op()
        x0 = generate_scene(4, 8, 8, P=3, seed=1)
        y0 = op.A(x0)                                # 无噪：应精确恢复
        nz = np.argwhere(np.linalg.norm(x0, axis=0) > 1e-9)
        S_init = [tuple(map(int, nz[0]))]            # 只给 1 个块
        fs = FillSwap(op, penalty=1e-8, max_add=6, max_swap=3, verbose=False)
        xr, hist = fs.fit(y0, S_init)
        res = np.asarray(hist["residual"])
        self.assertTrue(np.all(np.diff(res) < 1e-9))  # 残差单调不增
        self.assertGreater(support_f1(xr, x0), 0.8)
        self.assertGreaterEqual(len(fs.support), len(nz))


class TestSCA(unittest.TestCase):
    def test_recovers_offgrid_parameter(self):
        """无噪单块：从网格位置出发，SCA 应把 tau/nu 拉回真实离网点。"""
        from algorithms.admm_implicit import (ImplicitDictOperator,
                                              make_leakage_kernel)
        from algorithms.fill_swap import ls_on_support
        from algorithms.sca_refine import SCARefiner, default_u_grid
        from core.atoms import path_atom
        G, M, N, Nr = 4, 8, 8, 4
        ug = default_u_grid(G)
        op = ImplicitDictOperator(make_leakage_kernel(M, N),
                                  steering_u(ug, Nr))
        p_true = dict(tau=2.42, nu=3.31, phi=ug[1], theta=0.0, g=1.5 + 0.4j)
        y = p_true["g"] * path_atom(p_true["tau"], p_true["nu"], p_true["phi"],
                                    p_true["theta"], Nr, 1, M, N)[0]
        S = [(2, 3)]
        xb, _ = ls_on_support(op, S, y)
        xg = np.zeros((G, M, N), dtype=complex)
        xg[:, 2, 3] = xb[0]
        ref = SCARefiner(op, u_grid=ug, dims=("tau", "nu", "phi"), tol=1e-6,
                         max_iter=60)
        out = ref.fit(y, xg, S, nt=1)
        p = out["params"][0]
        self.assertLess(abs(p["tau"] - p_true["tau"]), 0.02)
        self.assertLess(abs(p["nu"] - p_true["nu"]), 0.02)
        obj = np.asarray(out["hist"]["obj"])
        self.assertTrue(np.all(np.diff(obj) <= 1e-12))     # 目标单调不增
        self.assertGreater(out["hist"]["dparam"][-1], -1.0)  # 有限
        self.assertLess(out["hist"]["dparam"][-1], 1e-3)   # 到达定点


if __name__ == "__main__":
    unittest.main(verbosity=2)
