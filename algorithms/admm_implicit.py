"""
admm_implicit.py — 隐字典块稀疏 ADMM（论文 4.1 节的骨架实现）

模型：
    y[r,m,n] = sum_g a_r[r,g] * (x[g] :,:) 与 h 的二维周期卷积)[m,n]
即  A: C^{G x M x N} -> C^{Nr x M x N}
    A x = A_ang ( x ⊛ h ),   A_ang 为角度混合矩阵

关键事实（这是"隐字典"能闭式的根源，也是 Level-1 收敛证明的实验前提）：
    A^H A 是作用在每个 g 通道上的 2D 周期卷积 H H^H，
    在 2D-DFT 域对角，特征值为 N_r * |H_f|^2。
因此 (A^H A + rho I) 在频域仍对角，x 子问题逐频点除法 -> 精确闭式解。

目标：
    min_x 0.5||y - A x||_2^2 + lam * sum_{m,n} || x[:,m,n] ||_2
（块 = 每个 DD 单元上的 G 维角度向量；块软阈值即 z 子问题闭式）
"""

import numpy as np


def make_leakage_kernel(M, N, delta=0.3, eps=0.2):
    """固定离网偏移的泄漏点扩散函数 h（2D，归一化 sum=1 -> H_f[0,0]=1）。"""
    from core.geometry import dirichlet
    m = np.arange(M)
    n = np.arange(N)
    h = np.outer(dirichlet(m - delta, M), dirichlet(n - eps, N))
    return h / np.sum(h)


class ImplicitDictOperator:
    """隐式字典算子：只存 h 的频域形式与角度混合矩阵，从不构造 K 列字典。"""

    def __init__(self, h, a_r):
        """h: (M,N) 泄漏核；a_r: 导向矩阵，形状 (G, Nr)
        （即 geometry.steering(theta_grid, Nr) 的输出）。"""
        a_r = np.atleast_2d(np.asarray(a_r, dtype=complex))
        if a_r.shape[0] < a_r.shape[1]:      # 兼容误传 (Nr,G)
            a_r = a_r.T
        self.a_rT = a_r                       # (G, Nr)
        self.a_r = a_r.T                      # (Nr, G) —— 内部统一
        self.h = h
        self.Hf = np.fft.fft2(h)
        self.G, self.Nr = a_r.shape
        self.M, self.N = h.shape
        # A^HA 在 2D-DFT 域 = |H_f|^2 * (a_r^H a_r)：每个频点上是一个 G x G
        # 稠密小块（角度网格非正交时不能逐点除法）。注意 M_ang 的对角元
        # 已是 N_r（|a_r[r,g]|=1），因此频点权只能取 |H_f|^2，不能重复乘 N_r。
        self.spec = np.abs(self.Hf) ** 2            # (M,N) 频点权
        self.M_ang = self.a_r.conj().T @ self.a_r   # (G,G) 角度 Gram

    def A(self, x):
        """x: (G,M,N) -> y: (Nr,M,N)"""
        Xf = np.fft.fft2(x, axes=(1, 2))
        Yf = self.Hf[None] * np.einsum("rg,gmn->rmn", self.a_r, Xf,
                                       optimize=True)
        return np.fft.ifft2(Yf, axes=(1, 2))

    def Ah(self, y):
        """y: (Nr,M,N) -> z: (G,M,N)，严格伴随（h̃ = flip-conj(h)）。"""
        Yf = np.fft.fft2(y, axes=(1, 2))
        Zf = np.conj(self.Hf)[None] * np.einsum("rg,rmn->gmn",
                                                self.a_r.conj(), Yf,
                                                optimize=True)
        return np.fft.ifft2(Zf, axes=(1, 2))

    def gram_spectrum(self):
        return self.spec

    def to_matrix(self):
        """仅小规模调试用：显式化 A（K=G*M*N 列）。"""
        K = self.G * self.M * self.N
        Phi = np.zeros((self.Nr, self.M, self.N, K), dtype=complex)
        for k in range(K):
            e = np.zeros((self.G, self.M, self.N), dtype=complex)
            g, m, n = np.unravel_index(k, (self.G, self.M, self.N))
            e[g, m, n] = 1.0
            Phi[..., k] = self.A(e)
        return Phi.reshape(-1, K)


class BlockSparseADMM:
    """块稀疏 ADMM 求解器（隐式算子版，全程闭式）。"""

    def __init__(self, op: ImplicitDictOperator, lam=None, rho=1.0,
                 max_iter=300, tol=1e-6, lam_rel=0.01):
        self.op = op
        self.rho = rho
        self.max_iter = max_iter
        self.tol = tol
        self.lam_rel = lam_rel
        self.lam = lam
        self.hist = None

    # ---------- 工具 ----------
    def cost(self, x, y):
        res = 0.5 * np.sum(np.abs(y - self.op.A(x)) ** 2)
        blk = np.linalg.norm(x, axis=0)          # (M,N)
        return float(res + self.lam * np.sum(blk)), float(res)

    def _init_lam(self, y):
        if self.lam is None:
            ay = self.op.Ah(y)
            self.lam = self.lam_rel * float(np.mean(np.linalg.norm(ay, axis=0)))
        return self.lam

    # ---------- 主循环 ----------
    def fit(self, y):
        op, rho = self.op, self.rho
        G, M, N = op.G, op.M, op.N
        self._init_lam(y)
        lam = self.lam

        Ah_y_f = np.fft.fft2(op.Ah(y), axes=(1, 2))    # 预计算，省一次 FFT
        # 每频点 G x G 系统：( |H_f|^2 * M_ang + rho I )，只依赖几何，预求逆一次
        Kbase = (op.spec[..., None, None] * op.M_ang[None, None]
                 + rho * np.eye(G))                    # (M,N,G,G)
        Kinv = np.linalg.inv(Kbase)

        x = np.zeros((G, M, N), dtype=complex)
        z = np.zeros_like(x)
        u = np.zeros_like(x)

        hist = {"obj": [], "res_primal": [], "res_dual": [], "nnz": [],
                "lam": lam}
        z_prev = z.copy()
        for it in range(self.max_iter):
            # x-update：频域逐点解 G x G 小系统（精确闭式，无内层迭代）
            Rf = np.fft.fft2(z - u, axes=(1, 2))
            rhs = (Ah_y_f + rho * Rf).transpose(1, 2, 0)      # (M,N,G)
            Xf_t = np.einsum("mnij,mnj->mni", Kinv, rhs,
                             optimize=True)                   # (M,N,G)
            x = np.fft.ifft2(Xf_t.transpose(2, 0, 1), axes=(1, 2))

            # z-update：块软阈值（对 (m,n) 上的 G 维向量）
            # 标准 scaled-ADMM：z = soft(x + u, lam/rho)
            v = x + u
            nrm = np.linalg.norm(v, axis=0)           # (M,N)
            shrink = np.maximum(1.0 - lam / rho / np.maximum(nrm, 1e-15), 0.0)
            z = v * shrink[None]

            # u-update
            u = u + x - z

            obj, _ = self.cost(x, y)
            r_pri = float(np.linalg.norm(x - z))
            r_dual = float(rho * np.linalg.norm(z - z_prev))
            hist["obj"].append(obj)
            hist["res_primal"].append(r_pri)
            hist["res_dual"].append(r_dual)
            hist["nnz"].append(int(np.sum(shrink.ravel() > 0)))
            z_prev = z.copy()

            if it > 5:
                o0, o1 = hist["obj"][-2], hist["obj"][-1]
                if abs(o0 - o1) / max(abs(o0), 1e-30) < self.tol:
                    break
        self.hist = hist
        self.iters = it + 1
        return z, hist

    def nmse(self, x_hat, x_true):
        return float(np.sum(np.abs(x_hat - x_true) ** 2)
                     / max(np.sum(np.abs(x_true) ** 2), 1e-30))


def generate_scene(G, M, N, P=4, seed=0, amp_range=(1.0, 3.0)):
    """生成网格稀疏真值场景：P 条路径，随机落在 (g,m,n) 上，复增益随机相位。"""
    rng = np.random.default_rng(seed)
    x = np.zeros((G, M, N), dtype=complex)
    taken = set()
    while len(taken) < P:
        g = rng.integers(0, G)
        m = rng.integers(0, M)
        n = rng.integers(0, N)
        if (g, m, n) in taken:
            continue
        taken.add((g, m, n))
        amp = rng.uniform(*amp_range)
        ph = rng.uniform(0, 2 * np.pi)
        x[g, m, n] = amp * np.exp(1j * ph)
    return x
