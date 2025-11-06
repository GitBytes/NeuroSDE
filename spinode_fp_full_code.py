"""
SPINN-FP/UT – Clean PyTorch Refactor (Van der Pol case study)
===========================================================


- Systems:    `DynamicalSystem`, `VanDerPol`
- Integrator: `EulerMaruyama`
- Simulation: `EnsembleSimulator`
- Data I/O:   `DictDataset4D`, `MCDataBuilder`
- Scaling:    `Standardizer`
- UT core:    `UTParams`, `UTWeights`, `SigmaPointGenerator`
- Modeling:   `MLP`
- Losses:     `UTMeanPropagationLoss`
- Training:   `SplitHelper`, `DriftTrainer (g1)`, `DiffusionTrainer (g2)`

The bottom of the file contains a runnable example pipeline.
"""
from __future__ import annotations

import os
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, default_collate

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def seed_everything(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------
# Dynamical system API
# ------------------------------------------------------------

class DynamicalSystem:
    """Deterministic drift f(t, x) for SDE dx = f dt + Sigma dW.

    Subclasses implement `equations(t, x)` -> List[float] for vector field f.
    """

    x0: np.ndarray

    def equations(self, t: float, x: np.ndarray) -> List[float]:
        raise NotImplementedError


@dataclass
class VanDerPol(DynamicalSystem):
    """Autonomous Van der Pol system.

    dx1/dt = x2
    dx2/dt = mu*(1 - x1^2)*x2 - x1
    """

    mu: float = 1.0
    x0: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0], dtype=float)
    )

    def equations(self, t: float, x: np.ndarray) -> List[float]:
        x1, x2 = x
        dx1 = x2
        dx2 = self.mu * (1.0 - x1**2) * x2 - x1
        return [dx1, dx2]


# ------------------------------------------------------------
# SDE Integrator (Euler–Maruyama)
# ------------------------------------------------------------

@dataclass
class EulerMaruyama:
    """Fixed-step Euler–Maruyama integrator.

    Integrates dx = f(t, x) dt + sigma dW with diagonal diffusion strength `sigma`.
    """

    dt: float
    sigma: float = 0.0

    def rollout(
        self,
        sys: DynamicalSystem,
        T: int,
        x0: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x = np.array(sys.x0 if x0 is None else x0, dtype=float)
        nx = x.size
        X = np.zeros((T + 1, nx), dtype=float)
        X[0] = x
        t = 0.0
        for k in range(T):
            f = np.asarray(sys.equations(t, X[k]), dtype=float)
            noise = self.sigma * math.sqrt(self.dt) * rng.standard_normal(nx)
            X[k + 1] = X[k] + f * self.dt + noise
            t += self.dt
        return X


# ------------------------------------------------------------
# Simulation utilities
# ------------------------------------------------------------

@dataclass
class EnsembleSimulator:
    system: DynamicalSystem
    integrator: EulerMaruyama

    def sample_x0(self, E: int, jitter: float = 0.05, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        base = np.asarray(self.system.x0, dtype=float)
        nx = base.size
        return base[None, :] + jitter * rng.standard_normal((E, nx))

    def rollout_ensemble(
        self, T: int, E: int, x0s: Optional[np.ndarray] = None, seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        if x0s is None:
            x0s = self.sample_x0(E, seed=rng.integers(1 << 30))
        nx = x0s.shape[1]
        X_all = np.zeros((T + 1, nx, E), dtype=float)
        for e in range(E):
            Xi = self.integrator.rollout(
                self.system, T=T, x0=x0s[e], seed=rng.integers(1 << 30)
            )
            X_all[:, :, e] = Xi
        return x0s, X_all


# ------------------------------------------------------------
# Dataset for [B, T, nx, E]
# ------------------------------------------------------------

class DictDataset4D(Dataset):
    def __init__(self, arrays: Dict[str, np.ndarray], name: str = "dataset"):
        self.arrays = {k: torch.as_tensor(v).float() for k, v in arrays.items()}
        lens = {v.shape[0] for v in self.arrays.values()}
        assert len(lens) == 1, "Mismatched batch dimension."
        self.N = next(iter(lens))
        self.name = name

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.arrays.items()}

    @staticmethod
    def collate_fn(batch):
        batch = default_collate(batch)
        batch["name"] = "dataset"
        return batch


# ------------------------------------------------------------
# Monte Carlo data builder
# ------------------------------------------------------------

@dataclass
class MCDataBuilder:
    system_cls: Callable[[], DynamicalSystem]
    dt: float
    nsteps_total: int
    nsteps_per_batch: int
    experiments: int
    batch_size: int
    sigma: float
    seed: int = 0

    def build(self) -> Tuple[DictDataset4D, DataLoader, DictDataset4D, DataLoader]:
        sys = self.system_cls()
        em = EulerMaruyama(dt=self.dt, sigma=self.sigma)
        sim = EnsembleSimulator(sys, em)

        def make_split(name: str) -> Tuple[DictDataset4D, DataLoader]:
            _, X_all = sim.rollout_ensemble(T=self.nsteps_total, E=self.experiments, seed=self.seed)
            T_full = self.nsteps_total
            nb = T_full // self.nsteps_per_batch
            T_used = nb * self.nsteps_per_batch
            X_used = X_all[: T_used + 1]

            X_batches, x0_batches = [], []
            for b in range(nb):
                s = b * self.nsteps_per_batch
                e = s + self.nsteps_per_batch
                Xb = X_used[s:e]  # [T, nx, E]
                x0b = X_used[s : s + 1]
                X_batches.append(np.transpose(Xb, (0, 1, 2)))
                x0_batches.append(np.transpose(x0b, (0, 1, 2)))

            X_arr = np.stack(X_batches, axis=0)  # [B, T, nx, E]
            x0_arr = np.stack(x0_batches, axis=0)  # [B, 1, nx, E]

            data = DictDataset4D({"X": X_arr, "x0": x0_arr}, name=name)
            loader = DataLoader(
                data, batch_size=self.batch_size, shuffle=True, collate_fn=DictDataset4D.collate_fn
            )
            return data, loader

        train_data, train_loader = make_split("train")
        dev_data, dev_loader = make_split("dev")
        return train_data, train_loader, dev_data, dev_loader


# ------------------------------------------------------------
# Stats helpers (over E)
# ------------------------------------------------------------

def mean_and_cov_over_E(X_step: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """X_step: [nx, E] -> mean [nx,1], cov [nx,nx] (unbiased)"""
    mean = X_step.mean(dim=-1, keepdim=True)
    Xc = X_step - mean
    E = X_step.shape[-1]
    denom = max(E - 1, 1)
    cov = (Xc @ Xc.transpose(0, 1)) / denom
    return mean, cov


# ------------------------------------------------------------
# Standardization
# ------------------------------------------------------------

@dataclass
class Standardizer:
    mu: torch.Tensor
    std: torch.Tensor

    @classmethod
    def from_numpy(cls, X: np.ndarray) -> "Standardizer":
        mu = torch.from_numpy(X.mean(axis=0).astype(np.float32))
        std = torch.from_numpy((X.std(axis=0) + 1e-8).astype(np.float32))
        return cls(mu=mu, std=std)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.mu) / self.std

    def decode(self, Z: torch.Tensor) -> torch.Tensor:
        return Z * self.std + self.mu


# ------------------------------------------------------------
# Unscented Transform core
# ------------------------------------------------------------

@dataclass
class UTParams:
    alpha: float = 1.0
    beta: float = 0.0
    kappa: float = 0.0


@dataclass
class UTWeights:
    Wm: torch.Tensor  # [2n+1, 1]
    Wc: torch.Tensor  # [2n+1, 1]
    lam: float

    @classmethod
    def build(cls, nx: int, nw: int, params: UTParams) -> "UTWeights":
        n = nx + nw
        a2 = params.alpha**2
        lam = a2 * (n + params.kappa) - n
        Wm = torch.zeros(2 * n + 1, 1, dtype=torch.float32, device=device)
        Wc = torch.zeros(2 * n + 1, 1, dtype=torch.float32, device=device)
        Wm[0] = lam / (n + lam)
        Wc[0] = lam / (n + lam) + (1 - a2 + params.beta)
        Wm[1:] = 1.0 / (2 * (n + lam))
        Wc[1:] = 1.0 / (2 * (n + lam))
        # Normalize to match original behavior
        Wm = Wm / Wm.sum()
        Wc = Wc / Wc.sum()
        return cls(Wm=Wm, Wc=Wc, lam=float(lam))


class SigmaPointGenerator:
    def __init__(self, nx: int, nu: int, nw: int, lam: float):
        self.nx, self.nu, self.nw = nx, nu, nw
        self.lam = lam

    def __call__(self, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        """Return sigma points for augmented [x, w] with optional inserted `u` rows.

        mean: [(nx+nu), 1] (only first nx used here when nu=0)
        cov : [nx, nx]
        returns: chi [(nx+nu+nw), 2*(nx+nw)+1]
        """
        nx, nu, nw, lam = self.nx, self.nu, self.nw, self.lam
        n = nx + nw
        eye_w = torch.eye(nw, device=device, dtype=torch.float32)
        SS = torch.block_diag(cov, eye_w)
        M = (n + lam) * SS
        eps = 1e-6 * torch.eye(M.shape[0], device=device)
        L = torch.linalg.cholesky(M + eps)

        concat_mean = torch.cat([mean[:nx], torch.zeros(nw, 1, device=device)], dim=0)
        chi = concat_mean.repeat(1, 2 * n + 1)
        chi[:, 1 : n + 1] = chi[:, 1 : n + 1] + L
        chi[:, n + 1 :] = chi[:, n + 1 :] - L

        if nu > 0:
            U_rows = []
            for i in range(nu):
                ui = mean[nx + i, 0].repeat(2 * n + 1).unsqueeze(0)
                U_rows.append(ui)
            U = torch.cat(U_rows, dim=0)
            chi = torch.cat([chi[:nx], U, chi[nx:]], dim=0)
        return chi


# ------------------------------------------------------------
# Models
# ------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128, num_layers: int = 3, act=nn.SiLU):
        super().__init__()
        layers: List[nn.Module] = []
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(act())
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(act())
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------
# UT mean-propagation loss for g1
# ------------------------------------------------------------

class UTMeanPropagationLoss(nn.Module):
    def __init__(self, g1_net: nn.Module, nx: int, nu: int, nw: int, Wm: torch.Tensor):
        super().__init__()
        self.g1_net = g1_net
        self.nx, self.nu, self.nw = nx, nu, nw
        self.Wm = Wm.to(device)

    def forward(self, y_true: torch.Tensor, y_pred_mean: torch.Tensor) -> torch.Tensor:
        """y_true: [B, nx + 2*n*(nx+nu)] where n = nx+nw
        y_pred_mean: [B, nx] – g1 evaluated at the *central* sigma point (the batch input)
        """
        nx, nu, nw = self.nx, self.nu, self.nw
        n = nx + nw
        B = y_true.shape[0]

        agg = self.Wm[0] * y_pred_mean  # central sigma
        tail = y_true[:, nx:]  # [B, 2*n*(nx+nu)]
        if nu != 0:
            raise NotImplementedError("nu>0 path not implemented in this example.")
        sigmas = tail.view(B, 2 * n, nx)
        for i in range(2 * n):
            yp_i = self.g1_net(sigmas[:, i, :])
            agg = agg + self.Wm[i + 1] * yp_i
        target = y_true[:, :nx]
        return ((target - agg) ** 2).mean()


# ------------------------------------------------------------
# Data preparation for g1 (drift)
# ------------------------------------------------------------

def prep_g1_from_batches(
    batches: DictDataset4D,
    dt: float,
    nx: int,
    nu: int,
    nw: int,
    ut_params: UTParams,
) -> Dict[str, torch.Tensor]:
    rows_X, rows_Y, rows_CHI = [], [], []
    weights = UTWeights.build(nx, nw, ut_params)
    spgen = SigmaPointGenerator(nx, nu, nw, weights.lam)

    with torch.no_grad():
        for b in range(len(batches)):
            Xb = batches[b]["X"]  # [T, nx, E]
            T, _, _ = Xb.shape

            means, covs = [], []
            for k in range(T):
                m, C = mean_and_cov_over_E(Xb[k].to(device))
                means.append(m)
                covs.append(C)

            for k in range(T - 1):
                mk, mk1, Ck = means[k], means[k + 1], covs[k]
                chi = spgen(mk.clone(), Ck)  # [(nx+nu+nw), 2n+1]
                chi_core = chi[: nx + nu, 1:].T.contiguous()  # [2n, nx+nu]
                chi_flat = chi_core.reshape(-1)

                X_in = mk[:nx, 0].cpu().numpy().astype(np.float32)
                Y_drift = ((mk1[:nx, 0] - mk[:nx, 0]) / dt).cpu().numpy().astype(np.float32)

                rows_X.append(X_in)
                rows_Y.append(Y_drift)
                rows_CHI.append(chi_flat.cpu().numpy().astype(np.float32))

    X = np.stack(rows_X, axis=0)  # [N, nx]
    Y = np.stack(rows_Y, axis=0)  # [N, nx]
    CHI = np.stack(rows_CHI, axis=0)  # [N, 2*n*nx]

    sx = Standardizer.from_numpy(X)
    sy = Standardizer.from_numpy(Y)

    Xs = sx.encode(torch.from_numpy(X))
    Ys = sy.encode(torch.from_numpy(Y))

    # scale sigma-points using X stats per-coordinate
    n = nx + nw
    CHI_scaled = CHI.copy()
    for i in range(nx):
        for j in range(2 * n):
            col = i + j * nx
            CHI_scaled[:, col] = (CHI[:, col] - sx.mu[i].item()) / sx.std[i].item()

    Y_concat = torch.from_numpy(
        np.concatenate([Ys.numpy(), CHI_scaled], axis=1).astype(np.float32)
    )

    return {
        "X": Xs,
        "Y": Y_concat,
        "X_std": sx.std,
        "X_mu": sx.mu,
        "Y_std": sy.std,
        "Y_mu": sy.mu,
        "Wm": weights.Wm.detach().cpu(),
        "Wc": weights.Wc.detach().cpu(),
        "lam": torch.tensor(weights.lam),
        "nx": torch.tensor(nx),
        "nu": torch.tensor(nu),
        "nw": torch.tensor(nw),
    }


# ------------------------------------------------------------
# Helpers for deterministic eval of g1 (for g2 target)
# ------------------------------------------------------------

def det_eval_g1(
    g1_net: nn.Module,
    state_raw: torch.Tensor,  # [(nx+nu),]
    X_mu: torch.Tensor,
    X_std: torch.Tensor,
    Y_mu: torch.Tensor,
    Y_std: torch.Tensor,
    nx: int,
    nu: int,
    dt: float,
) -> torch.Tensor:
    s = ((state_raw - X_mu) / X_std).unsqueeze(0).to(device)
    g1_scaled = g1_net(s).squeeze(0).detach().cpu()
    g1 = g1_scaled * Y_std + Y_mu
    return state_raw[:nx] + g1 * dt


def g2_target_from_ut(
    g1_net: nn.Module,
    mean_k: torch.Tensor,
    mean_k1: torch.Tensor,
    cov_k: torch.Tensor,
    X_mu: torch.Tensor,
    X_std: torch.Tensor,
    Y_mu: torch.Tensor,
    Y_std: torch.Tensor,
    nx: int,
    nu: int,
    nw: int,
    weights: UTWeights,
    dt: float,
) -> np.ndarray:
    spgen = SigmaPointGenerator(nx, nu, nw, weights.lam)
    n = nx + nw
    device_t = mean_k.device

    with torch.no_grad():
        chi = spgen(mean_k.clone(), cov_k)  # [(nx+nu+nw), 2n+1]
        cols = []
        for i in range(2 * n + 1):
            state = chi[: nx + nu, i]  # [(nx+nu),]
            det = det_eval_g1(
                g1_net,
                state.cpu(),
                X_mu.cpu(),
                X_std.cpu(),
                Y_mu.cpu(),
                Y_std.cpu(),
                nx,
                nu,
                dt,
            )
            cols.append(det)
        y = torch.stack(cols, dim=1).to(device_t)  # [nx, 2n+1]
        Z = y - mean_k1  # [nx, 2n+1]

        # zero-out explicit noise columns per original convention
        for i in range(nw):
            pos = 1 + nx + i
            neg = 1 + n + nx + i
            Z[i, pos] = 0.0
            Z[i, neg] = 0.0

        Wc_vec = (weights.Wc.squeeze(-1)).to(device_t)  # [2n+1]
        var_pt_1 = (Z * Wc_vec.unsqueeze(0)) @ Z.T  # [nx, nx]

        smean = mean_k[:nx, 0]
        det_mean = det_eval_g1(
            g1_net,
            smean.cpu(),
            X_mu.cpu(),
            X_std.cpu(),
            Y_mu.cpu(),
            Y_std.cpu(),
            nx,
            nu,
            dt,
        ).to(device_t)

        idx = nx + 1
        wcoeff = float(Wc_vec[idx].item())
        var_pt_2 = torch.zeros((nx, nx), device=device_t)
        for i in range(nx):
            var_pt_2[i, i] = wcoeff * (
                2 * det_mean[i] ** 2 + 2 * mean_k1[i, 0] ** 2 - 4 * det_mean[i] * mean_k1[i, 0]
            )

        resid = cov_k - var_pt_1 - var_pt_2
        target = resid.diag().clone()
        for i in range(nw):
            chi_w = chi[nx + nu + i, 1 + nx + i].item()
            target[i] = target[i] / (4.0 * wcoeff * (chi_w**2) * dt)
        return target.cpu().numpy().astype(np.float32)


# ------------------------------------------------------------
# Prep & train g2 (diffusion)
# ------------------------------------------------------------

def prep_g2_from_batches(
    g1_net: nn.Module,
    batches: DictDataset4D,
    dt: float,
    nx: int,
    nu: int,
    nw: int,
    ut_params: UTParams,
    X_mu: torch.Tensor,
    X_std: torch.Tensor,
    Y_mu: torch.Tensor,
    Y_std: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    weights = UTWeights.build(nx, nw, ut_params)
    rows_X, rows_Y = [], []

    with torch.no_grad():
        for b in range(len(batches)):
            Xb = batches[b]["X"]  # [T, nx, E]
            T, _, _ = Xb.shape
            means, covs = [], []
            for k in range(T):
                m, C = mean_and_cov_over_E(Xb[k].to(device))
                means.append(m)
                covs.append(C)
            for k in range(T - 1):
                mk, mk1, Ck = means[k], means[k + 1], covs[k]
                tgt = g2_target_from_ut(
                    g1_net,
                    mk,
                    mk1,
                    Ck,
                    X_mu,
                    X_std,
                    Y_mu,
                    Y_std,
                    nx,
                    nu,
                    nw,
                    weights,
                    dt,
                )
                rows_X.append(mk.squeeze(1).cpu().numpy().astype(np.float32))
                rows_Y.append(tgt)

    X = np.stack(rows_X, axis=0)
    Y = np.stack(rows_Y, axis=0)

    sx = Standardizer.from_numpy(X)
    sy = Standardizer.from_numpy(Y)

    return {
        "X": sx.encode(torch.from_numpy(X)),
        "Y": sy.encode(torch.from_numpy(Y)),
        "X_mu": sx.mu,
        "X_std": sx.std,
        "Y_mu": sy.mu,
        "Y_std": sy.std,
    }


# ------------------------------------------------------------
# Weak-form Fokker–Planck utilities (RAW units)
# ------------------------------------------------------------

@torch.no_grad()
def psi_vals(X):  # X: [E,2] numpy or torch
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    x1, x2 = X[:, 0], X[:, 1]
    return np.stack([x1, x2, 0.5 * x1**2, 0.5 * x2**2, x1 * x2], axis=1)  # [E,5]

@torch.no_grad()
def psi_grads(X):  # ∇ψ: [E,5,2]
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    x1, x2 = X[:, 0], X[:, 1]
    g = np.zeros((X.shape[0], 5, 2), dtype=np.float32)
    g[:, 0, 0] = 1.0  # ∇x1
    g[:, 1, 1] = 1.0  # ∇x2
    g[:, 2, 0] = x1   # ∇(.5 x1^2)
    g[:, 3, 1] = x2   # ∇(.5 x2^2)
    g[:, 4, 0] = x2   # ∇(x1 x2)
    g[:, 4, 1] = x1
    return g

@torch.no_grad()
def psi_laplacians(X):  # Δψ per coord: [E,5,2] (only quadratic terms nonzero)
    if isinstance(X, torch.Tensor):
        X = X.cpu().numpy()
    E = X.shape[0]
    L = np.zeros((E, 5, 2), dtype=np.float32)
    L[:, 2, 0] = 1.0  # Δ(.5 x1^2) w.r.t x1
    L[:, 3, 1] = 1.0  # Δ(.5 x2^2) w.r.t x2
    return L


class WeakFPSampler:
    """Draw (X_k, X_{k+1}) mini-batches from the MC dataset for weak-form FP penalties."""

    def __init__(self, batches: DictDataset4D, E_sub: int = 64, step_stride: int = 5, seed: int = 0):
        self.batches = batches
        self.E_sub = E_sub
        self.step_stride = step_stride
        self.rng = np.random.default_rng(seed)
        self.index = []
        for b_idx in range(len(batches)):
            T = batches[b_idx]["X"].shape[0]
            for k in range(0, T - 1, max(1, step_stride)):
                self.index.append((b_idx, k))

    def sample_pair(self) -> Tuple[np.ndarray, np.ndarray]:
        b_idx, k = self.index[self.rng.integers(len(self.index))]
        Xb = self.batches[b_idx]["X"]  # [T, nx, E]
        _, nx, E = Xb.shape
        idxE = self.rng.choice(E, size=min(self.E_sub, E), replace=False)
        Xk = Xb[k, :, idxE].T.cpu().numpy().astype(np.float32)   # [E_sub, nx]
        Xk1 = Xb[k + 1, :, idxE].T.cpu().numpy().astype(np.float32)
        return Xk, Xk1


@torch.no_grad()
def weak_fp_penalty(
    g1_net: nn.Module,
    g2_net: Optional[nn.Module],
    Xk_np: np.ndarray,
    Xk1_np: np.ndarray,
    dt: float,
    X_mu_g1: torch.Tensor,
    X_std_g1: torch.Tensor,
    Y_mu_g1: torch.Tensor,
    Y_std_g1: torch.Tensor,
    X_mu_g2: torch.Tensor,
    X_std_g2: torch.Tensor,
    Y_mu_g2: torch.Tensor,
    Y_std_g2: torch.Tensor,
) -> float:
    """Compute 
abla test-function weak FP residual squared for a 5-function basis.
    Uses learned (g1, g2) decoded to RAW units via the scalers.
    """
    E = Xk_np.shape[0]
    psi_k = psi_vals(Xk_np)     # [E,5]
    psi_k1 = psi_vals(Xk1_np)   # [E,5]
    lhs = (psi_k1.mean(axis=0) - psi_k.mean(axis=0)) / dt  # [5]

    grads = psi_grads(Xk_np)        # [E,5,2]
    laps = psi_laplacians(Xk_np)    # [E,5,2]

    xt = torch.from_numpy(Xk_np).float()
    g1_raw = g1_learned_raw(g1_net, xt, X_mu_g1, X_std_g1, Y_mu_g1, Y_std_g1).cpu().numpy()  # [E,2]
    if g2_net is not None:
        g2_raw = g2_learned_raw(g2_net, xt, X_mu_g2, X_std_g2, Y_mu_g2, Y_std_g2).cpu().numpy()
    else:
        g2_raw = np.zeros_like(g1_raw)

    term1 = np.einsum("eji,ei->ej", grads, g1_raw)  # [E,5]
    term2 = np.einsum("eji,ei->ej", laps, g2_raw)   # [E,5]
    rhs = (term1 + term2).mean(axis=0)

    resid = lhs - rhs
    return float(np.mean(resid**2))


# ------------------------------------------------------------
# Train helpers (with optional weak-FP regularization)
# ------------------------------------------------------------

class SplitHelper:
    @staticmethod
    def split(X: torch.Tensor, Y: torch.Tensor, tf: float = 0.6):
        N = X.shape[0]
        idx = np.arange(N)
        np.random.shuffle(idx)
        Ntrain = int(tf * N)
        Nval = int(0.5 * (N - Ntrain))
        train_idx = idx[:Ntrain]
        val_idx = idx[Ntrain : Ntrain + Nval]
        test_idx = idx[Ntrain + Nval :]
        return (X[train_idx], Y[train_idx]), (X[val_idx], Y[val_idx]), (X[test_idx], Y[test_idx])


class DriftTrainer:
    def __init__(
        self,
        nx: int,
        nu: int,
        nw: int,
        Wm: torch.Tensor,
        hidden: int = 128,
        layers: int = 3,
        lr: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 1000,
        patience: int = 100,
        # weak-form FP options
        weakfp_weight: float = 0.0,
        weakfp_sampler: Optional[WeakFPSampler] = None,
        weakfp_every: int = 1,
        # scalers for RAW<->SCALED in g1_learned_raw
        X_mu_g1: Optional[torch.Tensor] = None,
        X_std_g1: Optional[torch.Tensor] = None,
        Y_mu_g1: Optional[torch.Tensor] = None,
        Y_std_g1: Optional[torch.Tensor] = None,
        dt: float = 0.02,
    ):
        self.nx, self.nu, self.nw = nx, nu, nw
        self.Wm = Wm
        self.net = MLP(in_dim=nx + nu, out_dim=nx, hidden_dim=hidden, num_layers=layers).to(device)
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        # weak-FP
        self.weakfp_weight = float(weakfp_weight)
        self.weakfp_sampler = weakfp_sampler
        self.weakfp_every = max(1, int(weakfp_every))
        self.X_mu_g1, self.X_std_g1, self.Y_mu_g1, self.Y_std_g1 = X_mu_g1, X_std_g1, Y_mu_g1, Y_std_g1
        self.dt = dt

    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> Tuple[nn.Module, Dict[str, float]]:
        (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = SplitHelper.split(X, Y)
        crit = UTMeanPropagationLoss(self.net, self.nx, self.nu, self.nw, self.Wm)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        best_val = float("inf")
        best_state = None
        stale = 0

        def run_epoch(Xd: torch.Tensor, Yd: torch.Tensor, train: bool) -> float:
            self.net.train(mode=train)
            total, count = 0.0, 0
            N = Xd.shape[0]
            perm = torch.randperm(N)
            for i in range(0, N, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = Xd[idx].to(device)
                yb = Yd[idx].to(device)
                if train:
                    opt.zero_grad()
                yp_mean = self.net(xb)
                loss = crit(yb, yp_mean)
                # optional weak-form FP penalty on g1
                if (
                    train
                    and self.weakfp_sampler is not None
                    and self.weakfp_weight > 0.0
                    and ((i // self.batch_size) % self.weakfp_every == 0)
                ):
                    Xk_np, Xk1_np = self.weakfp_sampler.sample_pair()
                    fp_pen = weak_fp_penalty(
                        self.net,
                        None,
                        Xk_np,
                        Xk1_np,
                        self.dt,
                        self.X_mu_g1,
                        self.X_std_g1,
                        self.Y_mu_g1,
                        self.Y_std_g1,
                        self.X_mu_g1,
                        self.X_std_g1,
                        self.Y_mu_g1,
                        self.Y_std_g1,
                    )
                    loss = loss + self.weakfp_weight * torch.as_tensor(fp_pen, device=loss.device)
                if train:
                    loss.backward()
                    opt.step()
                total += loss.item() * xb.shape[0]
                count += xb.shape[0]
            return total / max(count, 1)

        for ep in range(self.epochs):
            tr = run_epoch(Xtr, Ytr, True)
            va = run_epoch(Xva, Yva, False)
            if va < best_val - 1e-6:
                best_val = va
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if (ep + 1) % 100 == 0:
                print(f"[g1] epoch {ep+1}: train={tr:.6f}, val={va:.6f}, best={best_val:.6f}")
            if stale >= self.patience:
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        with torch.no_grad():
            te_loss = UTMeanPropagationLoss(self.net, self.nx, self.nu, self.nw, self.Wm)(
                Yte.to(device), self.net(Xte.to(device))
            ).item()
        return self.net, {"val_loss": best_val, "test_loss": te_loss}


class DiffusionTrainer:
    def __init__(
        self,
        nx: int,
        nu: int,
        hidden: int = 128,
        layers: int = 3,
        lr: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 1000,
        patience: int = 100,
        # weak-form FP options
        weakfp_weight: float = 0.0,
        weakfp_sampler: Optional[WeakFPSampler] = None,
        weakfp_every: int = 1,
        g1_net_for_fp: Optional[nn.Module] = None,
        # scalers for RAW<->SCALED
        X_mu_g1: Optional[torch.Tensor] = None,
        X_std_g1: Optional[torch.Tensor] = None,
        Y_mu_g1: Optional[torch.Tensor] = None,
        Y_std_g1: Optional[torch.Tensor] = None,
        X_mu_g2: Optional[torch.Tensor] = None,
        X_std_g2: Optional[torch.Tensor] = None,
        Y_mu_g2: Optional[torch.Tensor] = None,
        Y_std_g2: Optional[torch.Tensor] = None,
        dt: float = 0.02,
    ):
        self.nx, self.nu = nx, nu
        self.net = MLP(in_dim=nx + nu, out_dim=nx, hidden_dim=hidden, num_layers=layers).to(device)
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        # weak-FP
        self.weakfp_weight = float(weakfp_weight)
        self.weakfp_sampler = weakfp_sampler
        self.weakfp_every = max(1, int(weakfp_every))
        self.g1_net_for_fp = g1_net_for_fp
        self.X_mu_g1, self.X_std_g1, self.Y_mu_g1, self.Y_std_g1 = X_mu_g1, X_std_g1, Y_mu_g1, Y_std_g1
        self.X_mu_g2, self.X_std_g2, self.Y_mu_g2, self.Y_std_g2 = X_mu_g2, X_std_g2, Y_mu_g2, Y_std_g2
        self.dt = dt

    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> Tuple[nn.Module, Dict[str, float]]:
        (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = SplitHelper.split(X, Y)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        mse = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        stale = 0

        def run_epoch(Xd: torch.Tensor, Yd: torch.Tensor, train: bool) -> float:
            self.net.train(mode=train)
            total, count = 0.0, 0
            N = Xd.shape[0]
            perm = torch.randperm(N)
            for i in range(0, N, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = Xd[idx].to(device)
                yb = Yd[idx].to(device)
                if train:
                    opt.zero_grad()
                yp = self.net(xb)
                loss = mse(yp, yb)
                if (
                    train
                    and self.weakfp_sampler is not None
                    and self.g1_net_for_fp is not None
                    and self.weakfp_weight > 0.0
                    and ((i // self.batch_size) % self.weakfp_every == 0)
                ):
                    Xk_np, Xk1_np = self.weakfp_sampler.sample_pair()
                    fp_pen = weak_fp_penalty(
                        self.g1_net_for_fp,
                        self.net,
                        Xk_np,
                        Xk1_np,
                        self.dt,
                        self.X_mu_g1,
                        self.X_std_g1,
                        self.Y_mu_g1,
                        self.Y_std_g1,
                        self.X_mu_g2,
                        self.X_std_g2,
                        self.Y_mu_g2,
                        self.Y_std_g2,
                    )
                    loss = loss + self.weakfp_weight * torch.as_tensor(fp_pen, device=loss.device)
                if train:
                    loss.backward()
                    opt.step()
                total += loss.item() * xb.shape[0]
                count += xb.shape[0]
            return total / max(count, 1)

        for ep in range(self.epochs):
            tr = run_epoch(Xtr, Ytr, True)
            va = run_epoch(Xva, Yva, False)
            if va < best_val - 1e-6:
                best_val = va
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if (ep + 1) % 100 == 0:
                print(f"[g2] epoch {ep+1}: train={tr:.6f}, val={va:.6f}, best={best_val:.6f}")
            if stale >= self.patience:
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        with torch.no_grad():
            te = nn.MSELoss()(self.net(Xte.to(device)), Yte.to(device)).item()
        return self.net, {"val_loss": best_val, "test_loss": te}






# ------------------------------------------------------------
# Example pipeline
# ------------------------------------------------------------

def main():
    seed_everything(0)

    # ---- data generation params
    dt = 0.02
    nsteps_total = 2000
    nsteps_per_batch = 50
    batch_size = 8
    experiments = 64
    sigma = 0.10

    # ---- build MC data (VDP)
    builder = MCDataBuilder(
        system_cls=VanDerPol,
        dt=dt,
        nsteps_total=nsteps_total,
        nsteps_per_batch=nsteps_per_batch,
        experiments=experiments,
        batch_size=batch_size,
        sigma=sigma,
        seed=0,
    )
    train_data, train_loader, dev_data, dev_loader = builder.build()

    train_batches = train_data

    nx, nu, nw = 2, 0, 2
    ut_params = UTParams(alpha=1.0, beta=0.0, kappa=0.0)

    # ---- Prepare g1 (drift)
    g1_pack = prep_g1_from_batches(
        batches=train_batches, dt=dt, nx=nx, nu=nu, nw=nw, ut_params=ut_params
    )
    X_g1, Y_g1 = g1_pack["X"], g1_pack["Y"]
    X_mu_g1, X_std_g1 = g1_pack["X_mu"], g1_pack["X_std"]
    Y_mu_g1, Y_std_g1 = g1_pack["Y_mu"], g1_pack["Y_std"]
    Wm, Wc = g1_pack["Wm"], g1_pack["Wc"]

    # ---- Train g1
    g1_trainer = DriftTrainer(nx=nx, nu=nu, nw=nw, Wm=Wm, hidden=128, layers=3, lr=1e-4, epochs=500, batch_size=256, patience=100)
    g1_net, g1_stats = g1_trainer.fit(X_g1, Y_g1)
    print("[g1] best val:", g1_stats["val_loss"], " test:", g1_stats["test_loss"])

    # ---- Prepare g2 (diffusion) targets
    g2_pack = prep_g2_from_batches(
        g1_net=g1_net,
        batches=train_batches,
        dt=dt,
        nx=nx,
        nu=nu,
        nw=nw,
        ut_params=ut_params,
        X_mu=X_mu_g1,
        X_std=X_std_g1,
        Y_mu=Y_mu_g1,
        Y_std=Y_std_g1,
    )
    X_g2, Y_g2 = g2_pack["X"], g2_pack["Y"]

    # ---- Train g2
    g2_trainer = DiffusionTrainer(nx=nx, nu=nu, hidden=128, layers=3, lr=1e-4, epochs=500, batch_size=256, patience=100)
    g2_net, g2_stats = g2_trainer.fit(X_g2, Y_g2)
    print("[g2] best val:", g2_stats["val_loss"], " test:", g2_stats["test_loss"])
