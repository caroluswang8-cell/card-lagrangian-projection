"""
PyTorch dam-break CLPINN with learnable finite-step pressure-action placement theta.

This file is a cleaned, dam-break-oriented version of the user's TensorFlow damBreak
projection script and PyTorch theta-selection script.  It keeps the same core idea:

    terminal anchoring:  div_{n+1}(u* - dt g_theta) = 0
    pressure placement: g_theta = grad_{n+theta} p_theta
    scalar structure selection: theta = sigmoid(eta) in (theta_min, theta_max)

The code is intended as a reproducible research script.  It still expects the user's
initialization module to provide damBreak_twoSets(testCase).  It saves .mat files in a
format close to the original scripts.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.io
import torch
import torch.nn as nn

try:
    import initialzation01 as init  # user's PyTorch-side spelling
except ImportError:  # fallback to user's TensorFlow-side spelling
    import initialization1 as init


torch.set_default_dtype(torch.float32)
torch.manual_seed(1234)
np.random.seed(1234)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def as_col(a: np.ndarray) -> np.ndarray:
    return np.asarray(a).reshape(-1, 1)


def idx_array(a) -> np.ndarray:
    if a is None:
        return np.array([], dtype=np.int64)
    out = np.asarray(a).astype(np.int64).reshape(-1)
    return out


def mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_mat(path: Path, **kwargs) -> None:
    mkdir(path.parent)
    scipy.io.savemat(str(path), kwargs)


def load_mat(path: Path) -> Dict:
    return scipy.io.loadmat(str(path))


def to_torch(x, requires_grad: bool = False) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
    if requires_grad:
        t = t.clone().detach().requires_grad_(True)
    return t


@dataclass
class RunConfig:
    test_case: str = "damBreak"
    base_dir: str = "./outputs"
    dt: float = 4.0e-3
    n_steps: int = 150
    rho: float = 997.0
    gravity_y: float = -9.8
    layers: Tuple[int, ...] = (2, 50, 50, 50, 1)
    adam_A: int = 3000
    lbfgs_A: int = 500
    adam_B: int = 1000
    lbfgs_B: int = 0
    lr_p: float = 5.0e-4
    lr_theta_multiplier: float = 5.0
    lambda_work: float = 1.0e-3
    w_free_surface: float = 5.0e5
    w_left_wall: float = 5.0e3
    w_bottom_wall: float = 5.0e3
    theta_min: float = 0.02
    theta_max: float = 0.98
    det_floor: float = 1.0e-6
    picard_iters: int = 2
    warm_start: bool = True
    partial_reset_every: int = 6

    @property
    def case_dir(self) -> Path:
        return Path(self.base_dir) / f"{self.test_case}_theta_torch"

    @property
    def aux_dir(self) -> Path:
        return Path(self.base_dir) / f"{self.test_case}0_theta_torch"

    @property
    def fig_dir(self) -> Path:
        return Path(self.base_dir) / "figures" / f"{self.test_case}_theta_torch"

    @property
    def ckpt_dir(self) -> Path:
        return self.case_dir / "ckpt"


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, layers: Tuple[int, ...], lb: np.ndarray, ub: np.ndarray):
        super().__init__()
        self.layers_cfg = layers
        self.register_buffer("lb", torch.as_tensor(lb, dtype=torch.float32))
        self.register_buffer("ub", torch.as_tensor(ub, dtype=torch.float32))
        self.activation = nn.Tanh()
        self.linears = nn.ModuleList([
            nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)
        ])
        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.lb) / (self.ub - self.lb + 1.0e-12)
        a = x
        for layer in self.linears[:-1]:
            a = self.activation(layer(a))
        return self.linears[-1](a)

    def reset_last_layers(self, n_last: int = 2) -> None:
        n = len(self.linears)
        n_last = max(1, min(n_last, n))
        for layer in self.linears[n - n_last:]:
            nn.init.xavier_normal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)


# -----------------------------------------------------------------------------
# Theta-selective terminal projection model
# -----------------------------------------------------------------------------

class ThetaDamBreakProjection(nn.Module):
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        u_old: np.ndarray,
        u_star: np.ndarray,
        rho: np.ndarray,
        Ugrad_star: np.ndarray,
        Fstar: np.ndarray,
        id_free_surface: np.ndarray,
        id_wall_left: np.ndarray,
        id_wall_bottom: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        cfg: RunConfig,
        theta_init: float = 0.5,
    ):
        super().__init__()
        self.cfg = cfg
        self.dt = torch.tensor(cfg.dt, dtype=torch.float32, device=DEVICE)
        self.gy = torch.tensor(cfg.gravity_y, dtype=torch.float32, device=DEVICE)

        self.x = to_torch(as_col(x), requires_grad=True)
        self.y = to_torch(as_col(y), requires_grad=True)
        self.u_old = to_torch(u_old, requires_grad=False)      # columns: ux, uy
        self.u_star = to_torch(u_star, requires_grad=False)    # columns: ux*, uy*
        self.rho = to_torch(as_col(rho), requires_grad=False)

        # Ugrad_star columns: u_x,x, u_x,y, u_y,x, u_y,y wrt reference X
        self.Ugrad_star = to_torch(Ugrad_star, requires_grad=False)
        # Fstar columns: x_x, x_y, y_x, y_y for predictor geometry
        self.Fstar = to_torch(Fstar, requires_grad=False)

        self.id_fs = idx_array(id_free_surface)
        self.id_left = idx_array(id_wall_left)
        self.id_bottom = idx_array(id_wall_bottom)

        self.dnn = MLP(cfg.layers, lb, ub).to(DEVICE)

        s = (theta_init - cfg.theta_min) / (cfg.theta_max - cfg.theta_min)
        s = float(np.clip(s, 1e-6, 1 - 1e-6))
        eta0 = math.log(s / (1 - s))
        self.theta_raw = nn.Parameter(torch.tensor(eta0, dtype=torch.float32, device=DEVICE))

        self.iter = 0

    def theta(self) -> torch.Tensor:
        s = torch.sigmoid(self.theta_raw)
        return self.cfg.theta_min + (self.cfg.theta_max - self.cfg.theta_min) * s

    @staticmethod
    def grad_scalar(f: torch.Tensor, x: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
        return torch.autograd.grad(
            f, x, grad_outputs=torch.ones_like(f), create_graph=create_graph,
            retain_graph=True, allow_unused=False
        )[0]

    def pressure_derivatives(self, X: torch.Tensor, Y: torch.Tensor):
        XY = torch.cat([X, Y], dim=1)
        p = self.dnn(XY)[:, 0:1]
        pX = self.grad_scalar(p, X)
        pY = self.grad_scalar(p, Y)
        pXX = self.grad_scalar(pX, X)
        pXY = self.grad_scalar(pX, Y)
        pYX = pXY
        pYY = self.grad_scalar(pY, Y)
        return p, pX, pY, pXX, pXY, pYX, pYY

    @staticmethod
    def inv2x2(F11, F12, F21, F22, det_floor: float = 1e-6):
        det = F11 * F22 - F12 * F21
        abs_det = det.abs()
        sgn = torch.where(det >= 0, torch.ones_like(det), -torch.ones_like(det))
        det_safe = torch.where(abs_det < det_floor, sgn * det_floor, det)
        a11 = F22 / det_safe
        a12 = -F12 / det_safe
        a21 = -F21 / det_safe
        a22 = F11 / det_safe
        det_pen = torch.mean(torch.relu(det_floor - abs_det) ** 2)
        return a11, a12, a21, a22, det_pen

    @staticmethod
    def grad_from_A(a11, a12, a21, a22, pX, pY):
        # grad_cfg p = A^T grad_X p
        gx = a11 * pX + a21 * pY
        gy = a12 * pX + a22 * pY
        return gx, gy

    def get_A_theta(self, theta, Fstar, pX, pY, pXX, pXY, pYX, pYY):
        """Build A_{n+theta}=F_{n+theta}^{-1} by Picard iterations.

        A_n is taken as identity in this reduced implementation, matching the
        simplified structure used in the uploaded PyTorch theta code.
        """
        F11s, F12s, F21s, F22s = Fstar
        ones = torch.ones_like(F11s)
        zeros = torch.zeros_like(F11s)
        a11, a12, a21, a22 = ones, zeros, zeros, ones

        dt2 = self.dt * self.dt
        coef = 0.5 * theta * theta * dt2
        det_penalty = torch.zeros((), device=DEVICE)

        for _ in range(max(1, int(self.cfg.picard_iters))):
            # frozen-A approximation of d(A^T grad p)/dX
            gx_X = a11 * pXX + a21 * pYX
            gx_Y = a11 * pXY + a21 * pYY
            gy_X = a12 * pXX + a22 * pYX
            gy_Y = a12 * pXY + a22 * pYY

            F11 = (1 - theta) * 1.0 + theta * F11s - coef * gx_X
            F12 = (1 - theta) * 0.0 + theta * F12s - coef * gx_Y
            F21 = (1 - theta) * 0.0 + theta * F21s - coef * gy_X
            F22 = (1 - theta) * 1.0 + theta * F22s - coef * gy_Y
            a11, a12, a21, a22, det_pen = self.inv2x2(F11, F12, F21, F22, self.cfg.det_floor)
            det_penalty = det_penalty + det_pen

        return (a11, a12, a21, a22), det_penalty

    def build_A_n1(self, Fstar, gx_X, gx_Y, gy_X, gy_Y):
        F11s, F12s, F21s, F22s = Fstar
        dt2 = self.dt * self.dt
        # terminal geometry: x_{n+1}=x_star - 0.5 dt^2 g_theta
        F11 = F11s - 0.5 * dt2 * gx_X
        F12 = F12s - 0.5 * dt2 * gx_Y
        F21 = F21s - 0.5 * dt2 * gy_X
        F22 = F22s - 0.5 * dt2 * gy_Y
        return self.inv2x2(F11, F12, F21, F22, self.cfg.det_floor)

    def operators(self, theta_detach: bool = False):
        p, pX, pY, pXX, pXY, pYX, pYY = self.pressure_derivatives(self.x, self.y)
        theta = self.theta()
        if theta_detach:
            theta = theta.detach()

        Fstar = (
            self.Fstar[:, 0:1], self.Fstar[:, 1:2],
            self.Fstar[:, 2:3], self.Fstar[:, 3:4]
        )
        Atheta, det_pen_theta = self.get_A_theta(theta, Fstar, pX.detach(), pY.detach(),
                                                 pXX.detach(), pXY.detach(), pYX.detach(), pYY.detach())
        a11, a12, a21, a22 = Atheta

        gx, gy = self.grad_from_A(a11, a12, a21, a22, pX, pY)

        # frozen-A derivative of g_theta
        gx_X = a11 * pXX + a21 * pYX
        gx_Y = a11 * pXY + a21 * pYY
        gy_X = a12 * pXX + a22 * pYX
        gy_Y = a12 * pXY + a22 * pYY

        An1, det_pen_n1 = self.build_A_n1(Fstar, gx_X, gx_Y, gy_X, gy_Y)
        b11, b12, b21, b22 = An1

        # LHS: div_{n+1}(grad_{n+theta} p)
        lap_placed = b11 * gx_X + b21 * gx_Y + b12 * gy_X + b22 * gy_Y

        Uxx = self.Ugrad_star[:, 0:1]
        Uxy = self.Ugrad_star[:, 1:2]
        Uyx = self.Ugrad_star[:, 2:3]
        Uyy = self.Ugrad_star[:, 3:4]
        # RHS numerator: div_{n+1}(u*)
        div_star = b11 * Uxx + b21 * Uxy + b12 * Uyx + b22 * Uyy

        det_pen = det_pen_theta + det_pen_n1
        return {
            "p": p,
            "gx": gx,
            "gy": gy,
            "gx_X": gx_X,
            "gx_Y": gx_Y,
            "gy_X": gy_X,
            "gy_Y": gy_Y,
            "lap_placed": lap_placed,
            "div_star": div_star,
            "A_n1": An1,
            "det_pen": det_pen,
        }

    def boundary_losses(self, ops: Dict[str, torch.Tensor]):
        L_fs = torch.zeros((), device=DEVICE)
        L_left = torch.zeros((), device=DEVICE)
        L_bottom = torch.zeros((), device=DEVICE)

        p = ops["p"]
        gx = ops["gx"]
        gy = ops["gy"]
        if self.id_fs.size:
            idx = torch.as_tensor(self.id_fs, dtype=torch.long, device=DEVICE)
            L_fs = torch.mean(p[idx] ** 2)
        if self.id_left.size:
            idx = torch.as_tensor(self.id_left, dtype=torch.long, device=DEVICE)
            # left wall: normal pressure acceleration cancels normal predicted penetration.
            # This reproduces the previous simplified Neumann setting grad_p_x=0.
            L_left = torch.mean(gx[idx] ** 2)
        if self.id_bottom.size:
            idx = torch.as_tensor(self.id_bottom, dtype=torch.long, device=DEVICE)
            # bottom wall: old TensorFlow code used grad_p_y + 9.8 = 0.
            L_bottom = torch.mean((gy[idx] - self.gy) ** 2)
        return L_fs, L_left, L_bottom

    def loss_parts(self, stage: str):
        ops = self.operators(theta_detach=(stage == "A"))
        r_pde = ops["div_star"] / self.dt - ops["lap_placed"]
        L_pde = torch.mean(r_pde ** 2)
        L_fs, L_left, L_bottom = self.boundary_losses(ops)

        ux_star = self.u_star[:, 0:1]
        uy_star = self.u_star[:, 1:2]
        gx = ops["gx"]
        gy = ops["gy"]
        # pressure should be a constraint correction; in the gravity predictor split,
        # the pressure correction is treated as no-work in the reduced scalar diagnostic.
        dEp = torch.sum(
            -self.dt * (ux_star * gx + uy_star * gy)
            + 0.5 * self.dt * self.dt * (gx * gx + gy * gy)
        )
        kinetic_scale = torch.sum(0.5 * (ux_star * ux_star + uy_star * uy_star)).detach() + 1.0e-12
        L_work = (dEp / kinetic_scale) ** 2

        return {
            "L_pde": L_pde,
            "L_fs": L_fs,
            "L_left": L_left,
            "L_bottom": L_bottom,
            "L_work": L_work,
            "det_pen": ops["det_pen"],
        }

    def total_loss(self, stage: str):
        lp = self.loss_parts(stage)
        L_bc = (
            self.cfg.w_free_surface * lp["L_fs"]
            + self.cfg.w_left_wall * lp["L_left"]
            + self.cfg.w_bottom_wall * lp["L_bottom"]
        )
        if stage == "A":
            total = lp["L_pde"] + L_bc + 1.0e-3 * lp["det_pen"]
        elif stage == "B":
            total = lp["L_pde"] + L_bc + self.cfg.lambda_work * lp["L_work"] + 1.0e-3 * lp["det_pen"]
        else:
            raise ValueError(stage)
        return total, lp

    def train_stage_adam(self, stage: str, n_steps: int) -> None:
        if n_steps <= 0:
            return
        if stage == "A":
            for p in self.dnn.parameters():
                p.requires_grad_(True)
            self.theta_raw.requires_grad_(False)
            params = [{"params": self.dnn.parameters(), "lr": self.cfg.lr_p}]
        else:
            for p in self.dnn.parameters():
                p.requires_grad_(True)
            self.theta_raw.requires_grad_(True)
            params = [
                {"params": self.dnn.parameters(), "lr": 0.2 * self.cfg.lr_p},
                {"params": [self.theta_raw], "lr": self.cfg.lr_p * self.cfg.lr_theta_multiplier},
            ]
        opt = torch.optim.Adam(params)
        self.train()
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            loss, lp = self.total_loss(stage)
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss in Adam-{stage}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.dnn.parameters()) + [self.theta_raw], 10.0)
            opt.step()
            if self.iter % 200 == 0:
                print(
                    f"[Adam-{stage}] iter={self.iter:06d} loss={loss.item():.3e} "
                    f"Lpde={lp['L_pde'].item():.2e} Lwork={lp['L_work'].item():.2e} "
                    f"theta={self.theta().item():.4f}"
                )
            self.iter += 1

    def train_stage_lbfgs(self, stage: str, max_iter: int) -> None:
        if max_iter <= 0:
            return
        if stage == "A":
            for p in self.dnn.parameters():
                p.requires_grad_(True)
            self.theta_raw.requires_grad_(False)
            params = list(self.dnn.parameters())
        else:
            for p in self.dnn.parameters():
                p.requires_grad_(True)
            self.theta_raw.requires_grad_(True)
            params = list(self.dnn.parameters()) + [self.theta_raw]
        opt = torch.optim.LBFGS(params, lr=0.5, max_iter=max_iter, max_eval=max_iter,
                                history_size=50, tolerance_grad=1e-12,
                                tolerance_change=1e-12, line_search_fn="strong_wolfe")
        state = {"n": 0}

        def closure():
            opt.zero_grad(set_to_none=True)
            loss, lp = self.total_loss(stage)
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss in LBFGS-{stage}")
            loss.backward()
            state["n"] += 1
            if state["n"] % 50 == 0:
                print(
                    f"[LBFGS-{stage}] closure={state['n']:05d} loss={loss.item():.3e} "
                    f"Lpde={lp['L_pde'].item():.2e} Lwork={lp['L_work'].item():.2e} "
                    f"theta={self.theta().item():.4f}"
                )
            return loss

        opt.step(closure)

    def fit(self):
        self.train_stage_adam("A", self.cfg.adam_A)
        self.train_stage_lbfgs("A", self.cfg.lbfgs_A)
        self.train_stage_adam("B", self.cfg.adam_B)
        self.train_stage_lbfgs("B", self.cfg.lbfgs_B)

    def predict_step(self) -> Dict[str, np.ndarray]:
        self.eval()
        # no torch.no_grad(): spatial derivatives are needed
        ops = self.operators(theta_detach=False)
        gx = ops["gx"]
        gy = ops["gy"]
        ux_new = self.u_star[:, 0:1] - self.dt * gx
        uy_new = self.u_star[:, 1:2] - self.dt * gy

        # enforce simple wall velocities for robust dam-break rollout
        if self.id_left.size:
            idx = torch.as_tensor(self.id_left, dtype=torch.long, device=DEVICE)
            ux_new[idx] = 0.0
        if self.id_bottom.size:
            idx = torch.as_tensor(self.id_bottom, dtype=torch.long, device=DEVICE)
            uy_new[idx] = 0.0

        x_new = self.x.detach() + 0.5 * self.dt * (self.u_old[:, 0:1] + ux_new.detach())
        y_new = self.y.detach() + 0.5 * self.dt * (self.u_old[:, 1:2] + uy_new.detach())

        # approximate updated velocity gradients wrt current coordinates
        gx_X, gx_Y, gy_X, gy_Y = ops["gx_X"], ops["gx_Y"], ops["gy_X"], ops["gy_Y"]
        Uxx_star = self.Ugrad_star[:, 0:1]
        Uxy_star = self.Ugrad_star[:, 1:2]
        Uyx_star = self.Ugrad_star[:, 2:3]
        Uyy_star = self.Ugrad_star[:, 3:4]
        Uxx_new = Uxx_star - self.dt * gx_X
        Uxy_new = Uxy_star - self.dt * gx_Y
        Uyx_new = Uyx_star - self.dt * gy_X
        Uyy_new = Uyy_star - self.dt * gy_Y

        a11, a12, a21, a22 = ops["A_n1"]
        div_new = a11 * Uxx_new + a21 * Uxy_new + a12 * Uyx_new + a22 * Uyy_new

        dt2 = self.dt * self.dt
        F11s = self.Fstar[:, 0:1]
        F12s = self.Fstar[:, 1:2]
        F21s = self.Fstar[:, 2:3]
        F22s = self.Fstar[:, 3:4]
        F11_new = F11s - 0.5 * dt2 * gx_X
        F12_new = F12s - 0.5 * dt2 * gx_Y
        F21_new = F21s - 0.5 * dt2 * gy_X
        F22_new = F22s - 0.5 * dt2 * gy_Y

        return {
            "x": x_new.cpu().numpy(),
            "y": y_new.cpu().numpy(),
            "ux": ux_new.detach().cpu().numpy(),
            "uy": uy_new.detach().cpu().numpy(),
            "p": ops["p"].detach().cpu().numpy(),
            "gx": gx.detach().cpu().numpy(),
            "gy": gy.detach().cpu().numpy(),
            "div": div_new.detach().cpu().numpy(),
            "Uxx": Uxx_new.detach().cpu().numpy(),
            "Uxy": Uxy_new.detach().cpu().numpy(),
            "Uyx": Uyx_new.detach().cpu().numpy(),
            "Uyy": Uyy_new.detach().cpu().numpy(),
            "F11": F11_new.detach().cpu().numpy(),
            "F12": F12_new.detach().cpu().numpy(),
            "F21": F21_new.detach().cpu().numpy(),
            "F22": F22_new.detach().cpu().numpy(),
            "theta": np.array([[self.theta().detach().cpu().item()]], dtype=np.float32),
        }


# -----------------------------------------------------------------------------
# Data initialization and rollout
# -----------------------------------------------------------------------------

def parse_dambreak_initialization(result):
    """Support both old and simplified damBreak_twoSets return signatures."""
    if len(result) == 11:
        id_same, id_free_x, id_u1_x, id_free_y, id_u1_y, id_free_p, id_u1_p, x, y, exact, id_free = result
    elif len(result) == 4:
        x, y, id_u1_p, exact = result
        n = len(x)
        id_same = np.arange(n, dtype=np.int64)
        id_free_x = id_free_y = id_free_p = id_free = id_same.copy()
        id_u1_x = np.array([], dtype=np.int64)
        id_u1_y = np.array([], dtype=np.int64)
    else:
        raise ValueError("Unsupported damBreak_twoSets return signature")

    x = as_col(x)
    y = as_col(y)
    exact = np.asarray(exact)
    if exact.shape[0] == 3 and exact.shape[1] == len(x):
        u0 = exact.T
    else:
        u0 = exact.reshape(len(x), -1)
    if u0.shape[1] < 3:
        u0 = np.pad(u0, ((0, 0), (0, 3 - u0.shape[1])), mode="constant")
    return {
        "id_same": idx_array(id_same),
        "id_free_x": idx_array(id_free_x),
        "id_u1_x": idx_array(id_u1_x),
        "id_free_y": idx_array(id_free_y),
        "id_u1_y": idx_array(id_u1_y),
        "id_free_p": idx_array(id_free_p),
        "id_u1_p": idx_array(id_u1_p),
        "id_free": idx_array(id_free),
        "x": x,
        "y": y,
        "u0": u0[:, :3],
    }


def save_boundary(path: Path, ids: Dict[str, np.ndarray]) -> None:
    save_mat(path,
             id_same=ids.get("id_same", np.array([], dtype=np.int64)),
             id_u1_x=ids.get("id_u1_x", np.array([], dtype=np.int64)),
             id_u1_y=ids.get("id_u1_y", np.array([], dtype=np.int64)),
             id_u1_p=ids.get("id_u1_p", np.array([], dtype=np.int64)),
             id_free_x=ids.get("id_free_x", np.array([], dtype=np.int64)),
             id_free_y=ids.get("id_free_y", np.array([], dtype=np.int64)),
             id_free_p=ids.get("id_free_p", np.array([], dtype=np.int64)),
             id_free=ids.get("id_free", np.array([], dtype=np.int64)))


def initialize_run(cfg: RunConfig) -> None:
    mkdir(cfg.case_dir)
    mkdir(cfg.aux_dir)
    mkdir(cfg.fig_dir)
    mkdir(cfg.ckpt_dir)
    data = parse_dambreak_initialization(init.damBreak_twoSets(cfg.test_case))
    x, y, u0 = data["x"], data["y"], data["u0"]
    rho = np.full((len(x), 1), cfg.rho, dtype=np.float32)

    IC = np.concatenate([x, y, u0, rho], axis=1)
    save_mat(cfg.case_dir / "IC_t0.mat", IC=IC)
    save_boundary(cfg.case_dir / "BC_t0.mat", data)

    # Prepare predictor state for the first pressure solve.
    ux0 = u0[:, 0:1]
    uy0 = u0[:, 1:2]
    ux_star = ux0.copy()
    uy_star = uy0 + cfg.gravity_y * cfg.dt
    x_star = x + 0.5 * cfg.dt * (ux0 + ux_star)
    y_star = y + 0.5 * cfg.dt * (uy0 + uy_star)

    z = np.zeros_like(x)
    o = np.ones_like(x)
    div0 = z.copy()
    p0 = z.copy()
    state = np.concatenate([
        ux0, uy0, div0, x_star, y_star,
        z, z, ux_star, uy_star, p0,
        z, z, o, z, z, o,
        z, z,
    ], axis=1)
    save_mat(cfg.aux_dir / "IC_p0_t0.mat", IC=state)
    print(f"Initialized {cfg.test_case} in {cfg.case_dir}")


def read_ids(BC: Dict) -> Dict[str, np.ndarray]:
    return {
        "id_same": idx_array(BC.get("id_same")),
        "id_u1_x": idx_array(BC.get("id_u1_x")),
        "id_u1_y": idx_array(BC.get("id_u1_y")),
        "id_u1_p": idx_array(BC.get("id_u1_p")),
        "id_free_x": idx_array(BC.get("id_free_x")),
        "id_free_y": idx_array(BC.get("id_free_y")),
        "id_free_p": idx_array(BC.get("id_free_p")),
        "id_free": idx_array(BC.get("id_free")),
    }


def run_step(cfg: RunConfig, t_step: int) -> None:
    IC = load_mat(cfg.case_dir / f"IC_t{t_step - 1}.mat")["IC"]
    BC = read_ids(load_mat(cfg.case_dir / f"BC_t{t_step - 1}.mat"))
    state = load_mat(cfg.aux_dir / f"IC_p0_t{t_step - 1}.mat")["IC"]

    x = as_col(IC[:, 0])
    y = as_col(IC[:, 1])
    u_old_full = IC[:, 2:5]
    rho = as_col(IC[:, 5]) if IC.shape[1] > 5 else np.full((len(x), 1), cfg.rho, dtype=np.float32)
    u_old = u_old_full[:, 0:2]

    ux_old = u_old[:, 0:1]
    uy_old = u_old[:, 1:2]
    ux_star = ux_old.copy()
    uy_star = uy_old + cfg.gravity_y * cfg.dt
    u_star = np.concatenate([ux_star, uy_star], axis=1)

    # Previous-step stored gradients, used as predictor deformation data.
    Ugrad_star = np.concatenate([
        as_col(state[:, 10]), as_col(state[:, 5]), as_col(state[:, 6]), as_col(state[:, 11])
    ], axis=1)
    Fstar = np.concatenate([
        as_col(state[:, 12]), as_col(state[:, 13]), as_col(state[:, 14]), as_col(state[:, 15])
    ], axis=1)

    lb = np.array([np.min(x), np.min(y)], dtype=np.float32)
    ub = np.array([np.max(x), np.max(y)], dtype=np.float32)
    # avoid zero span during early compact states
    ub = np.maximum(ub, lb + 1e-6)

    model = ThetaDamBreakProjection(
        x=x, y=y, u_old=u_old, u_star=u_star, rho=rho,
        Ugrad_star=Ugrad_star, Fstar=Fstar,
        id_free_surface=BC["id_u1_p"], id_wall_left=BC["id_u1_x"], id_wall_bottom=BC["id_u1_y"],
        lb=lb, ub=ub, cfg=cfg, theta_init=0.5,
    )

    ckpt_last = cfg.ckpt_dir / "last.pt"
    if cfg.warm_start and t_step > 1 and ckpt_last.exists():
        model.dnn.load_state_dict(torch.load(str(ckpt_last), map_location=DEVICE), strict=True)
        print(f"[ckpt] warm-start {ckpt_last}")
        if cfg.partial_reset_every > 0 and ((t_step - 1) % cfg.partial_reset_every == 0):
            model.dnn.reset_last_layers(n_last=2)
            print(f"[ckpt] partial reset at step {t_step}")

    t0 = time.time()
    model.fit()
    torch.save(model.dnn.state_dict(), str(ckpt_last))
    out = model.predict_step()
    print(f"step={t_step} theta={out['theta'][0,0]:.4f} elapsed={time.time() - t0:.2f}s")

    # Save IC_t: x,y,ux,uy,p,rho
    u_new_full = np.zeros((len(x), 3), dtype=np.float32)
    u_new_full[:, 0:1] = out["ux"]
    u_new_full[:, 1:2] = out["uy"]
    u_new_full[:, 2:3] = out["p"]
    IC_next = np.concatenate([out["x"], out["y"], u_new_full, rho], axis=1)
    save_mat(cfg.case_dir / f"IC_t{t_step}.mat", IC=IC_next, theta=out["theta"])
    save_boundary(cfg.case_dir / f"BC_t{t_step}.mat", BC)

    # Save projection auxiliary state with old column convention.
    state_next = np.concatenate([
        ux_old, uy_old, out["div"], out["x"], out["y"],
        out["Uxy"], out["Uyx"], ux_star, uy_star, out["p"],
        out["Uxx"], out["Uyy"], out["F11"], out["F12"], out["F21"], out["F22"],
        out["gx"], out["gy"],
    ], axis=1)
    save_mat(cfg.aux_dir / f"IC_p0_t{t_step}.mat", IC=state_next, theta=out["theta"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="./outputs")
    parser.add_argument("--test-case", default="damBreak")
    parser.add_argument("--dt", type=float, default=4.0e-3)
    parser.add_argument("--n-steps", type=int, default=150)
    parser.add_argument("--lambda-work", type=float, default=1.0e-3)
    parser.add_argument("--adam-A", type=int, default=3000)
    parser.add_argument("--lbfgs-A", type=int, default=500)
    parser.add_argument("--adam-B", type=int, default=1000)
    parser.add_argument("--lbfgs-B", type=int, default=0)
    parser.add_argument("--init-only", action="store_true")
    args = parser.parse_args()

    cfg = RunConfig(
        test_case=args.test_case,
        base_dir=args.base_dir,
        dt=args.dt,
        n_steps=args.n_steps,
        lambda_work=args.lambda_work,
        adam_A=args.adam_A,
        lbfgs_A=args.lbfgs_A,
        adam_B=args.adam_B,
        lbfgs_B=args.lbfgs_B,
    )

    initialize_run(cfg)
    if args.init_only:
        return
    for step in range(1, cfg.n_steps + 1):
        run_step(cfg, step)


if __name__ == "__main__":
    main()
