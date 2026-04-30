import torch
import torch.autograd as autograd  # computation graph
from torch import Tensor  # tensor node in the computation graph
import torch.nn as nn  # neural networks
import torch.optim as optim  # optimizers e.g. gradient descent, ADAM, etc.
import torch.nn.functional as F
from typing import Dict
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.ticker
from sklearn.model_selection import train_test_split
import initialzation01 as init
import numpy as np
import time
import os
# from pyDOE import lhs  # Latin Hypercube Sampling
import scipy.io
from collections import OrderedDict
import math
# Set default dtype to float32
torch.set_default_dtype(torch.float)

# PyTorch random number generator
torch.manual_seed(1234)

# Random number generators in other libraries
np.random.seed(1234)

# Device configuration
device_count = torch.cuda.device_count()
print(f"Available CUDA devices: {device_count}")
if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.cuda.set_device(0)
else:
    device = torch.device('cpu')
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#

print(device)


#
# if device == 'cuda':
#     print(torch.cuda.get_device_name())

def plot(x, y, U_plot, filename, testCase, t_step):
    '''Generic formatting'''
    lb = np.array([0.25, 0.25])
    ub = np.array([0.75, 0.75])
    cbformat = ticker.ScalarFormatter()  # create the formatter
    cbformat.set_powerlimits((0, 1))

    f, ax = plt.subplots(1)
    ax.set_aspect('equal', adjustable='box')
    plt.scatter(x, y, c=U_plot, cmap='RdBu_r', s=0.5)
    plt.xlabel(r'$x$', fontsize=20)
    plt.ylabel(r'$y$', fontsize=20)

    cb = plt.colorbar(format=cbformat)

    if (filename == 'pressure_t'):
        cb.set_label(label=r'$p$', fontsize=20)
    elif (filename == 'x-velocity_t'):
        cb.set_label(label=r'$v_x$', fontsize=20)
    elif (filename == 'y-velocity_t'):
        cb.set_label(label=r'$v_y$', fontsize=20)
    elif (filename == 'velocity_magnitude_t'):
        cb.set_label(label=r'$\|\mathbf{v}\|$', fontsize=20)
    elif (filename == 'divergence_t'):
        cb.set_label(label=r'$\|\mbox{div}\,\mathbf{v}\|$', fontsize=20)
    elif (filename == 'x-dist-net_t'):
        cb.set_label(label=r'$D_x$', fontsize=20)
    elif (filename == 'y-dist-net_t'):
        cb.set_label(label=r'$D_y$', fontsize=20)

    for l in cb.ax.yaxis.get_ticklabels():
        # l.set_weight("bold")
        l.set_fontsize(20)

    ax.tick_params(axis='both', labelsize=20)
    major_ticks = np.arange(lb[0], ub[0] + 1e-10, 0.5)
    ax.set_xticks(major_ticks)
    ax.set_yticks(major_ticks)

    plt.gcf().subplots_adjust(bottom=0.2)
    # plt.gcf().subplots_adjust(left=0.0)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 1.0, box.height])

    plt.savefig('D:/IC_BC/figures/' + testCase + '_torch/' + filename + str(t_step) + '.png')
    plt.close()


class DNN(torch.nn.Module):
    def __init__(self, layers, lb, ub):
        super(DNN, self).__init__()

        self.lb = torch.tensor(lb).float().to(device)
        self.ub = torch.tensor(ub).float().to(device)
        # parameters
        self.depth = len(layers) - 1

        # set up layer order dict
        self.activation = torch.nn.Tanh

        # layer_list = list()
        # for i in range(self.depth - 1):
        #     layer_list.append(
        #         ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1]))
        #     )
        #     layer_list.append(('activation_%d' % i, self.activation()))
        #
        # layer_list.append(
        #     ('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1]))
        # )
        # layerDict = OrderedDict(layer_list)
        #
        # # deploy layers
        # self.layers = torch.nn.Sequential(layerDict)
        self.weights, self.biases = self.initialize_nn(layers)


    def initialize_nn(self, layers):
        weights = nn.ParameterList()  # 使用 nn.ParameterList 来封装权重列表
        biases = nn.ParameterList()  # 使用 nn.ParameterList 来封装偏置列表
        num_layers = len(layers)

        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[layers[l], layers[l + 1]])
            b = torch.zeros(1, layers[l + 1], dtype=torch.float32)
            weights.append(nn.Parameter(W))  # 将 W 包装为 nn.Parameter 对象
            biases.append(nn.Parameter(b))  # 将 b 包装为 nn.Parameter 对象

        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
        return nn.Parameter(torch.randn(in_dim, out_dim) * xavier_stddev)

    def forward(self, X):
        num_layers = len(self.weights) + 1
        H = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0

        for l in range(0, num_layers - 2):
            W = self.weights[l]
            # print(W.shape)
            b = self.biases[l]
            H = torch.tanh(torch.add(torch.matmul(H, W), b))

        W = self.weights[-1]
        b = self.biases[-1]
        Y = torch.add(torch.matmul(H, W), b)
        return Y

class DNN1(nn.Module):
    def __init__(self, layers, lb, ub):
        super().__init__()
        self.layers = layers
        self.register_buffer("lb_t", torch.as_tensor(lb, dtype=torch.float32))
        self.register_buffer("ub_t", torch.as_tensor(ub, dtype=torch.float32))

        self.activation = nn.Tanh()
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
        )

        for i in range(len(layers) - 1):
            nn.init.xavier_normal_(self.linears[i].weight.data, gain=1.0)
            nn.init.zeros_(self.linears[i].bias.data)

    def forward(self, x):
        if not torch.is_tensor(x):
            x = torch.from_numpy(x)
        if x.ndim == 1:
            x = x.unsqueeze(0)

        x = x.to(device=self.lb_t.device, dtype=self.lb_t.dtype)
        a = (x - self.lb_t) / (self.ub_t - self.lb_t)

        for i in range(len(self.layers) - 2):
            a = self.activation(self.linears[i](a))

        return self.linears[-1](a)

    def reset_last_layers(self, n_last: int = 1, gain: float = 1.0):
        """
        Partially reset the last n_last Linear layers (weights+bias).
        Keep earlier layers unchanged.
        """
        n = len(self.linears)
        n_last = int(max(1, min(n_last, n)))
        for i in range(n - n_last, n):
            nn.init.xavier_normal_(self.linears[i].weight.data, gain=gain)
            nn.init.zeros_(self.linears[i].bias.data)

class FCN:

    def __init__(self, idu1_p, x, y, rho0, u0,u1, layers, dt, lb, ub, q, mu, testCase, t_step, variables_dict, id_free_p, U1_x, U1_y): #
        # id_u1_p, x, y, rho0[:], div_u0, div_u1, layers, dt, lb, ub, q, mu,
        # testCase, t_step, variables_dict, id_free_p, U1_x, U1_y
        self.testCase = testCase
        self.t_step = t_step

        # fixed and free node indices
        self.idu1_p = idu1_p

        # python list / numpy / torch 都行，这里用 torch
        # idu1_p_np = np.asarray(idu1_p, dtype=np.int64)
        # corner_ids_np = np.array([0, 30, 930, 960], dtype=np.int64)
        #
        # corner_mask = np.isin(idu1_p_np, corner_ids_np)  # bool mask
        # edge_ids = idu1_p_np[~corner_mask]
        # corner_ids_in_boundary = idu1_p_np[corner_mask]  # 顺便保留（其实就是那4个）

        # material data
        self.rho0 = torch.tensor(rho0).float().to(device)
        self.mu = mu

        # gravity acceleration
        self.b_x = 0.0
        self.b_y = -9.8

        # lower and upper bound
        # self.lb = torch.tensor(lb).float().to(device)
        # self.ub = torch.tensor(ub).float().to(device)

        # initial coordinates and solution
        self.x = x[:].flatten()[:, None]  # initial x-position
        self.y = y[:].flatten()[:, None]  # initial y-position
        # self.x00 = self.x.repeat(int(q), axis=1)
        # self.y00 = self.y.repeat(int(q), axis=1)
        self.x0 = torch.tensor(self.x, requires_grad=True).float().to(device)
        self.y0 = torch.tensor(self.y, requires_grad=True).float().to(device)
        self.u0 = torch.tensor(u0, requires_grad=False).float().to(device)
        self.u1 = torch.tensor(u1, requires_grad=False).float().to(device)
        self.U1x = torch.tensor(U1_x, requires_grad=False).float().to(device)
        self.U1y = torch.tensor(U1_y, requires_grad=False).float().to(device)


        # domain height and width for distance function
        # self.width  = np.max(x) - np.min(x)
        # self.height = np.max(y) - np.min(y)
        #
        # print('width = %.3e'  % (self.width))
        # print('height = %.3e' % (self.height))

        self.ux = u0[:, 0].flatten()[:, None]  # initial x-velocity
        self.uy = u0[:, 1].flatten()[:, None]  # initial y-velocity
        self.p = u0[:, 2].flatten()[:, None]
        self.u0_x = torch.tensor(self.ux, requires_grad=False).float().to(device)
        self.u0_y = torch.tensor(self.uy, requires_grad=False).float().to(device)
        self.p = torch.tensor(self.p, requires_grad=False).float().to(device)

        # boundary pressure
        # self.x_edge = torch.tensor(x[edge_ids].flatten()[:, None]).float().to(device)
        # self.y_edge = torch.tensor(y[edge_ids].flatten()[:, None]).float().to(device)
        #
        # self.x_cor = torch.tensor(x[corner_ids_in_boundary].flatten()[:, None]).float().to(device)
        # self.y_cor = torch.tensor(y[corner_ids_in_boundary].flatten()[:, None]).float().to(device)

        self.x1_p = torch.tensor(x[id_u1_p].flatten()[:, None]).float().to(device)
        self.y1_p = torch.tensor(y[id_u1_p].flatten()[:, None]).float().to(device)


        #        self.u1_p = u0[idu1_p, 2:3].flatten()[:, None]     # boundary solution
        #         self.u1_bc_left = x[id_u1_x].flatten()[:, None]
        #         self.v1_bc_left = y[id_u1_x].flatten()[:, None]
        #         self.u1_bc_bottom = x[id_u1_y].flatten()[:, None]
        #         self.v1_bc_bottom = y[id_u1_y].flatten()[:, None]
        #         self.u1_bc = np.vstack((self.u1_bc_left, self.u1_bc_bottom))
        #         self.v1_bc = np.vstack((self.v1_bc_left, self.v1_bc_bottom))

        # others
        self.layers = layers
        self.dt = torch.tensor(dt).float().to(device)
        self.q = torch.tensor(q).float().to(device)

        # Initialize NN

        # Load IRK weights
        # tmp = np.float32(
        #     np.loadtxt('D:/dr/code/npm-master/npm-master/NPM-Code/IRK_weights/Butcher_IRK%d.txt' % (q), ndmin=2))
        # IRK_weights = np.reshape(tmp[0:q ** 2 + q], (q + 1, q))
        # IRK_times = tmp[q ** 2 + q:]
        # self.IRK_weights = torch.tensor(IRK_weights).float().to(device)
        # self.IRK_times = torch.tensor(IRK_times).float().to(device)

        'activation function'
        self.dnn = DNN1(self.layers, lb, ub).to(device)

        self.theta_raw = nn.Parameter(torch.tensor(-0.0, device=device))  # sigmoid(0)=0.5

        # NTK/adaptive weights (EMA-smoothed)
        self.ntk_beta = 0.9
        self.ntk_eps = 1e-12
        self.w_pde = 1.0
        self.w_bc = 1.0
        self.w_bc_corner = 1.0
        self.w_work = 0.001
        self.w_gauge = 0.01
        self.picard_inner_iters = 2  # 1 或 2，建议 2
        self.theta_value = 1.0
        self.lam_p = 0.0  # 拉格朗日乘子 λ
        self.rho_p = 1.0  # 罚参数 ρ
        self.al_every = 200  # 多久更新一次 AL
        self.rho_max = 1e6
        self.al_beta = 2.0
        # geometry / self-consistency mode for A_theta
        self.A_theta_mode = "fast"  # "fast" or "true"
        self.A_theta_omega = 0.85  # relaxation
        self.A_theta_K_fast = 2
        self.A_theta_K_true = 3
        self.A_theta_mode = "fast"  # "fast" / "mid" / "true"
        self.A_theta_wls_M = 12  # 扰动点个数：8~16
        self.fd_eps = 1e-4  # 扰动半径：建议用域尺度的 1e-4~1e-3 量级
        self.A_theta_wls_K_picard = 1  # 扰动点上算Aθ时的Picard次数：1~2（越大越慢）
        self.train_theta = True
        params_net = list(self.dnn.parameters())
        params_theta = [self.theta_raw]
        # params_all = list(self.dnn.parameters()) + [self.theta_raw]
        # self.optimizer = torch.optim.LBFGS(params_all, lr=0.0005,
        #     max_iter=500000,
        #     max_eval=50000,
        #     history_size=50,
        #     tolerance_grad=1.0 * np.finfo(float).eps,
        #     tolerance_change=1.0 * np.finfo(float).eps,
        #     line_search_fn="strong_wolfe")
        # optimizers: using the same settings

        # self.optimizer_Adam = torch.optim.Adam(params_all, lr=0.0005)
        self.lr=0.0005
        self.optimizer = torch.optim.LBFGS(
            params_net,
            lr=0.005,  # LBFGS 的 lr 通常设 0.5~1.0，而不是 0.0005
            max_iter=2000,
            max_eval=2000,
            history_size=50,
            tolerance_grad=1e-12,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe"
        )


        self.optimizer_Adam = torch.optim.Adam([
            {"params": params_net, "lr": self.lr},
            {"params": params_theta, "lr": self.lr * 1},  # 先从 ×10 试
        ])
        # self.optimizer_Adam = torch.optim.Adam(params_all, lr=self.lr)

        self.iter = 0

    def theta(self):
        # keep away from endpoints to avoid near-singular geometry transforms
        t = torch.sigmoid(self.theta_raw)
        return 0.02 + 0.96 * t

    def _grad_norm(self, loss_scalar: torch.Tensor) -> torch.Tensor:
        # gradient norm wrt NN parameters (and theta_raw if you want it included)
        params = [p for p in self.dnn.parameters() if p.requires_grad]
        if getattr(self, "theta_raw", None) is not None and self.theta_raw.requires_grad:
            params.append(self.theta_raw)
        grads = torch.autograd.grad(
            loss_scalar, params, retain_graph=True, create_graph=False, allow_unused=True
        )
        sq = torch.zeros((), device=loss_scalar.device, dtype=loss_scalar.dtype)

        for g in grads:
            if g is None:
                continue
            sq = sq + (g.detach() ** 2).sum()
        return torch.sqrt(sq + self.ntk_eps)

    def _ntk_update_weights(self, L_pde, L_bc,L_work):
        # compute gradient norms
        g_pde = self._grad_norm(L_pde)
        g_bc = self._grad_norm(10*L_bc)
        g_work = self._grad_norm(L_work)
        # g_gauge = self._grad_norm(L_gauge)

        g_mean = (g_pde + g_bc + g_work ) /3.0#/ 3.0  + g_work

        # inverse-proportional weights
        w_pde_new = (g_mean / (g_pde + self.ntk_eps)).item()
        w_bc_new = (g_mean / (g_bc + self.ntk_eps)).item()
        w_work_new = (g_mean / (g_work + self.ntk_eps)).item()
        # w_gauge_new = (g_mean / (g_gauge + self.ntk_eps)).item()

        # EMA smooth
        self.w_pde = self.ntk_beta * self.w_pde + (1 - self.ntk_beta) * w_pde_new
        self.w_bc    = self.ntk_beta * self.w_bc    + (1-self.ntk_beta) * w_bc_new
        self.w_work = self.ntk_beta * self.w_work + (1 - self.ntk_beta) * w_work_new
            # self.w_gauge = self.ntk_beta * self.w_gauge + (1 - self.ntk_beta) * w_gauge_new





        # self.U0_x_pred, self.U0_y_pred, self.divU = self.balance_equations(self.x0, self.y0, self.rho0)  # N x 2*(q+1)+1
        # self.U1_x_out, self.U1_y_out, self.divU_out, self.x_out, self.y_out, self.p_out, self.g_X_X = self.output_solution(self.x1, self.y1)  # N1 x 2*(q+1)+1, self.detF_out
        # self.U1_p_pred = self.net_U1_p(self.x1_p, self.y1_p)
        # self.u_bc_pred = self.net_U1_bc(self.u1_bc, self.v1_bc)

    def fwd_gradients_x0_p(self, p, X):
        # Custom gradient calculation (this function will depend on your specific method)
        return torch.autograd.grad(p, X, grad_outputs=torch.ones_like(p), create_graph=True)[0]

    def inv2x2(self, F11, F12, F21, F22, det_floor=1e-6):
        det = F11 * F22 - F12 * F21
        det_abs = det.abs()
        sgn = torch.where(det >= 0.0, torch.ones_like(det), -torch.ones_like(det))
        det_safe = torch.where(det_abs < det_floor, sgn * det_floor, det)

        a11 = F22 / det_safe
        a12 = -F12 / det_safe
        a21 = -F21 / det_safe
        a22 = F11 / det_safe

        det_pen = torch.mean(torch.relu(det_floor - det_abs) ** 2)
        return a11, a12, a21, a22, det_pen



    def _inv2x2_batch(self, a11, a12, a21, a22, det_floor=1e-12):
        # inverse of 2x2 matrices [[a11,a12],[a21,a22]] in batch (N,1)
        det = a11 * a22 - a12 * a21
        det_abs = det.abs()
        sgn = torch.where(det >= 0.0, torch.ones_like(det), -torch.ones_like(det))
        det_safe = torch.where(det_abs < det_floor, sgn * det_floor, det)
        inv11 = a22 / det_safe
        inv12 = -a12 / det_safe
        inv21 = -a21 / det_safe
        inv22 = a11 / det_safe
        return inv11, inv12, inv21, inv22, det_safe

    def _mls_grad2d(self, dx, dy, val, w, det_floor=1e-12):
        """
        对每个点做 2D 局部线性拟合： val ≈ val0 + gx*dx + gy*dy
        输入：
          dx,dy,val,w: shape (N,M,1)
        输出：
          gx,gy: shape (N,1)
        """
        # 2x2 normal matrix:
        # G = [[sum(w*dx^2), sum(w*dx*dy)],
        #      [sum(w*dx*dy), sum(w*dy^2)]]
        g11 = torch.sum(w * dx * dx, dim=1)  # (N,1)
        g12 = torch.sum(w * dx * dy, dim=1)
        g21 = g12
        g22 = torch.sum(w * dy * dy, dim=1)

        # rhs b = [sum(w*dx*dv), sum(w*dy*dv)]
        b1 = torch.sum(w * dx * val, dim=1)  # (N,1)
        b2 = torch.sum(w * dy * val, dim=1)

        inv11, inv12, inv21, inv22, _ = self._inv2x2_batch(g11, g12, g21, g22, det_floor=det_floor)
        gx = inv11 * b1 + inv12 * b2
        gy = inv21 * b1 + inv22 * b2
        return gx, gy

    def gradA_theta_local_resample(
            self,
            theta,
            X, Y,
            A_n, Fstar,
            dt,
            K_picard=2,
            det_floor=1e-6,
            M=12,
            eps=None,
            detach_all=True,
    ):
        device = X.device
        dtype = X.dtype
        N = X.shape[0]

        if not torch.is_tensor(theta):
            theta = torch.tensor(theta, device=device, dtype=dtype)
        theta = theta.to(device=device, dtype=dtype)

        # --------- eps：完全禁止 .item()，不要同步 ----------
        if eps is None:
            if getattr(self, "fd_eps", None) is not None:
                eps = torch.tensor(self.fd_eps, device=device, dtype=dtype)
            else:
                span = torch.maximum(
                    (X.max() - X.min()).detach(),
                    (Y.max() - Y.min()).detach()
                )
                eps = 1e-3 * span  # tensor
        else:
            eps = torch.tensor(eps, device=device, dtype=dtype) if not torch.is_tensor(eps) else eps.to(device=device,
                                                                                                        dtype=dtype)

        angles = torch.linspace(0.0, 2.0 * math.pi, steps=M + 1, device=device, dtype=dtype)[:-1]
        cs = torch.cos(angles).view(1, M, 1)
        sn = torch.sin(angles).view(1, M, 1)

        Xc = X.view(N, 1, 1)
        Yc = Y.view(N, 1, 1)

        Xp = Xc + eps * cs
        Yp = Yc + eps * sn

        Xp_flat = Xp.reshape(N * M, 1).clone().requires_grad_(True)
        Yp_flat = Yp.reshape(N * M, 1).clone().requires_grad_(True)

        Up = self.dnn.forward(torch.cat([Xp_flat, Yp_flat], dim=1))
        p = Up[:, 0:1]

        pX = torch.autograd.grad(p, Xp_flat, grad_outputs=torch.ones_like(p), create_graph=True, retain_graph=True)[0]
        pY = torch.autograd.grad(p, Yp_flat, grad_outputs=torch.ones_like(p), create_graph=True, retain_graph=True)[0]

        pXX = torch.autograd.grad(pX, Xp_flat, grad_outputs=torch.ones_like(pX), create_graph=False, retain_graph=True)[
            0]
        pXY = torch.autograd.grad(pX, Yp_flat, grad_outputs=torch.ones_like(pX), create_graph=False, retain_graph=True)[
            0]
        pYX = torch.autograd.grad(pY, Xp_flat, grad_outputs=torch.ones_like(pY), create_graph=False, retain_graph=True)[
            0]
        pYY = torch.autograd.grad(pY, Yp_flat, grad_outputs=torch.ones_like(pY), create_graph=False, retain_graph=True)[
            0]

        pX = pX.reshape(N, M, 1);
        pY = pY.reshape(N, M, 1)
        pXX = pXX.reshape(N, M, 1);
        pXY = pXY.reshape(N, M, 1)
        pYX = pYX.reshape(N, M, 1);
        pYY = pYY.reshape(N, M, 1)

        F11s, F12s, F21s, F22s = Fstar
        F11sM = F11s.view(N, 1, 1).expand(N, M, 1)
        F12sM = F12s.view(N, 1, 1).expand(N, M, 1)
        F21sM = F21s.view(N, 1, 1).expand(N, M, 1)
        F22sM = F22s.view(N, 1, 1).expand(N, M, 1)
        FstarM = (F11sM, F12sM, F21sM, F22sM)

        a11n, a12n, a21n, a22n = A_n
        a11nM = a11n.view(N, 1, 1).expand(N, M, 1)
        a12nM = a12n.view(N, 1, 1).expand(N, M, 1)
        a21nM = a21n.view(N, 1, 1).expand(N, M, 1)
        a22nM = a22n.view(N, 1, 1).expand(N, M, 1)
        A_nM = (a11nM, a12nM, a21nM, a22nM)

        # ---------- 环上 Aθ(Xp) ----------
        A_th_M, _ = self.get_A_theta(
            theta=theta,
            A_n=A_nM,
            Fstar=FstarM,
            pX=pX, pY=pY,
            pXX=pXX, pXY=pXY,
            pYX=pYX, pYY=pYY,
            dt=dt,
            K=K_picard,
            det_floor=det_floor,
            detach_geom=True
        )
        a11M, a12M, a21M, a22M = A_th_M  # (N,M,1)

        # ---------- 关键修正：中心 Aθ(Xc) 单独计算，不要用 mean ----------
        # 直接在中心点用你现有 balance_equations 那套 ∇p/Hess(p)
        Xc_flat = X.clone().requires_grad_(True)
        Yc_flat = Y.clone().requires_grad_(True)
        Uc = self.dnn.forward(torch.cat([Xc_flat, Yc_flat], dim=1))
        pc = Uc[:, 0:1]
        pcX = torch.autograd.grad(pc, Xc_flat, grad_outputs=torch.ones_like(pc), create_graph=True, retain_graph=True)[
            0]
        pcY = torch.autograd.grad(pc, Yc_flat, grad_outputs=torch.ones_like(pc), create_graph=True, retain_graph=True)[
            0]
        pcXX = \
        torch.autograd.grad(pcX, Xc_flat, grad_outputs=torch.ones_like(pcX), create_graph=False, retain_graph=True)[0]
        pcXY = \
        torch.autograd.grad(pcX, Yc_flat, grad_outputs=torch.ones_like(pcX), create_graph=False, retain_graph=True)[0]
        pcYX = \
        torch.autograd.grad(pcY, Xc_flat, grad_outputs=torch.ones_like(pcY), create_graph=False, retain_graph=True)[0]
        pcYY = \
        torch.autograd.grad(pcY, Yc_flat, grad_outputs=torch.ones_like(pcY), create_graph=False, retain_graph=True)[0]

        A_c, _ = self.get_A_theta(
            theta=theta,
            A_n=A_n,
            Fstar=Fstar,
            pX=pcX, pY=pcY,
            pXX=pcXX, pXY=pcXY,
            pYX=pcYX, pYY=pcYY,
            dt=dt,
            K=K_picard,
            det_floor=det_floor,
            detach_geom=True
        )
        a11c, a12c, a21c, a22c = A_c  # (N,1)

        # broadcast to (N,M,1)
        a11c = a11c.view(N, 1, 1);
        a12c = a12c.view(N, 1, 1)
        a21c = a21c.view(N, 1, 1);
        a22c = a22c.view(N, 1, 1)

        dx = Xp - Xc
        dy = Yp - Yc
        r2 = dx * dx + dy * dy
        w = torch.exp(-r2 / (eps * eps + 1e-30))

        da11 = a11M - a11c
        da12 = a12M - a12c
        da21 = a21M - a21c
        da22 = a22M - a22c

        da11_dx, da11_dy = self._mls_grad2d(dx, dy, da11, w)
        da12_dx, da12_dy = self._mls_grad2d(dx, dy, da12, w)
        da21_dx, da21_dy = self._mls_grad2d(dx, dy, da21, w)
        da22_dx, da22_dy = self._mls_grad2d(dx, dy, da22, w)

        if detach_all:
            da11_dx, da11_dy = da11_dx.detach(), da11_dy.detach()
            da12_dx, da12_dy = da12_dx.detach(), da12_dy.detach()
            da21_dx, da21_dy = da21_dx.detach(), da21_dy.detach()
            da22_dx, da22_dy = da22_dx.detach(), da22_dy.detach()

        return (da11_dx, da11_dy,
                da12_dx, da12_dy,
                da21_dx, da21_dy,
                da22_dx, da22_dy)

    def grad_from_A(self, a11, a12, a21, a22, pX, pY):
        # grad_cfg p = A^T grad_X p
        gx = a11 * pX + a21 * pY
        gy = a12 * pX + a22 * pY
        return gx, gy

    def pressure_and_derivs_autograd(self, X, Y):
        XY = torch.cat([X, Y], dim=1)
        U_p = self.dnn(XY)
        p = U_p[:, 0:1]

        ones = torch.ones_like(p)

        pX = torch.autograd.grad(
            p, X, grad_outputs=ones, create_graph=True, retain_graph=True
        )[0]
        pY = torch.autograd.grad(
            p, Y, grad_outputs=ones, create_graph=True, retain_graph=True
        )[0]

        pXX = torch.autograd.grad(
            pX, X, grad_outputs=torch.ones_like(pX), create_graph=True, retain_graph=True
        )[0]
        pXY = torch.autograd.grad(
            pX, Y, grad_outputs=torch.ones_like(pX), create_graph=True, retain_graph=True
        )[0]

        # 对你的网络来说 Hessian 应该对称，通常可直接复用
        pYX = pXY

        pYY = torch.autograd.grad(
            pY, Y, grad_outputs=torch.ones_like(pY), create_graph=True, retain_graph=True
        )[0]

        return p, pX, pY, pXX, pXY, pYX, pYY
    # ---------------------------------------------------------
    # θ=0 -> return A_n directly
    # θ>0 -> Picard update A_theta using pressure-induced displacement
    # ---------------------------------------------------------
    def get_F_theta_picard(
            self,
            theta,
            A_n, Fstar,
            pX, pY, pXX, pXY, pYX, pYY,
            dt,
            K=2,
            det_floor=1e-6,
            detach_geom=False,
            mode="fast",
            X=None, Y=None,
            omega=0.85,
            # ---- add these ----
            wls_M=12,
            wls_eps=None,
            **kwargs,  # 可选：吞掉未来新增参数，避免再报“unexpected keyword”
    ):
        """
        Return A_theta (inverse of F_theta) via Picard on F_{n+theta}:
          F_theta = (1-theta) I + theta Fstar - 0.5*(theta*dt)^2 * d(g_theta)/dX
          g_theta = A_theta^T [pX,pY]

        mode:
          - "fast": frozen-A d(g)/dX ≈ A^T Hess(p)
          - "mid" : add chain term (dA^T/dX) grad p via WLS, computed ONCE (not in Picard loop)
          - "true": autograd chain (very expensive): compute d(g)/dX by autograd through g=A^T∇p
        """
        if not torch.is_tensor(theta):
            theta = torch.tensor(theta, device=pX.device, dtype=pX.dtype)
        theta = theta.to(device=pX.device, dtype=pX.dtype)

        # endpoint: theta=0 -> A_n exactly
        theta_f = theta if not torch.is_tensor(theta) else None
        if theta_f is not None and abs(theta_f) < 1e-15:
            return A_n, 0.0

        a11, a12, a21, a22 = A_n
        F11s, F12s, F21s, F22s = Fstar

        dt2 = dt * dt
        th2 = theta * theta
        one_minus = 1.0 - theta
        coef = 0.5 * th2 * dt2  # 0.5*(theta*dt)^2

        det_penalty = 0.0

        # -------------------------
        # MID: compute dA/dX ONCE (WLS) outside Picard
        # -------------------------
        use_mid = (mode == "mid")
        if use_mid:
            if X is None or Y is None:
                raise ValueError("mode='mid' requires X,Y")

            wls_M = int(getattr(self, "A_theta_wls_M", 12))
            wls_eps = getattr(self, "fd_eps", None)  # 或你自己新增 self.A_theta_wls_eps
            K_pic = int(getattr(self, "A_theta_wls_K_picard", 1))

            (da11_dx, da11_dy,
             da12_dx, da12_dy,
             da21_dx, da21_dy,
             da22_dx, da22_dy) = self.gradA_theta_local_resample(
                theta=theta,
                X=X, Y=Y,
                A_n=(a11, a12, a21, a22),
                Fstar=Fstar,
                dt=dt,
                K_picard=K_pic,
                det_floor=det_floor,
                M=wls_M,
                eps=wls_eps,
                detach_all=True,
            )

            chain_gx_X = da11_dx * pX + da21_dx * pY
            chain_gx_Y = da11_dy * pX + da21_dy * pY
            chain_gy_X = da12_dx * pX + da22_dx * pY
            chain_gy_Y = da12_dy * pX + da22_dy * pY
            # 注意：这里不包含 A^T Hess(p) 的 frozen 部分，那个每轮 Picard 仍要用最新A算

        # -------------------------
        # Picard iterations
        # -------------------------
        for _ in range(max(1, 1)):
            use_true = (mode == "true")
            if use_true:
                if X is None or Y is None:
                    raise ValueError("mode='true' requires X,Y with requires_grad=True")
                # full chain: g = A^T grad p, then d(g)/dX by autograd
                gx = a11 * pX + a21 * pY
                gy = a12 * pX + a22 * pY
                ones_gx = torch.ones_like(gx)
                ones_gy = torch.ones_like(gy)
                # keep graph so gradients can flow to NN params via p and also via A (if detach_geom=False)
                gx_X, gx_Y = torch.autograd.grad(
                    gx, (X, Y), grad_outputs=ones_gx,
                    create_graph=True, retain_graph=True
                )
                gy_X, gy_Y = torch.autograd.grad(
                    gy, (X, Y), grad_outputs=ones_gy,
                    create_graph=True, retain_graph=True
                )
            else:
                # frozen-A part: A^T Hess(p)
                gx_X0 = a11 * pXX + a21 * pYX
                gx_Y0 = a11 * pXY + a21 * pYY
                gy_X0 = a12 * pXX + a22 * pYX
                gy_Y0 = a12 * pXY + a22 * pYY
                F11 = one_minus * 1.0 + theta * F11s - coef * gx_X0
                F12 = one_minus * 0.0 + theta * F12s - coef * gx_Y0
                F21 = one_minus * 0.0 + theta * F21s - coef * gy_X0
                F22 = one_minus * 1.0 + theta * F22s - coef * gy_Y0
                a11, a12, a21, a22, det_pen = self.inv2x2(F11, F12, F21, F22, det_floor)
                gx_X0 = a11 * pXX + a21 * pYX
                gx_Y0 = a11 * pXY + a21 * pYY
                gy_X0 = a12 * pXX + a22 * pYX
                gy_Y0 = a12 * pXY + a22 * pYY
                if use_mid:
                    # add chain term (dA^T/dX) grad p —— using one-shot WLS approximation
                    gx_X = gx_X0 + chain_gx_X
                    gx_Y = gx_Y0 + chain_gx_Y
                    gy_X = gy_X0 + chain_gy_X
                    gy_Y = gy_Y0 + chain_gy_Y
                else:
                    gx_X, gx_Y, gy_X, gy_Y = gx_X0, gx_Y0, gy_X0, gy_Y0

            # build F_theta
            F11 = one_minus * 1.0 + theta * F11s - coef * gx_X
            F12 = one_minus * 0.0 + theta * F12s - coef * gx_Y
            F21 = one_minus * 0.0 + theta * F21s - coef * gy_X
            F22 = one_minus * 1.0 + theta * F22s - coef * gy_Y

            new_a11, new_a12, new_a21, new_a22, det_pen = self.inv2x2(F11, F12, F21, F22, det_floor)
            det_penalty = det_penalty + det_pen

            # relaxation (optional)
            # if omega is not None:
            #     w = float(omega)
            #     new_a11 = (1 - w) * a11 + w * new_a11
            #     new_a12 = (1 - w) * a12 + w * new_a12
            #     new_a21 = (1 - w) * a21 + w * new_a21
            #     new_a22 = (1 - w) * a22 + w * new_a22

            if detach_geom:
                a11, a12, a21, a22 = new_a11.detach(), new_a12.detach(), new_a21.detach(), new_a22.detach()
            else:
                a11, a12, a21, a22 = new_a11, new_a12, new_a21, new_a22

        return (a11, a12, a21, a22), det_penalty

    def get_A_theta(
            self,
            theta, A_n, Fstar,
            pX, pY, pXX, pXY, pYX, pYY,
            dt,
            K=2,
            det_floor=1e-6,
            detach_geom=True,
    ):
        """
        底层：只做 cheap Picard（frozen-A 的 d(g)/dX），用于任何地方（包括 WLS 扰动点）
        绝对不要在这里调用 get_F_theta_picard，否则会递归。
        """
        if not torch.is_tensor(theta):
            theta = torch.tensor(theta, device=pX.device, dtype=pX.dtype)
        theta = theta.to(device=pX.device, dtype=pX.dtype)

        # theta=0 直接返回 A_n
        if (theta.abs() < 1e-15).item():
            return A_n, 0.0

        a11, a12, a21, a22 = A_n
        F11s, F12s, F21s, F22s = Fstar

        dt2 = dt * dt
        one_minus = (1.0 - theta)
        coef = 0.5 * theta * theta  # 0.5*(theta*dt)^2 系数里 theta^2

        det_penalty = 0.0

        for _ in range(max(1, int(K))):
            # g_theta = A^T grad_X p
            gx = a11 * pX + a21 * pY
            gy = a12 * pX + a22 * pY

            # frozen-A 的 d(g)/dX
            gx_X = a11 * pXX + a21 * pYX
            gx_Y = a11 * pXY + a21 * pYY
            gy_X = a12 * pXX + a22 * pYX
            gy_Y = a12 * pXY + a22 * pYY

            # F_theta = (1-theta)I + theta Fstar - 0.5*(theta*dt)^2 * d(g)/dX
            F11 = one_minus * 1.0 + theta * F11s - coef * dt2 * gx_X
            F12 = one_minus * 0.0 + theta * F12s - coef * dt2 * gx_Y
            F21 = one_minus * 0.0 + theta * F21s - coef * dt2 * gy_X
            F22 = one_minus * 1.0 + theta * F22s - coef * dt2 * gy_Y

            new_a11, new_a12, new_a21, new_a22, det_pen = self.inv2x2(F11, F12, F21, F22, det_floor)
            det_penalty = det_penalty + det_pen

            if detach_geom:
                a11, a12, a21, a22 = new_a11.detach(), new_a12.detach(), new_a21.detach(), new_a22.detach()
            else:
                a11, a12, a21, a22 = new_a11, new_a12, new_a21, new_a22

        return (a11, a12, a21, a22), det_penalty

    # ---------------------------------------------------------
    # Build A_{n+1} from terminal geometry using ∂g_theta/∂X
    # F_{n+1} = F_* - (1/2 dt^2) ∂g_theta/∂X
    # ---------------------------------------------------------
    def build_A_n1_from_g(self, Fstar, gx_X, gx_Y, gy_X, gy_Y,
                          dt, det_floor=1e-6, detach=True):
        F11s, F12s, F21s, F22s = Fstar
        dt2 = dt * dt

        F11 = F11s - 0.5 * dt2 * gx_X
        F12 = F12s - 0.5 * dt2 * gx_Y
        F21 = F21s - 0.5 * dt2 * gy_X
        F22 = F22s - 0.5 * dt2 * gy_Y

        a11, a12, a21, a22, det_pen = self.inv2x2(F11, F12, F21, F22, det_floor)
        if detach:
            a11, a12, a21, a22 = a11.detach(), a12.detach(), a21.detach(), a22.detach()
        return (a11, a12, a21, a22), det_pen

    def balance_equations(self, X, Y, U0, X1, U1x, U1y):
        '''Neural network'''
        U_p = self.dnn.forward(torch.cat([X[:], Y[:]], 1))
        theta_value = self.theta()
        '''Pressure RK stages'''
        # p_stages = U_p[:, 0:1]  # * (X-self.x_pp)# * (0.55-X) * (Y-0.45) * (0.55-Y) * 10000  # RK pressure stages
        p_stages, Grad_p_X, Grad_p_Y, Grad_p_X_x, Grad_p_X_y, Grad_p_Y_x, Grad_p_Y_y = \
            self.pressure_and_derivs_autograd(X, Y)
        '''!!! Momentum equation: only stages go into acceleration computation!!'''
        '''Density inverse'''
        Uxx = U0[:, 0:1]
        Uxy = U0[:, 1:2]
        Uyx = U0[:, 2:3]
        Uyy = U0[:, 3:4]
        x1x = X1[:, 0:1]#X*对Xn的导数
        x1y = X1[:, 1:2]
        y1x = X1[:, 2:3]
        y1y = X1[:, 3:4]
        Fstar = (x1x, x1y, y1x, y1y)
        '''Grad p'''
        # Grad_p_X = self.fwd_gradients_x0_p(p_stages, X)
        # Grad_p_Y = self.fwd_gradients_x0_p(p_stages, Y)
        #
        # Grad_p_X_x = self.fwd_gradients_x0_p(Grad_p_X, X)
        # Grad_p_X_y = self.fwd_gradients_x0_p(Grad_p_X, Y)
        #
        # Grad_p_Y_x = self.fwd_gradients_x0_p(Grad_p_Y, X)
        # Grad_p_Y_y = self.fwd_gradients_x0_p(Grad_p_Y, Y)

        theta = self.theta()
        if  (self.iter < 3000):  # 你可改 500/1000/2000 ((self.t_step% 10)==1) &
            theta = theta.detach()
        # ---- detach pressure derivatives to keep graph cheap (theta-only through geometry) ----
        Grad_p_X0 = Grad_p_X.detach()
        Grad_p_Y0 = Grad_p_Y.detach()
        Grad_p_X_x0 = Grad_p_X_x.detach()
        Grad_p_X_y0 = Grad_p_X_y.detach()
        Grad_p_Y_x0 = Grad_p_Y_x.detach()
        Grad_p_Y_y0 = Grad_p_Y_y.detach()
        # if not torch.is_tensor(theta):
        #     theta = torch.tensor(theta, device=X.device, dtype=X.dtype)

        # if you don't want theta to train early:
        # if not getattr(self, "train_theta", False):
        #     theta = theta.detach()
        # print("train_theta:", getattr(self, "train_theta", False),
        #       "theta.requires_grad:", theta.requires_grad)
        # -----------------------------
        # A_n cache: must exist; if not, init from inv(F_*) for the very first call
        # -----------------------------
        ones = torch.ones_like(x1x)
        zeros = torch.zeros_like(x1x)
        A_n = (ones, zeros, zeros, ones)  # A_n = I
        self.A_n_cache = tuple(t.detach() for t in A_n)
        mode = getattr(self, "A_theta_mode", "fast")
        omega = getattr(self, "A_theta_omega", 0.85)
        K = getattr(self, "A_theta_K_true", 1) if mode == "true" else getattr(self, "A_theta_K_fast", 2)

        # -----------------------------
        # (1) build A_theta  (θ=0 -> A_n exactly)
        # -----------------------------
        # K = int(getattr(self, "picard_inner_iters", 2))
        det_floor = float(getattr(self, "det_floor", 1e-6))

        A_theta, det_pen_theta = self.get_F_theta_picard(
            theta=theta,
            A_n=A_n,
            Fstar=Fstar,
            pX=Grad_p_X0, pY=Grad_p_Y0,
            pXX=Grad_p_X_x0, pXY=Grad_p_X_y0,
            pYX=Grad_p_Y_x0, pYY=Grad_p_Y_y0,
            dt=self.dt,
            K=K,
            det_floor=det_floor,
            detach_geom=False,  #
            mode="fast",  # 仍然 fast
            X=X, Y=Y,
            omega=omega,
        )

        a11_th, a12_th, a21_th, a22_th = A_theta

        # grad_{n+θ} p_theta
        p_na0, p_na1 = self.grad_from_A(a11_th, a12_th, a21_th, a22_th, Grad_p_X, Grad_p_Y)

        # ∂g_theta/∂X (frozen-A approximation)
        gx_X = a11_th * Grad_p_X_x + a21_th * Grad_p_Y_x
        gx_Y = a11_th * Grad_p_X_y + a21_th * Grad_p_Y_y
        gy_X = a12_th * Grad_p_X_x + a22_th * Grad_p_Y_x
        gy_Y = a12_th * Grad_p_X_y + a22_th * Grad_p_Y_y

        # -----------------------------
        # (2) terminal A_{n+1} built from the SAME g_theta
        #     (div always evaluated at n+1)
        # -----------------------------
        A_n1, det_pen_n1 = self.build_A_n1_from_g(
            Fstar=Fstar,
            gx_X=gx_X, gx_Y=gx_Y, gy_X=gy_X, gy_Y=gy_Y,
            dt=self.dt, det_floor=det_floor, detach=False
        )
        a11_n1, a12_n1, a21_n1, a22_n1 = A_n1

        # LHS: div_{n+1}(grad_{n+θ} p_theta)
        la_p = (a11_n1) * gx_X + (a21_n1) * gx_Y \
               + (a12_n1) * gy_X + (a22_n1) * gy_Y

        # RHS: div_{n+1}(u*) -0.72* self.dt* self.dt* self.dt
        divU = a11_n1 * Uxx + a21_n1 * Uxy + a12_n1 * Uyx + a22_n1 * Uyy

        det_penalty = det_pen_theta + det_pen_n1


        Ex = 0.5*(U1x[:,2:3]*U1x[:,2:3]-U1x[:,1:2]*U1x[:,1:2])+ self.dt*1.44*X*U1x[:,0:1]\
             +0.72*self.dt*self.dt*U1x[:,0:1]*U1x[:,0:1]-(self.dt*U1x[:,2:3]+0.72*self.dt*self.dt*X+0.72*self.dt*self.dt*self.dt*U1x[:,0:1])*p_na0\
             +(0.5*self.dt*self.dt+0.18*self.dt*self.dt*self.dt*self.dt)*p_na0 ** 2#/ (U1x**2) +0.72*p_na0* self.dt* self.dt* self.dt
        Ey = 0.5*(U1y[:,2:3]*U1y[:,2:3]-U1y[:,1:2]*U1y[:,1:2])+ self.dt*1.44*Y*U1y[:,0:1]\
             +0.72*self.dt*self.dt*U1y[:,0:1]*U1y[:,0:1]-(self.dt*U1y[:,2:3]+0.72*self.dt*self.dt*Y+0.72*self.dt*self.dt*self.dt*U1y[:,0:1])*p_na1\
             +(0.5*self.dt*self.dt+0.18*self.dt*self.dt*self.dt*self.dt)*p_na1 ** 2 #/ (U1y**2) +0.72*p_na1* self.dt* self.dt* self.dt

        return la_p, divU, p_stages, p_na0, p_na1, Ex, Ey


    def predict(self, X, Y, U0, X1):
        '''Distance function and boundary extension'''
        # Neural network computation (assuming self.neural_net is compatible with PyTorch)
        # self.dnn.load_state_dict(torch.load('./best_model.pth', weights_only=True))
        U_p = self.dnn.forward(torch.cat([X[:], Y[:]], 1))
        Vmax = 1
        '''Pressure RK stages'''
        p_stages, Grad_p_X, Grad_p_Y, Grad_p_X_x, Grad_p_X_y, Grad_p_Y_x, Grad_p_Y_y = \
            self.pressure_and_derivs_autograd(X, Y)
        # p_stages = U_p[:, 0:1]*Vmax*Vmax  # RK pressure stages
        theta_value = self.theta()
        '''Updated Position and pressure'''
        # b_j = self.IRK_weights[self.q:(self.q + 1), :].T

        # NOTE: predict() is often wrapped by user code with torch.no_grad().
        # This routine needs spatial derivatives w.r.t. X/Y, so ensure X/Y require grad locally.
        if not X.requires_grad:
            X = X.clone().detach().requires_grad_(True)
        if not Y.requires_grad:
            Y = Y.clone().detach().requires_grad_(True)

        # Grad_p_X = self.fwd_gradients_x0_p(p_stages, X)
        # Grad_p_Y = self.fwd_gradients_x0_p(p_stages, Y)

        '''div v = tr l'''

        x1x = X1[:, 0:1]
        x1y = X1[:, 1:2]
        y1x = X1[:, 2:3]
        y1y = X1[:, 3:4]

        # Gradient of p
        # Grad_p_X_x = self.fwd_gradients_x0_p(Grad_p_X, X)
        # Grad_p_X_y = self.fwd_gradients_x0_p(Grad_p_X, Y)
        # Grad_p_Y_x = self.fwd_gradients_x0_p(Grad_p_Y, X)
        # Grad_p_Y_y = self.fwd_gradients_x0_p(Grad_p_Y, Y)
        # p_na0 = Grad_p_X
        # p_na1 = Grad_p_Y


        x = X #- self.dt * self.dt * Grad_p_X
        y = Y #- self.dt * self.dt * Grad_p_Y
        Fstar = (x1x, x1y, y1x, y1y)
        theta = theta_value
        if not torch.is_tensor(theta):
            theta = torch.tensor(theta, device=X.device, dtype=X.dtype)

        # if you don't want theta to train early:
        if not getattr(self, "train_theta", False):
            theta = theta.detach()

        mode = getattr(self, "A_theta_mode", "fast")
        omega = getattr(self, "A_theta_omega", 0.85)
        # -----------------------------
        # A_n cache: for multi-step rollout, reuse cached A_n if present.
        # If absent, start from identity.
        # -----------------------------
        ones = torch.ones_like(x1x)
        zeros = torch.zeros_like(x1x)
        A_n_default = (ones, zeros, zeros, ones)
        A_n = getattr(self, "A_n_cache", None)
        # if (A_n is None) or (not isinstance(A_n, (tuple, list))) or (len(A_n) != 4):
        #     A_n = A_n_default

        # -----------------------------
        # (1) build A_theta consistently with training mode
        # -----------------------------
        K = int(getattr(self, "picard_inner_iters", 2))
        det_floor = float(getattr(self, "det_floor", 1e-6))
        Grad_p_X0 = Grad_p_X.detach()
        Grad_p_Y0 = Grad_p_Y.detach()
        Grad_p_X_x0 = Grad_p_X_x.detach()
        Grad_p_X_y0 = Grad_p_X_y.detach()
        Grad_p_Y_x0 = Grad_p_Y_x.detach()
        Grad_p_Y_y0 = Grad_p_Y_y.detach()

        # In predict(), we typically do not need gradients to geometry; detach is fine.
        # But mode='true' needs X/Y to compute dg/dX via autograd; we pass them in.
        A_theta, det_pen_theta = self.get_F_theta_picard(
            theta=theta,
            A_n=A_n,
            Fstar=Fstar,
            pX=Grad_p_X0, pY=Grad_p_Y0,
            pXX=Grad_p_X_x0, pXY=Grad_p_X_y0,
            pYX=Grad_p_Y_x0, pYY=Grad_p_Y_y0,
            dt=self.dt,
            K=K,
            det_floor=det_floor,
            detach_geom=False,  #
            mode="fast",  # 仍然 fast
            X=X, Y=Y,
            omega=omega,
        )

        a11_th, a12_th, a21_th, a22_th = A_theta

        # grad_{n+θ} p_theta
        p_na0, p_na1 = self.grad_from_A(a11_th, a12_th, a21_th, a22_th, Grad_p_X, Grad_p_Y)

        # dg/dX used for the terminal A_{n+1} construction.
        # Keep it consistent with the chosen mode.
        if mode == "true":
            gx = a11_th * Grad_p_X + a21_th * Grad_p_Y
            gy = a12_th * Grad_p_X + a22_th * Grad_p_Y
            ones_gx = torch.ones_like(gx)
            ones_gy = torch.ones_like(gy)
            # create_graph=False is enough for prediction outputs (no training/backprop).
            gx_X, gx_Y = torch.autograd.grad(
                gx, (X, Y), grad_outputs=ones_gx,
                create_graph=False, retain_graph=True
            )
            gy_X, gy_Y = torch.autograd.grad(
                gy, (X, Y), grad_outputs=ones_gy,
                create_graph=False, retain_graph=False
            )
        else:
            # fast / mid (if later implemented): frozen-A part
            gx_X = a11_th * Grad_p_X_x + a21_th * Grad_p_Y_x
            gx_Y = a11_th * Grad_p_X_y + a21_th * Grad_p_Y_y
            gy_X = a12_th * Grad_p_X_x + a22_th * Grad_p_Y_x
            gy_Y = a12_th * Grad_p_X_y + a22_th * Grad_p_Y_y

        # -----------------------------
        # (2) terminal A_{n+1} built from the SAME g_theta
        #     (div always evaluated at n+1)
        # -----------------------------
        A_n1, det_pen_n1 = self.build_A_n1_from_g(
            Fstar=Fstar,
            gx_X=gx_X, gx_Y=gx_Y, gy_X=gy_X, gy_Y=gy_Y,
            dt=self.dt, det_floor=det_floor, detach=True
        )
        a11_n1, a12_n1, a21_n1, a22_n1 = A_n1

        # cache for multi-step rollout
        self.A_n_cache = tuple(t.detach() for t in A_n1)

        # LHS: div_{n+1}(grad_{n+θ} p_theta)
        la_p = a11_n1 * gx_X + a21_n1 * gx_Y + a12_n1 * gy_X + a22_n1 * gy_Y

        # More gradient updates
        # gradients_x1x = -Grad_p_X_x * self.dt * self.dt * 0.5 + x1x#得到xN+1对xn的导数
        # gradients_x1y = -Grad_p_X_y * self.dt * self.dt * 0.5 + x1y
        # gradients_y1x = -Grad_p_Y_x * self.dt * self.dt * 0.5 + y1x
        # gradients_y1y = -Grad_p_Y_y * self.dt * self.dt * 0.5 + y1y
        #
        # # Stack gradients and compute the inverse again
        # tensor_combined = torch.stack([gradients_x1x, gradients_x1y, gradients_y1x, gradients_y1y], dim=1)
        # tensor_combined = tensor_combined.view(-1, 2, 2)
        # inverse_matrices = torch.linalg.inv(tensor_combined)
        #
        # # Extract the inverse gradients again
        # invgradients_x1x = inverse_matrices[:, 0, 0].view(-1, 1)
        # invgradients_x1y = inverse_matrices[:, 0, 1].view(-1, 1)
        # invgradients_y1x = inverse_matrices[:, 1, 0].view(-1, 1)
        # invgradients_y1y = inverse_matrices[:, 1, 1].view(-1, 1)

        # Calculate the velocity gradients
        Uxx = U0[:, 0:1] - gx_X * self.dt#get Un+1对xn的偏导
        Uxy = U0[:, 1:2] - gx_Y * self.dt
        Uyx = U0[:, 2:3] - gy_X * self.dt
        Uyy = U0[:, 3:4] - gy_Y * self.dt

        gradients_uxx = a11_n1 * Uxx + a21_n1 * Uxy #get Un+1对xn+1的偏导
        gradients_uxy = a12_n1 * Uxx + a22_n1 * Uxy
        gradients_uyx = a11_n1 * Uyx + a21_n1 * Uyy
        gradients_uyy = a12_n1 * Uyx + a22_n1 * Uyy

        # Pressure gradients
        # p_na0 = invgradients_x1x * Grad_p_X + invgradients_y1x * Grad_p_Y
        # p_na1 = invgradients_x1y * Grad_p_X + invgradients_y1y * Grad_p_Y

        # More velocity updates
        gradients_x1x = gradients_uxx * self.dt + 1 - 0.72 * self.dt * self.dt - 0.36 * gradients_uxx * self.dt * self.dt * self.dt # - self.dt * self.dt/2 #- gradients_uxx/6 *self.dt *self.dt# * self.dt
        gradients_x1y = gradients_uxy * self.dt - 0.36 * gradients_uxy * self.dt * self.dt * self.dt
        gradients_y1x = gradients_uyx * self.dt - 0.36 * gradients_uyx * self.dt * self.dt * self.dt
        gradients_y1y = gradients_uyy * self.dt + 1 - 0.72 * self.dt * self.dt - 0.36 * gradients_uyy * self.dt * self.dt * self.dt # - self.dt * self.dt/2# - gradients_uyy/6 *self.dt *self.dt
        divU1 = gradients_uxx + gradients_uyy
        gradients_uxx = gradients_uxx - 1.44 * self.dt - 0.72 * gradients_uxx * self.dt * self.dt # - gradients_uxx/3 *self.dt
        gradients_uxy = gradients_uxy - 0.72 * gradients_uxy * self.dt * self.dt
        gradients_uyx = gradients_uyx - 0.72 * gradients_uyx * self.dt * self.dt
        gradients_uyy = gradients_uyy - 1.44 * self.dt - 0.72 * gradients_uyy * self.dt * self.dt # - gradients_uyy/3 *self.dt

        return x, y, p_na0, p_na1, p_stages, divU1, gradients_uxx, gradients_uxy, gradients_uyx, gradients_uyy, gradients_x1x, gradients_x1y, gradients_y1x, gradients_y1y, la_p

    def net_U1_p(self, x1_p, y1_p):
        # x1_p = x1_p.clone()
        # y1_p = y1_p.clone()
        # x1_p.requires_grad = True
        # y1_p.requires_grad = True
        U1 = self.dnn.forward(torch.cat([x1_p, y1_p], 1))
        U1_p = U1[:, 0:1]

        return U1_p

    def loss_fun(self, stage="A", return_parts=False):

        P0_pre, divU, self.p, self.px, self.py, Ex, Ey = self.balance_equations(
            self.x0, self.y0, self.u0, self.u1, self.U1x, self.U1y
        )
        U1_p_pred = self.net_U1_p(self.x1_p, self.y1_p)

        r_ppe = (divU / self.dt - P0_pre*1)
        L_pde = torch.mean(r_ppe ** 2)
        L_bc = torch.mean(U1_p_pred ** 2)

        work_i = (Ex + Ey)
        W = work_i.sum()
        # scale = work_i.detach().abs().sum() + 1e-12
        L_work = (W ) ** 2

        # bc weight schedule (你原来的)
        lam_max, lam_min, tau = 2000.0, 10.0, 500.0
        lam_bc1 = lam_max * np.exp(-self.iter / tau) + lam_min
        lam_bc = max(float(lam_bc1), self.w_bc)


        if stage == "A":
            # 训练网络：冻结 theta（关键）
            self.theta().detach()
            # loss：主要拟合 PDE/BC，work 关掉或极小
            loss = L_pde + lam_bc * L_bc

        elif stage == "B":
            if (self.iter % 200) == 0:
                self._ntk_update_weights(L_pde, L_bc, L_work)
            # 训练 theta：work 为主，PDE 给一点点约束防乱跑
            loss = self.w_work * L_work + L_pde + lam_bc * L_bc#+ 0.005 * L_pde  # 0.05 可调（0.01~0.1）
        else:
            raise ValueError(stage)

        if return_parts:
            return loss, L_pde, L_bc, L_work
        return loss
        # start_time = time.time()
        # if self.iter % 1000 == 0:
        #     print(
        #         'Iter %d, Loss: %.5e' % (
        #             self.iter, loss.item())
        #     )

            # self.p_pred_gradients = torch.zeros((self.p_pred.shape[0], 2, 50, 50, 3))
            # #
            # for i in range(self.p_pred.shape[0]):
            #     self.p_pred_gradients[i] = torch.autograd.grad(self.p_pred[i], self.dnn.parameters(), retain_graph=True)

    def train_adam_A(self, n_steps):
        # 只训练网络，冻结 theta
        for p in self.dnn.parameters():
            p.requires_grad_(True)
        self.theta_raw.requires_grad_(False)

        self.dnn.train()
        opt_net = torch.optim.Adam(self.dnn.parameters(), lr=self.lr)

        for _ in range(n_steps):
            opt_net.zero_grad(set_to_none=True)
            loss, L_pde, L_bc, L_work = self.loss_fun(stage="A", return_parts=True)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("NaN/Inf loss in Adam-A")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.dnn.parameters(), 1.0)
            opt_net.step()

            if self.iter % 200 == 0:
                print(f"[Adam-A] iter {self.iter} loss {loss.item():.3e} "
                      f"L_pde {L_pde.item():.2e} L_bc {L_bc.item():.2e} L_work {L_work.item():.2e} "
                      f"theta {self.theta().item():.4f}")

            self.iter += 1

    def train_adam_B(self, n_steps, work_tol=1e-6, patience=50):
        # 只训练 theta，冻结网络
        for p in self.dnn.parameters():
            p.requires_grad_(True)
        self.theta_raw.requires_grad_(True)

        lr_net = 0.2*self.lr  # 网络参数学习率
        lr_theta = self.lr * 5.0  # theta 的学习率，可自行调整

        opt_B = torch.optim.Adam([
            {"params": self.dnn.parameters(), "lr": lr_net},
            {"params": [self.theta_raw], "lr": lr_theta},
        ])

        # opt_th = torch.optim.Adam([self.theta_raw], lr=self.lr * 5)

        good_count = 0  # 连续满足 L_work < work_tol 的步数

        for _ in range(n_steps):
            opt_B.zero_grad(set_to_none=True)
            loss, L_pde, L_bc, L_work = self.loss_fun(stage="B", return_parts=True)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("NaN/Inf loss in Adam-B")

            loss.backward()
            opt_B.step()

            # ---- early break 条件 ----
            L_work_val = float(L_work.detach())

            if L_work_val < work_tol:
                good_count += 1
            else:
                good_count = 0

            if self.iter % 50 == 0:
                g = self.theta_raw.grad
                print(
                    f"[Adam-B] iter {self.iter} "
                    f"loss {loss.item():.3e} "
                    f"L_work {L_work_val:.2e} "
                    f"theta {self.theta().item():.4f} "
                    f"grad {None if g is None else float(g.detach())} "
                    f"good_count {good_count}"
                )

            self.iter += 1

            if good_count >= patience:
                print(
                    f"[Adam-B] Early break: L_work < {work_tol:.2e} "
                    f"for {patience} consecutive steps."
                )
                break

    def train_lbfgs_A(self, max_iter=500, print_every=50, verbose=True):
        # 只优化网络，冻结 theta
        for p in self.dnn.parameters():
            p.requires_grad_(True)
        self.theta_raw.requires_grad_(False)

        optA = torch.optim.LBFGS(
            self.dnn.parameters(),
            lr=1.0,
            max_iter=max_iter,
            max_eval=max_iter,
            history_size=50,
            tolerance_grad=1e-12,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe"
        )

        stateA = {"n_closure": 0, "last_loss": None}

        def closureA():
            optA.zero_grad(set_to_none=True)
            loss = self.loss_fun(stage="A")

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("NaN/Inf loss in LBFGS-A closure")

            loss.backward()
            stateA["n_closure"] += 1
            stateA["last_loss"] = float(loss.detach().cpu())

            if verbose and (stateA["n_closure"] % print_every == 0):
                print(f"[LBFGS-A closure {stateA['n_closure']}] "
                      f"loss = {stateA['last_loss']:.6e} "
                      f"theta = {float(self.theta().detach().cpu()):.4f}")
            return loss

        self.dnn.train()
        optA.step(closureA)

    def train_lbfgs_B(self, max_iter=50, print_every=10, verbose=True):
        # Stage B: 联合优化网络参数 + theta
        for p in self.dnn.parameters():
            p.requires_grad_(True)
        self.theta_raw.requires_grad_(True)

        params_B = list(self.dnn.parameters()) + [self.theta_raw]

        optB = torch.optim.LBFGS(
            params_B,
            lr=0.5,
            max_iter=max_iter,
            max_eval=max_iter,
            history_size=10,
            tolerance_grad=1e-12,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe"
        )

        stateB = {"n_closure": 0, "last_loss": None}

        def closureB():
            optB.zero_grad(set_to_none=True)

            loss, L_pde, L_bc, L_work = self.loss_fun(stage="B", return_parts=True)

            # if torch.isnan(loss) or torch.isinf(loss):
            #     raise RuntimeError("NaN/Inf loss in LBFGS-B closure")

            loss.backward()

            # 可选：如果你发现 B 阶段被能量项拉爆，可以打开梯度裁剪
            # torch.nn.utils.clip_grad_norm_(params_B, max_norm=1.0)

            stateB["n_closure"] += 1
            stateB["last_loss"] = float(loss.detach().cpu())

            if verbose and (stateB["n_closure"] % print_every == 0):
                g = self.theta_raw.grad
                print(
                    f"[LBFGS-B closure {stateB['n_closure']}] "
                    f"loss = {stateB['last_loss']:.6e} "
                    f"L_pde = {float(L_pde.detach().cpu()):.3e} "
                    f"L_bc = {float(L_bc.detach().cpu()):.3e} "
                    f"L_work = {float(L_work.detach().cpu()):.3e} "
                    f"theta = {float(self.theta().detach().cpu()):.4f} "
                    f"grad_theta = {None if g is None else float(g.detach().cpu())}"
                )
            return loss

        optB.step(closureB)
    # def train_lbfgs_B(self, max_iter=50, print_every=10, verbose=True):
    #     # 只优化 theta，冻结网络
    #     for p in self.dnn.parameters():
    #         p.requires_grad_(True)
    #     self.theta_raw.requires_grad_(True)
    #
    #     optB = torch.optim.LBFGS(
    #         [self.theta_raw],
    #         lr=0.5,
    #         max_iter=max_iter,
    #         max_eval=max_iter,
    #         history_size=10,
    #         tolerance_grad=1e-12,
    #         tolerance_change=1e-12,
    #         line_search_fn="strong_wolfe"
    #     )
    #
    #     stateB = {"n_closure": 0, "last_loss": None}
    #
    #     def closureB():
    #         optB.zero_grad(set_to_none=True)
    #         loss = self.loss_fun(stage="B")
    #
    #         if torch.isnan(loss) or torch.isinf(loss):
    #             raise RuntimeError("NaN/Inf loss in LBFGS-B closure")
    #
    #         loss.backward()
    #         stateB["n_closure"] += 1
    #         stateB["last_loss"] = float(loss.detach().cpu())
    #
    #         if verbose and (stateB["n_closure"] % print_every == 0):
    #             g = self.theta_raw.grad
    #             print(f"[LBFGS-B closure {stateB['n_closure']}] "
    #                   f"loss = {stateB['last_loss']:.6e} "
    #                   f"theta = {float(self.theta().detach().cpu()):.4f} "
    #                   f"grad = {None if g is None else float(g.detach().cpu())}")
    #         return loss
    #
    #     optB.step(closureB)

    # def train_adam(self, nIter):
    #
    #     # 建两个 optimizer：更干净
    #     opt_net = torch.optim.Adam(self.dnn.parameters(), lr=self.lr)
    #     opt_th = torch.optim.Adam([self.theta_raw], lr=self.lr*5 )  # θ lr 小一点更稳
    #
    #     A_steps = int(nIter/2.5)  # 每轮先训网络
    #     B_steps = int(nIter/10) # 再微调 θ（你可以 10~50）
    #     n_outer = max(1, nIter // (A_steps + B_steps))
    #
    #     for outer in range(n_outer):
    #
    #         # ---------- Stage A: train network ----------
    #         for p in self.dnn.parameters():
    #             p.requires_grad_(True)
    #         self.theta_raw.requires_grad_(False)
    #
    #         self.dnn.train()
    #         for _ in range(A_steps):
    #             opt_net.zero_grad(set_to_none=True)
    #             loss, L_pde, L_bc, L_work = self.loss_fun(stage="A", return_parts=True)
    #             # if (self.iter % 500 == 0) and (self.iter > 1000):
    #             #     # 注意：此处的 L_work 建议用你归一化后的版本（W/scale)^2
    #             #     self._ntk_update_weights(L_pde, L_bc)
    #             loss.backward()
    #             torch.nn.utils.clip_grad_norm_(self.dnn.parameters(), 1.0)
    #             opt_net.step()
    #             if self.iter % 5000 == 0 and self.iter > 0:
    #                 for g in self.optimizer_Adam.param_groups:
    #                     g["lr"] *= 0.5
    #
    #             if self.iter % 200 == 0:
    #                 print(f"[A] iter {self.iter} loss {loss.item():.3e} "
    #                       f"L_pde {L_pde.item():.2e} L_bc {L_bc.item():.2e} L_work {L_work.item():.2e} "
    #                       f"theta {self.theta().item():.4f}")
    #
    #             self.iter += 1
    #
    #         # ---------- Stage B: train theta ----------
    #         for p in self.dnn.parameters():
    #             p.requires_grad_(False)
    #         self.theta_raw.requires_grad_(True)
    #
    #         for _ in range(B_steps):
    #             opt_th.zero_grad(set_to_none=True)
    #             loss, L_pde, L_bc, L_work = self.loss_fun(stage="B", return_parts=True)
    #             loss.backward()
    #             # θ 是标量，不必 clip
    #             opt_th.step()
    #
    #             if self.iter % 50 == 0:
    #                 g = self.theta_raw.grad
    #                 print(f"[B] iter {self.iter} loss {loss.item():.3e} "
    #                       f"L_work {L_work.item():.2e} (W-based) "
    #                       f"theta {self.theta().item():.4f} "
    #                       f"grad {None if g is None else float(g.detach())}")
    #
    #             self.iter += 1
    #
    #         # 训练完把网络参数重新打开，方便后续 LBFGS（如需要）
    #         for p in self.dnn.parameters():
    #             p.requires_grad_(True)
    #         self.theta_raw.requires_grad_(True)

    # def train_lbfgs(self, max_iter=2000, print_every=50, verbose=True):
    #     self.dnn.train()
    #
    #     # 如果你 optimizer 初始化时没写 max_iter，这里建议确保一致：
    #     # self.optimizer = torch.optim.LBFGS(self.dnn.parameters(), lr=1.0, max_iter=max_iter,
    #     #                                    line_search_fn="strong_wolfe")
    #
    #     state = {"n_closure": 0, "last_loss": None}
    #
    #     def closure():
    #         self.optimizer.zero_grad(set_to_none=True)
    #         loss = self.loss_fun()
    #
    #         if torch.isnan(loss) or torch.isinf(loss):
    #             raise RuntimeError("NaN/Inf loss in LBFGS closure")
    #
    #         loss.backward()
    #         # params_all = list(self.dnn.parameters()) + [self.theta_raw]
    #         # torch.nn.utils.clip_grad_norm_(params_all, 1.0)
    #
    #         state["n_closure"] += 1
    #         state["last_loss"] = float(loss.detach().cpu())
    #
    #         # 注意：LBFGS 一次 step 会多次调用 closure，这里打印的是 closure 次数，不是“迭代步”
    #         if verbose and (state["n_closure"] % print_every == 0):
    #             print(f"[LBFGS closure {state['n_closure']}] loss = {state['last_loss']:.6e}")
    #
    #         return loss

    # def train_lbfgs(self,
    #                    max_iter_A=500, max_iter_B=50,
    #                    print_every=50, verbose=True):
    #     """
    #     Stage A: LBFGS optimize NN params (theta frozen)
    #     Stage B: LBFGS optimize theta only (NN frozen)
    #     """
    #
    #
    #     # ---------------------------
    #     # Stage A: optimize network
    #     # ---------------------------
    #     for p in self.dnn.parameters():
    #         p.requires_grad_(True)
    #     self.theta_raw.requires_grad_(False)
    #
    #     # 只给网络建 LBFGS
    #     optA = torch.optim.LBFGS(
    #         self.dnn.parameters(),
    #         lr=1.0,
    #         max_iter=max_iter_A,
    #         max_eval=max_iter_A,
    #         history_size=50,
    #         tolerance_grad=1e-12,
    #         tolerance_change=1e-12,
    #         line_search_fn="strong_wolfe"
    #     )
    #
    #     stateA = {"n_closure": 0, "last_loss": None}
    #
    #     def closureA():
    #         optA.zero_grad(set_to_none=True)
    #         loss = self.loss_fun(stage="A")  # 关键：A阶段loss
    #         if torch.isnan(loss) or torch.isinf(loss):
    #             raise RuntimeError("NaN/Inf loss in LBFGS-A closure")
    #         loss.backward()
    #         stateA["n_closure"] += 1
    #         stateA["last_loss"] = float(loss.detach().cpu())
    #         if verbose and (stateA["n_closure"] % print_every == 0):
    #             print(f"[LBFGS-A closure {stateA['n_closure']}] loss = {stateA['last_loss']:.6e} "
    #                   f"theta={float(self.theta().detach().cpu()):.4f}")
    #         return loss
    #
    #     self.dnn.train()
    #     optA.step(closureA)
    #
    #     # ---------------------------
    #     # Stage B: optimize theta only
    #     # ---------------------------
    #     for p in self.dnn.parameters():
    #         p.requires_grad_(False)
    #     self.theta_raw.requires_grad_(True)
    #
    #     # 只给 theta 建 LBFGS（参数很少，max_iter 不需要大）
    #     optB = torch.optim.LBFGS(
    #         [self.theta_raw],
    #         lr=0.5,  # theta 用小一点更稳；你也可以 1.0
    #         max_iter=max_iter_B,
    #         max_eval=max_iter_B,
    #         history_size=10,
    #         tolerance_grad=1e-12,
    #         tolerance_change=1e-12,
    #         line_search_fn="strong_wolfe"
    #     )
    #
    #     stateB = {"n_closure": 0, "last_loss": None}
    #     theta_start = float(self.theta().detach().cpu())
    #
    #     def closureB():
    #         optB.zero_grad(set_to_none=True)
    #         loss = self.loss_fun(stage="B")  # 关键：B阶段loss（以L_work/能量为主）
    #         if torch.isnan(loss) or torch.isinf(loss):
    #             raise RuntimeError("NaN/Inf loss in LBFGS-B closure")
    #         loss.backward()
    #         stateB["n_closure"] += 1
    #         stateB["last_loss"] = float(loss.detach().cpu())
    #         if verbose and (stateB["n_closure"] % (print_every*0.2) == 0):
    #             g = self.theta_raw.grad
    #             print(f"[LBFGS-B closure {stateB['n_closure']}] loss = {stateB['last_loss']:.6e} "
    #                   f"theta={float(self.theta().detach().cpu()):.4f} "
    #                   f"grad={None if g is None else float(g.detach().cpu())}")
    #         return loss
    #
    #     optB.step(closureB)

        # （可选）信赖域：限制 B 阶段 theta 变化幅度，避免冲边界
        # with torch.no_grad():
        #     th_new = float(self.theta().detach().cpu())
        #     th_clamped = max(theta_start - 0.05, min(theta_start + 0.05, th_new))  # ±0.05
        #     # 写回 theta_raw
        #     s = (th_clamped - 0.02) / 0.96
        #     s = max(1e-6, min(1 - 1e-6, s))
        #     self.theta_raw.copy_(torch.tensor(
        #         float(torch.log(torch.tensor(s / (1 - s)))),
        #         device=self.theta_raw.device, dtype=self.theta_raw.dtype
        #     ))

        # 恢复：让网络参数可训练，theta可训练（给后续Adam或下一步）
        # for p in self.dnn.parameters():
        #     p.requires_grad_(True)
        # self.theta_raw.requires_grad_(True)

        # 运行 LBFGS
        # self.optimizer.step(closure)

        # step 完成后，重新算一次“真正最终”的 loss（避免 last_loss 不是最终点）

    def train(self,
              adam_A_steps,
              lbfgs_A_iters,
              adam_B_steps,
              lbfgs_B_iters):

        # 1) Adam 训练网络
        self.train_adam_A(adam_A_steps)

        # 2) LBFGS 精修网络
        self.train_lbfgs_A(max_iter=lbfgs_A_iters)

        # 3) Adam 微调 theta
        self.train_adam_B(adam_B_steps, work_tol=1e-11, patience=50)

        # 4) LBFGS 精修 theta
        # self.train_lbfgs_A(max_iter=lbfgs_A_iters)
        # self.train_lbfgs_B(max_iter=lbfgs_B_iters)

        # 恢复全部可训练
        for p in self.dnn.parameters():
            p.requires_grad_(True)
        self.theta_raw.requires_grad_(True)



def run_torch0():
    testCase = 'drop0'

    '''Network layout'''
    q = 16
    layers = [2, 50, 50, 50, 50, 50, 2]

    '''Read time step from file'''
    TempDisc = scipy.io.loadmat('D:/IC_BC/' + testCase + '_torch/timeStep.mat')
    dt = TempDisc['dt'][0, 0]
    idt = TempDisc['idt'][0]
    t_step = int(idt[0])
    # idt = np.delete(idt, 0)
    scipy.io.savemat('D:/IC_BC/' + testCase + '_torch/timeStep.mat', {'dt': dt, 'idt': idt})

    print('tstep: %d' % t_step)

    '''Read model parameter from file'''
    IC = scipy.io.loadmat('D:/IC_BC/' + testCase + '_torch/IC_t' + str(t_step - 1) + '.mat')['IC']
    BC = scipy.io.loadmat('D:/IC_BC/' + testCase + '_torch/BC_t' + str(t_step - 1) + '.mat')
    variables_dict = {}

    '''Initial conditions'''
    x = IC[:, 0].flatten()[:, None]
    y = IC[:, 1].flatten()[:, None]
    u0 = IC[:, 2:5]
    rho0 = IC[:, 5].flatten()[:, None]

    miux0 = 0
    miuy0 = 0
    gradients_x1 = np.full_like(x, 0.4)  # 根据需要替换为实际计算
    gradients_x2 = np.full_like(x, 0)  # 根据需要替换为实际计算
    gradients_y1 = np.full_like(x, 0)  # 根据需要替换为实际计算
    gradients_y2 = np.full_like(x, -0.4)  # 根据需要替换为实际计算

    #         U2_hat_x = U1_hat_x - 1.44*(X-2.5)*self.dt #+(U1_hat_x - (X-2.5)*self.dt)*self.dt/2
    #         U2_hat_y = U1_hat_y - 1.44*(Y-2.5)*self.dt
    gradients_x1_u2 = gradients_x1 - 1.44 * dt - 0.72 * gradients_x1 * dt * dt# self.fwd_gradients_x0_p((U2_hat_x), X)
    # gradients_x11 = gradients_x1 * x1
    gradients_x2_u2 = np.full_like(x, 0)  # self.fwd_gradients_x0_p((U2_hat_x), Y)
    gradients_y1_u2 = np.full_like(x, 0)  # self.fwd_gradients_x0_p((U2_hat_y), X)
    gradients_y2_u2 = gradients_y2 - 1.44 * dt - 0.72 * gradients_y2 * dt * dt # self.fwd_gradients_x0_p((U2_hat_y), Y)
    # 计算转换矩阵的各个分量
    gradients_x1x = gradients_x1 * dt + 1 - 0.72 * dt * dt - 0.36 * gradients_x1 * dt * dt * dt
    gradients_x1y = gradients_x2 * dt
    gradients_y1x = gradients_y1 * dt
    gradients_y1y = gradients_y2 * dt + 1 - 0.72 * dt * dt - 0.36 * gradients_y2 * dt * dt * dt

    # 构建2x2矩阵
    tensor_combined = np.stack([gradients_x1x, gradients_x1y, gradients_y1x, gradients_y1y], axis=1)
    tensor_combined = tensor_combined.reshape(-1, 2, 2)

    # 计算矩阵的逆矩阵
    inverse_matrices = np.linalg.inv(tensor_combined)

    # 提取逆矩阵的各个分量
    invgradients_x1x = inverse_matrices[:, 0, 0].reshape(-1, 1)
    invgradients_x1y = inverse_matrices[:, 0, 1].reshape(-1, 1)
    invgradients_y1x = inverse_matrices[:, 1, 0].reshape(-1, 1)
    invgradients_y1y = inverse_matrices[:, 1, 1].reshape(-1, 1)

    # 计算最终的梯度
    gradients_x1u2 = invgradients_x1x * gradients_x1 + invgradients_y1x * gradients_x2
    gradients_x1v2 = invgradients_x1y * gradients_y1 + invgradients_y1y * gradients_y2
    gradients_y2u2 = invgradients_x1x * gradients_x1 + invgradients_y1x * gradients_x2
    gradients_y2v2 = invgradients_x1y * gradients_y1 + invgradients_y1y * gradients_y2
    divU2 = (gradients_x1u2 + gradients_y2v2)
    U0_x = u0[:, 0]
    U0_y = u0[:, 1]
    U1_x = (u0[:, 0:1]-1.44* (x.reshape(-1, 1)+0.5 * u0[:, 0:1] * dt) * dt  + U0_x.reshape(-1, 1))*0.5
        #(u0[:, 0].reshape(-1, 1) - 1.44 * (x.reshape(-1, 1)+ 0.5 * u0[:, 0:1] * dt) * dt + U0_x.reshape(-1, 1))*0.5 # + 0.5 * u0[:, 0:1] * dt
    U1_y = (u0[:, 1:2]-1.44* (y.reshape(-1, 1)+0.5 * u0[:, 1:2] * dt) * dt  + U0_y.reshape(-1, 1))*0.5
        #(u0[:, 1].reshape(-1, 1) - 1.44 * (y.reshape(-1, 1)+ 0.5 * u0[:, 1:2] * dt) * dt + U0_y.reshape(-1, 1))*0.5  # * 2 / (2+1.44*dt*dt)
    x_out = x.reshape(-1, 1) + dt * (U0_x.reshape(-1, 1) + U1_x.reshape(-1, 1)) / 2
    y_out = y.reshape(-1, 1) + dt * (U0_y.reshape(-1, 1) + U1_y.reshape(-1, 1)) / 2
    # Mx = np.hstack([U1_x, U0_x.reshape(-1, 1)])  # shape: (N, 2)
    # My = np.hstack([U1_y, U0_y.reshape(-1, 1)])  # shape: (N, 2)
    # gradients_x2_u2, gradients_y1_u2, U2_hat_x, U2_hat_y, gradients_x1, gradients_x1_u2, gradients_y2_u2,gradients_x1x,gradients_x1y,gradients_y1x,gradients_y1y, gradients_y2
    Uxy = gradients_x2_u2
    Uyx = gradients_y1_u2
    Uxx = gradients_x1_u2
    Uyy = gradients_y2_u2
    P = np.zeros_like(x)

    # plot(x[:], y[:], Uxy[:], 'aP-s1', testCase, t_step)
    # plot(x[:], y[:], Uyx[:], 'aP_s0', testCase, t_step)
    # plot(x[:], y[:], gradients_x1[:], 'aPx', testCase, t_step)
    # plot(x[:], y[:], gradients_y2[:], 'aPy', testCase, t_step)
    # plot(x[:], y[:], divU2[:], 'absdiv_t', testCase, t_step)
    # plot(x[:], y[:], Uxx[:], 'pressure_x_t0', testCase, t_step)
    # plot(x[:], y[:], Uyy[:], 'pressure_y_t0', testCase, t_step)
    # plot(x[:], y[:], U0_x[:], 'x0-velocity_t', testCase, t_step)
    # plot(x[:], y[:], U0_y[:], 'y0-velocity_t', testCase, t_step)
    # plot(x[:], y[:], U1_x[:], 'xs-velocity_t', testCase, t_step)
    # plot(x[:], y[:], U1_y[:], 'ys-velocity_t', testCase, t_step)
    print(U0_x.reshape(-1, 1).shape, x_out.reshape(-1, 1).shape, x.reshape(-1, 1).shape)
    IC_p0 = np.concatenate((U0_x.reshape(-1, 1), U0_y.reshape(-1, 1), divU2.reshape(-1, 1), x_out.reshape(-1, 1), y_out.reshape(-1, 1), \
                            Uxy.reshape(-1, 1), Uyx.reshape(-1, 1), U1_x.reshape(-1, 1), U1_y.reshape(-1, 1), P.reshape(-1, 1), \
                            gradients_x1_u2.reshape(-1, 1), gradients_y2_u2.reshape(-1, 1),gradients_x1x.reshape(-1, 1),\
                            gradients_x1y.reshape(-1, 1),gradients_y1x.reshape(-1, 1),gradients_y1y.reshape(-1, 1)), axis=1)
    IC_p = np.concatenate((x.reshape(-1, 1), y.reshape(-1, 1), divU2.reshape(-1, 1), U1_x.reshape(-1, 1), U1_y.reshape(-1, 1)), axis=1)
    scipy.io.savemat('D:/IC_BC/' + testCase + '0_torch/IC_p0_t' + str(t_step-1) + '.mat', {'IC': IC_p0})
    scipy.io.savemat('D:/IC_BC/' + testCase + '0_torch/IC_t' + str(t_step -1) + '.mat', {'IC': IC_p})

def run_torch():
    testCase = 'drop0'

    '''Network layout'''
    q = 16
    layers = [2, 50, 50, 4]

    '''Read time step from file'''
    TempDisc = scipy.io.loadmat(f'D:/IC_BC/{testCase}_torch/timeStep.mat')
    dt = float(TempDisc['dt'][0, 0])

    idt = TempDisc['idt'].reshape(-1)  # 变成 1D
    t_step = int(idt[0])

    idt = idt[1:]  # 弹出一个
    scipy.io.savemat(f'D:/IC_BC/{testCase}_torch/timeStep.mat', {'dt': dt, 'idt': idt})

    print('tstep:', t_step)

    '''Read model parameter from file'''
    IC = scipy.io.loadmat('D:/IC_BC/' + testCase + '_torch/IC_t' + str(t_step - 1) + '.mat')['IC']
    BC = scipy.io.loadmat('D:/IC_BC/' + testCase + '_torch/BC_t' + str(t_step - 1) + '.mat')
    IC_p = scipy.io.loadmat('D:/IC_BC/' + testCase + '0_torch/IC_p0_t' + str(t_step - 1) + '.mat')['IC']
    variables_dict = {}
    start_time = time.time()
    '''Initial conditions'''
    x_star = IC_p[:, 3].flatten()[:, None]
    y_star = IC_p[:, 4].flatten()[:, None]
    x = IC[:, 0].flatten()[:, None]
    y = IC[:, 1].flatten()[:, None]
    u0 = IC[:, 2:5]
    u1 = IC[:, 2:6]
    rho0 = IC[:, 5].flatten()[:, None]
    divU_out = IC_p[:, 2].flatten()[:, None]
    Uxy = IC_p[:, 5].flatten()[:, None]
    Uyx = IC_p[:, 6].flatten()[:, None]
    Uxx = IC_p[:, 10].flatten()[:, None]
    Uyy = IC_p[:, 11].flatten()[:, None]
    x1x = IC_p[:, 12].flatten()[:, None]
    x1y = IC_p[:, 13].flatten()[:, None]
    y1x = IC_p[:, 14].flatten()[:, None]
    y1y = IC_p[:, 15].flatten()[:, None]
    U0_x = u0[:, 0].flatten()[:, None]
    U0_y = u0[:, 1].flatten()[:, None]
    U1_x = IC_p[:, 7:8]#.flatten()[:, None]
    U1_y = IC_p[:, 8:9].flatten()[:, None]
    P_plot = u0[:, 2].flatten()[:, None]
    Mx = np.hstack([U1_x, U0_x.reshape(-1, 1),U1_x*2 -U0_x.reshape(-1, 1)])  # shape: (N, 2)
    My = np.hstack([U1_y, U0_y.reshape(-1, 1),U1_y*2 -U0_y.reshape(-1, 1)])  # shape: (N, 2)
    mu = 0.01  # dynamic viscosity

    id_u1_p = BC['id_u1_p']
    # id_u1_x = BC['id_u1_x']
    # id_u1_y = BC['id_u1_y']
    # id_u1_p = np.array(id_u1_p).reshape(len(id_u1_p), 1)
    # for i in range(id_u1_p.shape[1]):
    #     id_u1_p[0,i] = int(id_u1_p[0,i])
    # a=len(id_u1_p)
    id_u1_p.astype(int)
    print(id_u1_p.dtype)
    id_free_p = BC['id_u1_p']
    # id_free_x = BC['id_free_x'][0]
    # id_free_y = BC['id_free_y'][0]
    # id_same = BC['id_same'][0]
    # id_free = BC['id_free'][0]
    # sim_id_u1_p = np.intersect1d(id_same, id_u1_p)

    matrix_0 = np.concatenate((x[:], y[:]), axis=1)
    # print(matrix_0.shape,type(matrix_0))
    '''Lower and upper bounds'''
    lb = np.array([np.min(x), np.min(y)])
    ub = np.array([np.max(x), np.max(y)])
    layers = [2, 50, 50, 50, 1]

    div_u0 = np.zeros_like(u1)
    div_u0[:, 0:1] = Uxx
    div_u0[:, 1:2] = Uxy
    div_u0[:, 2:3] = Uyx
    div_u0[:, 3:4] = Uyy
    div_u1 = np.zeros_like(u1)
    div_u1[:, 0:1] = x1x
    div_u1[:, 1:2] = x1y
    div_u1[:, 2:3] = y1x
    div_u1[:, 3:4] = y1y

    '''build model'''
    start_time = time.time()
    model = FCN(id_u1_p, x, y, rho0[:], div_u0, div_u1,layers, dt, lb, ub, q, mu,
                              testCase, t_step, variables_dict, id_free_p,Mx, My)
    model.A_theta_mode = "fast"  # "true" (full autograd chain) / "mid" / "fast"

    ckpt_dir = f"D:/IC_BC/{testCase}_torch/ckpt"
    os.makedirs(ckpt_dir, exist_ok=True)

    ckpt_last = os.path.join(ckpt_dir, "last.pt")

    # ---- decide mode ----
    do_warmstart = (t_step > 1) and os.path.exists(ckpt_last)
    do_partial_reset = (t_step > 1) and ((t_step - 1) % 6 == 0)  # step 11,21,31,...

    # ---- load previous step weights if available ----
    if do_warmstart:
        sd = torch.load(ckpt_last, map_location=device)
        model.dnn.load_state_dict(sd, strict=True)
        # model.dnn.reset_last_layers(n_last=4, gain=1.0)
        print(f"[ckpt] warm-start from {ckpt_last}")

        if do_partial_reset:
            # partial reset last layers (recommend 1 or 2)
            model.dnn.reset_last_layers(n_last=4, gain=1.0)
            # 也可以重置 2 层：model.dnn.reset_last_layers(n_last=2)
            print(f"[ckpt] partial reset at t_step={t_step}")
    else:
        print("[ckpt] no warm-start (fresh init)")
    '''Optimization'''

    'L-BFGS Optimizer'
    start_time = time.time()

    # ---------- schedule knobs ----------
    ADAM_INIT = 5000  # 第1步（冷启动）Adam
    ADAM_WARM = 3000  # warm-start 步 Adam（大幅减少）
    ADAM_RESET = 15000  # 每11步 partial reset 那一步 Adam（中等偏大）

    LBFGS_INIT = 3000
    LBFGS_WARM = 1500  # warm-start 步 LBFGS（少量精修）
    LBFGS_RESET = 10000  # reset 步 LBFGS（多一点）

    Theta_ADAM = 7000
    Theta_LBFGS = 300
    # flags
    # do_partial_reset = (t_step > 1) and ((t_step - 1) % RESET_EVERY == 0)
    # do_warmstart = (t_step > 1) and os.path.exists(ckpt_last)

    if t_step == 1:
        adamSteps, lbfgsSteps = ADAM_INIT, LBFGS_INIT
    elif do_partial_reset:
        adamSteps, lbfgsSteps = ADAM_RESET, LBFGS_RESET
    else:
        adamSteps, lbfgsSteps = ADAM_WARM, LBFGS_WARM

    model.train(adamSteps, lbfgsSteps, Theta_ADAM, Theta_LBFGS)
    model.dnn.eval()
    # for p in model.dnn.parameters():
    #     p.requires_grad_(False)
    # ---- save for next step ----
    torch.save(model.dnn.state_dict(), ckpt_last)
    if (t_step % 10) == 0:
        torch.save(model.dnn.state_dict(), os.path.join(ckpt_dir, f"anchor_t{t_step}.pt"))
    print(f"[ckpt] saved -> {ckpt_last}")


    elapsed = time.time() - start_time
    print('Training time: %.2f' % (elapsed))

    # predict

    x0 = torch.tensor(x, requires_grad=True).float().to(device)
    y0 = torch.tensor(y, requires_grad=True).float().to(device)
    u00 = torch.tensor(div_u0, requires_grad=False).float().to(device)
    u11 = torch.tensor(div_u1, requires_grad=False).float().to(device)
    x_out, y_out, p_na0, p_na1, p_stages_out, divU1, Uxx, Uxy, Uyx, Uyy, x1x, x1y, y1x, y1y,inv = model.predict(x0, y0,u00,u11)
    p_na0 = p_na0.cpu().detach()
    p_na1 = p_na1.cpu().detach()
    divU1 = divU1.cpu().detach()
    Uxx = Uxx.cpu().detach()
    Uxy = Uxy.cpu().detach()
    Uyx = Uyx.cpu().detach()
    Uyy = Uyy.cpu().detach()
    x1x = x1x.cpu().detach()
    x1y = x1y.cpu().detach()
    y1x = y1x.cpu().detach()
    y1y = y1y.cpu().detach()
    U2_x = U1_x*2 -U0_x.reshape(-1, 1) - p_na0.numpy() * dt
    U2_y = U1_y*2 -U0_y.reshape(-1, 1)  - p_na1.numpy() * dt
    p_stages = p_stages_out.cpu().detach()
    x_out = x_out.cpu()
    y_out = y_out.cpu()
    # P_plot = P_plot.cpu()
    # print(U1_x.shape)

    # error in incompressibility
    # error_incomp = np.linalg.norm(divU_out, 2)

    # print elapsed time
    elapsed_time = time.time() - start_time
    print('Total elapsed: %e' % (elapsed_time))

    '''Update solution'''
    U0_x_plot = np.zeros((len(y), 1))
    U0_y_plot = np.zeros((len(y), 1))
    U1_x_plot = np.zeros((len(y), 1))
    U1_y_plot = np.zeros((len(y), 1))

    U0_x_plot[:, 0] = np.transpose(U1_x[:, 0])
    U0_y_plot[:, 0] = np.transpose(U1_y[:, 0])
    U1_x_plot[:, 0] = np.transpose(U2_x[:, 0])
    U1_y_plot[:, 0] = np.transpose(U2_y[:, 0])

    u0[:, 0] = U1_x_plot[:, 0]
    u0[:, 1] = U1_y_plot[:, 0]
    u0[:, 2] =p_stages[:, 0]
    # ux = np.transpose(gradx[:, q])
    # uxx = np.transpose(gradxx[:, q])
    '''Update coordinates (x,y) and density'''
    x = x + (U2_x + U0_x)/2 * dt
    y = y + (U2_y + U0_y)/2 * dt
    U1_x = (U2_x - 1.44*(x+0.5*U2_x*dt) * dt + U2_x)*0.5#+ (U2_x) * dt / 3  +0.5*U2_x*dt
    U1_y = (U2_y - 1.44*(y+0.5*U2_y*dt) * dt + U2_y)*0.5  #- (y  - 2.5) * dt #+ (U2_y - (y - 2.5) * dt) * dt  +0.5*U2_y*dt
    # U_starx = U2_x - 1.44*(x +0.5*U2_x*dt) * dt + U2_x
    # U_stary = U2_y - 1.44*(y +0.5*U2_y*dt) * dt + U2_y
    # U_x_plot[:, 0] = np.transpose(p_stages[:, 0].numpy())
    # U_y_plot[:, 0] = np.transpose(p_stages[:, 1])

    # u0[:, 0] = U_x_plot[:, 0]
    # u0[:, 1] = U_y_plot[:, 0]
    # u0[:, 2] = U_out[:, 2]

    '''Update coordinates (x,y) and density'''
    # x = x_out
    # y = y_out

    '''Update index list'''
    # x, y, id_u1_x, id_u1_y, u0 = updateWall(x, y, id_u1_x, id_u1_y, u0)

    for iter in range(0, len(id_u1_p)):
        if (x[iter] < 1e-3):
            id_u1_p = np.delete(id_u1_p, iter)

    # id_free_x = np.arange(0, len(x), 1)
    # id_free_x = np.delete(id_free_x, id_u1_x)
    #
    # id_free_y = np.arange(0, len(y), 1)
    # id_free_y = np.delete(id_free_y, id_u1_y)

    '''Plot field'''
    U_mag_plot = np.sqrt(np.square(U1_x_plot) + np.square(U1_y_plot))
    # x_plot = x.detach().numpy()
    # y_plot = y.detach().numpy()
    # plot(x[id_free_y], y[id_free_y], P_plot[id_free_y], 'pressure_t', testCase, t_step)
    # plot(x[id_same], y[id_same], U_x_plot[id_same], 'x-velocity_t', testCase, t_step)
    # plot(x[id_same], y[id_same], U_y_plot[id_same], 'y-velocity_t', testCase, t_step)
    # plot(x[id_same], y[id_same], U_mag_plot[id_same], 'velocity_magnitude_t', testCase, t_step)
    # print(P_plot.shape)
    plot(x[:], y[:], divU1[:], 'divU1_t', testCase, t_step)
    plot(x[:], y[:], p_stages[:], 'pressure_t', testCase, t_step)
    # plot(x[:], y[:], U1_x_plot[:], 'x-velocity_t', testCase, t_step)
    # plot(x[:], y[:], U1_y_plot[:], 'y-velocity_t', testCase, t_step)
    # plot(x[:], y[:], U_mag_plot[:], 'velocity_magnitude_t', testCase, t_step)
    # plot(x[:], y[:], Uxx[:], 'Ux_t', testCase, t_step)
    # plot(x[:], y[:], Uxy[:], 'Uy_t', testCase, t_step)
    # plot(x[:], y[:], Uyy[:], 'Vy_t', testCase, t_step)
    # plot(x[:], y[:], Uyx[:], 'Vx_t', testCase, t_step)
    # plot(x[:], y[:], x1x[:], 'Xx_t', testCase, t_step)
    # plot(x[:], y[:], x1y[:], 'Xy_t', testCase, t_step)
    # plot(x[:], y[:], y1x[:], 'Yx_t', testCase, t_step)
    # plot(x[:], y[:], y1y[:], 'Yy_t', testCase, t_step)
    '''Save result to file'''
    # print(x.shape, y.shape)
    IC = np.concatenate((x, y, u0, rho0, p_stages), axis=1)
    scipy.io.savemat('D:/IC_BC/' + testCase + '_torch/IC_t' + str(t_step) + '.mat', {'IC': IC})

    scipy.io.savemat('D:/IC_BC/' + testCase + '_torch/BC_t' + str(t_step) + '.mat',
                     {'id_u1_p': id_u1_p})

    # 'id_free_x': id_free_x, 'id_free_y': id_free_y, 'id_free_p': id_free_p, 'id_free': id_free
    IC_p0 = np.concatenate((U0_x.reshape(-1, 1), U0_y.reshape(-1, 1), divU1.reshape(-1, 1), x.reshape(-1, 1), y.reshape(-1, 1), Uxy.reshape(-1, 1), Uyx.reshape(-1, 1),
                            U1_x.reshape(-1, 1), U1_y.reshape(-1, 1), P_plot.reshape(-1, 1), Uxx.reshape(-1, 1), Uyy.reshape(-1, 1), x1x.reshape(-1, 1),
                            x1y.reshape(-1, 1), y1x.reshape(-1, 1), y1y.reshape(-1, 1), p_na0.reshape(-1, 1), p_na1.reshape(-1, 1)), axis=1)
    scipy.io.savemat('D:/IC_BC/' + testCase + '0_torch/IC_p0_t' + str(t_step) + '.mat', {'IC': IC_p0})

if __name__ == "__main__":

    testCase = 'drop0'

    # time increment and number of steps
    dt = 2e-2
    t_nn_steps = 3000
    t_start = 0
    l = 0.01
    idt = np.arange(t_start + 1 , t_start + t_nn_steps + 2, 1, dtype=np.float32)
    scipy.io.savemat('D:/IC_BC/' + testCase + '_torch/timeStep.mat', {'dt': dt, 'idt': idt})

    # Initial and boundary conditions
    x, y, id_u1_p, Exact = init.damBreak_twoSets(testCase)
    u0 = Exact

    lb = np.array([0, 0])
    ub = np.array([0.4, 0.4])

    # material parameter
    rho0 = np.full(len(x), 997).flatten()[:, None]  # density

    '''Save initial data to file'''
    IC = np.concatenate((x, y, u0, rho0, rho0), axis=1)

    scipy.io.savemat('D:/IC_BC/' + testCase + '_torch/IC_t0.mat', {'IC': IC})
    scipy.io.savemat('D:/IC_BC/' + testCase + '_torch/BC_t0.mat',
                     {'id_u1_p': id_u1_p})
    '''plot initial data'''
    if (t_start == 0):
        U_x_plot = u0[:,0]
        U_y_plot = u0[:,1]
        P_plot = u0[:,2]

        U_mag_plot = np.sqrt(np.square(U_x_plot) + np.square(U_y_plot))

        # plot
        plot(x[id_u1_p], y[id_u1_p], P_plot[id_u1_p], 'pressure_t', testCase, 0)
        plot(x[:], y[:], U_x_plot[:], 'x-velocity_t', testCase, 0)
        plot(x[id_u1_p], y[id_u1_p], U_y_plot[id_u1_p], 'y-velocity_t', testCase, 0)
        plot(x[id_u1_p], y[id_u1_p], U_mag_plot[id_u1_p], 'velocity_magnitude_t', testCase, 0)
        #        plot(x[id_same], y[id_same], P_plot[id_same], 'divergence_t', testCase, 0)
    #     for t_step in range(1, t_nn_steps + 1):
    #         processes = []
    #         for rank in range(1):
    #             device = torch.device("cuda:0")  # Specify the GPU device
    #             process = torch.multiprocessing.Process(target=run_torch, args=(rank, device))
    #             processes.append(process)
    #             process.start()
    #
    #         for process in processes:
    #             process.join()
    # run_torch()
    '''Loop over time steps'''
    for t_start in range(0, t_nn_steps + 1):
        if t_start == 0:
            run_torch0()
        run_torch()
        # device = torch.device("cuda:0")
        # if (t_start == 0):
        #     p0 = torch.multiprocessing.Process(target=run_torch0)
        #     p0.start()
        #     p0.join()
        # p = torch.multiprocessing.Process(target=run_torch)
        # p.start()
        # p.join()
