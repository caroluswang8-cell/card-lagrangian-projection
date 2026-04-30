import numpy as np
import matplotlib.pyplot as plt


def plotInitialCondition(x, y, u0, idu1, testCase, BC_type):
    """Plot selected points and save the figure."""
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    u0 = np.asarray(u0).reshape(-1)
    idu1 = np.asarray(idu1, dtype=int).reshape(-1)

    fig, ax = plt.subplots(1)
    plt.scatter(x[idu1], y[idu1], c=u0[idu1], cmap='RdBu_r')
    cb = plt.colorbar()
    for lbl in cb.ax.yaxis.get_ticklabels():
        lbl.set_fontsize(20)

    ax.tick_params(axis='both', labelsize=20)
    plt.savefig(f'C:/IC_BC/figures/{testCase}_torch/{BC_type}.png')
    plt.close()


def refine(x_coarse, nx):
    """Refine a 1D coordinate array by inserting nx points per interval."""
    x_coarse = np.asarray(x_coarse).reshape(-1)
    x_fine = np.empty(0, dtype=float)
    for i in range(len(x_coarse) - 1):
        tmp = np.linspace(x_coarse[i], x_coarse[i + 1], nx)
        x_fine = np.append(x_fine, tmp)
    return np.unique(x_fine)


def _perimeter_mask(x, y, x_min, x_max, y_min, y_max, atol=1e-12):
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    return (
        np.isclose(x, x_min, atol=atol)
        | np.isclose(x, x_max, atol=atol)
        | np.isclose(y, y_min, atol=atol)
        | np.isclose(y, y_max, atol=atol)
    )


def createList(x, y, x_min, x_max, y_min, y_max, testCase=None):
    """
    Recompute boundary/free indices for a generic point cloud.

    Returns the same tuple structure as the original file:
    x, y, id_u1_x, id_free_x, id_u1_y, id_free_y, id_u1_p, id_free_p, T, id_free
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    id_u1_x = np.where(np.isclose(x[:, 0], x_min))[0]   # left boundary
    id_u1_y = np.where(np.isclose(y[:, 0], y_min))[0]   # bottom boundary
    id_u1_p = np.where(_perimeter_mask(x[:, 0], y[:, 0], x_min, x_max, y_min, y_max))[0]

    id_free_x = np.setdiff1d(np.arange(len(x)), id_u1_x)
    id_free_y = np.setdiff1d(np.arange(len(x)), id_u1_y)
    id_free_p = np.setdiff1d(np.arange(len(x)), id_u1_p)
    id_free = np.arange(len(x))

    T = np.zeros((len(x), 3), dtype=float)
    return x, y, id_u1_x, id_free_x, id_u1_y, id_free_y, id_u1_p, id_free_p, T, id_free


def custom_series_sum(L, rho, omega, x_star, y_star, m_max, n_max):
    """Pressure-like analytic series used in the original file."""
    x_star = np.asarray(x_star, dtype=float)
    y_star = np.asarray(y_star, dtype=float)

    result = np.zeros_like(x_star, dtype=float)
    for m in range(1, m_max + 1, 2):
        for n in range(1, n_max + 1, 2):
            term1 = -32.0 * (omega ** 2) / (m * n * np.pi ** 2)
            term2 = np.sin(m * np.pi * x_star / L) * np.sin(n * np.pi * y_star / L)
            term3 = 1.0 / ((n * np.pi / L) ** 2 + (m * np.pi / L) ** 2)
            result += term1 * term2 * term3
    return rho * result


def _extra_boundary_points(x_min, x_max, y_min, y_max, n_per_edge, boundary_refine):
    """
    Generate additional boundary points between the original boundary nodes.
    boundary_refine=1 means no extra points.
    boundary_refine=4 means each original edge interval is split into 4 parts,
    so 3 new points are inserted inside every original interval.
    """
    if boundary_refine <= 1:
        return np.empty((0, 1)), np.empty((0, 1))

    xs = np.linspace(x_min, x_max, n_per_edge)
    ys = np.linspace(y_min, y_max, n_per_edge)

    pts = []

    # bottom: y = y_min
    for i in range(len(xs) - 1):
        seg = np.linspace(xs[i], xs[i + 1], boundary_refine + 1)[1:-1]
        for xv in seg:
            pts.append((xv, y_min))

    # right: x = x_max
    for i in range(len(ys) - 1):
        seg = np.linspace(ys[i], ys[i + 1], boundary_refine + 1)[1:-1]
        for yv in seg:
            pts.append((x_max, yv))

    # top: y = y_max
    for i in range(len(xs) - 1):
        seg = np.linspace(xs[i], xs[i + 1], boundary_refine + 1)[1:-1]
        for xv in seg:
            pts.append((xv, y_max))

    # left: x = x_min
    for i in range(len(ys) - 1):
        seg = np.linspace(ys[i], ys[i + 1], boundary_refine + 1)[1:-1]
        for yv in seg:
            pts.append((x_min, yv))

    pts = np.array(pts, dtype=float)
    if pts.size == 0:
        return np.empty((0, 1)), np.empty((0, 1))

    pts = np.unique(np.round(pts, 14), axis=0)
    return pts[:, 0:1], pts[:, 1:2]


def damBreak_twoSets(testCase="lidcavity", n_per_L=31, boundary_refine=2, save_plot=False):
    """
    Build the original [0,1]x[0,1] sampling grid, then add extra boundary points.

    Returns:
        x_sim, y_sim : updated sampling coordinates in [0,1]x[0,1], shape (N,1)
        id_u1_p      : indices of all boundary points in the updated point set
        T            : updated physical values for all N points, shape (N,3)

    Notes:
        - The original code computed T on the physical domain [-L, L]^2 while
          x_sim, y_sim lived on the shifted domain [0,1]^2.
        - Here we preserve that logic exactly:
              x_phys = x_sim - 0.5
              y_phys = y_sim - 0.5
    """
    L = 5e-1

    # Sampling domain in shifted coordinates: [0, 1] x [0, 1]
    x_min_sim, x_max_sim = -L + 0.5, L + 0.5
    y_min_sim, y_max_sim = -L + 0.5, L + 0.5

    x_tmp = np.linspace(x_min_sim, x_max_sim, n_per_L)
    y_tmp = np.linspace(y_min_sim, y_max_sim, n_per_L)
    x_grid, y_grid = np.meshgrid(x_tmp, y_tmp)

    x_sim_base = x_grid.reshape(-1, 1)
    y_sim_base = y_grid.reshape(-1, 1)

    # Add extra boundary samples only on the perimeter of the shifted domain
    x_bnd_extra, y_bnd_extra = _extra_boundary_points(
        x_min_sim, x_max_sim, y_min_sim, y_max_sim, n_per_L, boundary_refine
    )
    x_bnd_extra1, y_bnd_extra1 = _extra_boundary_points(
        x_min_sim, x_max_sim, y_min_sim, y_max_sim, n_per_L, boundary_refine*10
    )
    # Updated full point set
    if len(x_bnd_extra) > 0:
        x_sim = np.vstack([x_sim_base, x_bnd_extra])
        y_sim = np.vstack([y_sim_base, y_bnd_extra])
        x_sim1 = np.vstack([x_sim_base, x_bnd_extra1])
        y_sim1 = np.vstack([y_sim_base, y_bnd_extra1])
    else:
        x_sim = x_sim_base.copy()
        y_sim = y_sim_base.copy()

    # Recompute all boundary-related indices on the updated point set
    x_sim, y_sim, id_u1_x, id_free_x, id_u1_y, id_free_y, id_u1_p, id_free_p, T, id_free = createList(
        x_sim, y_sim, x_min_sim, x_max_sim, y_min_sim, y_max_sim, testCase
    )
    x_sim1, y_sim1, id_u1_x1, id_free_x1, id_u1_y1, id_free_y1, id_u1_p1, id_free_p1, T1, id_free1 = createList(
        x_sim1, y_sim1, x_min_sim, x_max_sim, y_min_sim, y_max_sim, testCase
    )
    # Map shifted coordinates [0,1] -> physical coordinates [-0.5,0.5]
    x_phys = x_sim - 0.5
    y_phys = y_sim - 0.5
    x_phys1 = x_sim1 - 0.5
    y_phys1 = y_sim1 - 0.5

    rho = 1000.0
    omega = 20.0
    m_max = 3
    n_max = 3

    P = custom_series_sum(1.0, rho, omega, x_phys, y_phys, m_max, n_max) / 997.0

    # Update all outputs consistently for the NEW total number of points
    T[:, 0] = y_phys[:, 0] * omega
    T[:, 1] = -x_phys[:, 0] * omega
    T[:, 2] = P[:, 0]
    T1[:, 0] = y_phys1[:, 0] * omega
    T1[:, 1] = -x_phys1[:, 0] * omega
    T1[:, 2] = x_phys1[:, 0] * 0
    if save_plot:
        plt.scatter(x_sim[:, 0], y_sim[:, 0], s=8)
        plt.savefig(f'C:/IC_BC/figures/{testCase}_torch/subset.png')
        plt.close()

    return x_sim, y_sim, id_u1_p, T, x_sim1, y_sim1, id_u1_p1, T1


# Module-level outputs to stay compatible with "import lidcavity as init"
testCase = "lidcavity"
x_sim, y_sim, id_u1_p, T, x_sim1, y_sim1, id_u1_p1, T1 = damBreak_twoSets(testCase=testCase, n_per_L=31, boundary_refine=2, save_plot=False)
