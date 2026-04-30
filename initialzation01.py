import numpy as np

def damBreak_twoSets(testCase,
                     radius=1.0,
                     num_points=1000,
                     center=(0.0, 0.0),
                     phase_jitter=True,
                     tol=1e-10,
                     omega=-0.4,
                     add_bbox_points=True,
                     bbox_points_zero_velocity=False,
                     n_theta_outer=None,
                     keep_center=True):
    """
    内部：同心圆环圆盘采样（不要求外圈严格到 radius）
    边界：单独加一圈严格半径 = radius 的外圈（非常重要）
    并保证 outer_layer_indices 只返回这条严格边界圈的索引。

    返回:
        x, y: (N,1)
        outer_layer_indices: (N_outer,)  —— 严格边界圈点的索引
        T: (N,3)
    """
    cx, cy = center

    # ----------------------------
    # 1) 内部点：按目标点数估算 dr
    # ----------------------------
    dr = radius * np.sqrt(np.pi / max(num_points, 1))
    dr = max(dr, 1e-6)

    xs_in = []
    ys_in = []
    ring_id_in = []

    if keep_center:
        xs_in.append(cx)
        ys_in.append(cy)
        ring_id_in.append(0)

    n_rings = int(np.floor(radius / dr))
    # 只生成到 r < radius 的内圈（最后一圈不要强行到 radius）
    for k in range(1, n_rings + 1):
        r = k * dr
        if r >= radius:
            break
        n_theta = max(int(np.round(2.0 * np.pi * r / dr)), 6)
        if n_theta % 2 != 0:
            n_theta += 1
        offset = (np.random.rand() * 2*np.pi) if phase_jitter else 0.0
        theta = np.linspace(0.0, 2*np.pi, n_theta, endpoint=False) + offset
        xs_in.extend(cx + r * np.cos(theta))
        ys_in.extend(cy + r * np.sin(theta))
        ring_id_in.extend([k] * n_theta)

    x_in = np.asarray(xs_in, dtype=float).reshape(-1, 1)
    y_in = np.asarray(ys_in, dtype=float).reshape(-1, 1)
    ring_id_in = np.asarray(ring_id_in, dtype=int)

    # 内部点去重（只对内部做 round/unique，避免影响边界点）
    if len(x_in) > 0:
        xy_in = np.hstack([x_in, y_in])
        xy_in_q = np.round(xy_in / tol) * tol
        _, unique_idx = np.unique(xy_in_q, axis=0, return_index=True)
        unique_idx_sorted = np.sort(unique_idx)
        x_in = xy_in_q[unique_idx_sorted, 0:1]
        y_in = xy_in_q[unique_idx_sorted, 1:2]
        ring_id_in = ring_id_in[unique_idx_sorted]

    # ----------------------------
    # 2) 严格边界环：单独生成 + 径向投影到半径 radius
    # ----------------------------
    if n_theta_outer is None:
        # 让外圈点的弧长间距和 dr 接近
        n_theta_outer = max(int(np.round(2.0 * np.pi * radius / dr)), 32)
        if n_theta_outer % 2 != 0:
            n_theta_outer += 1

    offset = (np.random.rand() * 2*np.pi) if phase_jitter else 0.0
    theta = np.linspace(0.0, 2*np.pi, n_theta_outer, endpoint=False) + offset

    x_out = (cx + radius * np.cos(theta)).reshape(-1, 1)
    y_out = (cy + radius * np.sin(theta)).reshape(-1, 1)

    # 关键：径向投影，确保严格半径 = radius（消除 0.9996 类误差）
    dx = x_out[:, 0] - cx
    dy = y_out[:, 0] - cy
    r = np.sqrt(dx*dx + dy*dy)
    s = radius / r
    x_out[:, 0] = cx + dx * s
    y_out[:, 0] = cy + dy * s

    # ring_id：外圈用一个大的正整数（可选，仅用于标识）
    ring_id_out = np.full((n_theta_outer,), fill_value=10**9, dtype=int)

    # ----------------------------
    # 3) bbox 点（可选）：基于严格边界，所以 bbox 会严格到 ±radius
    # ----------------------------
    xs_extra = []
    ys_extra = []
    ring_id_extra = []

    if add_bbox_points:
        xmin, xmax = cx - radius, cx + radius
        ymin, ymax = cy - radius, cy + radius

        extra = np.array([
            [xmin, 0.5*(ymin + ymax)],  # left-middle
            [xmax, 0.5*(ymin + ymax)],  # right-middle
            [0.5*(xmin + xmax), ymin],  # bottom-middle
            [0.5*(xmin + xmax), ymax],  # top-middle
        ], dtype=float)

        xs_extra = extra[:, 0:1]
        ys_extra = extra[:, 1:2]
        ring_id_extra = -np.ones((4,), dtype=int)  # bbox 标记为 -1

    # ----------------------------
    # 4) 合并：内部 + 外圈 + bbox
    # ----------------------------
    x = np.vstack([x_in, x_out, xs_extra]) if len(xs_extra) else np.vstack([x_in, x_out])
    y = np.vstack([y_in, y_out, ys_extra]) if len(xs_extra) else np.vstack([y_in, y_out])
    ring_id = np.concatenate([ring_id_in, ring_id_out, ring_id_extra]) if len(xs_extra) else np.concatenate([ring_id_in, ring_id_out])

    # 外圈索引：合并后外圈这段的位置
    start_out = len(x_in)
    end_out = start_out + len(x_out)
    outer_layer_indices = np.arange(start_out, end_out, dtype=int)

    # ----------------------------
    # 5) 初值 T（保留你原来的写法）
    # ----------------------------
    Xc = x[:, 0] - cx
    Yc = y[:, 0] - cy
    T = np.zeros((len(x), 3), dtype=float)
    T[:, 0] = -omega * Xc
    T[:, 1] =  omega * Yc

    if add_bbox_points and bbox_points_zero_velocity:
        idx_bbox = np.where(ring_id == -1)[0]
        T[idx_bbox, 0] = 0.0
        T[idx_bbox, 1] = 0.0

    # debug：检查外圈半径严格性
    rr_out = np.sqrt((x[outer_layer_indices, 0]-cx)**2 + (y[outer_layer_indices, 0]-cy)**2)
    print("Generated points:", x.shape,
          "dr:", dr,
          "outer points:", len(outer_layer_indices),
          "outer min r:", rr_out.min(),
          "outer max r:", rr_out.max(),
          "bbox points added:", int(add_bbox_points))

    return x, y, outer_layer_indices, T
