import os

import numpy as np
import pandas as pd
from scipy.ndimage import zoom

from pygrnwang.geo import d2km


def spherical_dist_azimuth_km(lat1, lon1, lat2, lon2, r_earth_km=6371):
    lat1_rad = np.deg2rad(lat1)
    lon1_rad = np.deg2rad(lon1)
    lat2_rad = np.deg2rad(lat2)
    lon2_rad = np.deg2rad(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    sin_half_dlat = np.sin(dlat / 2.0)
    sin_half_dlon = np.sin(dlon / 2.0)
    a = (
        sin_half_dlat * sin_half_dlat
        + np.cos(lat1_rad) * np.cos(lat2_rad) * sin_half_dlon * sin_half_dlon
    )
    central_angle = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    dist_km = r_earth_km * central_angle

    y = np.sin(dlon) * np.cos(lat2_rad)
    x = np.cos(lat1_rad) * np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(
        lat2_rad
    ) * np.cos(dlon)
    az_deg = (np.rad2deg(np.arctan2(y, x)) + 360.0) % 360.0
    return dist_km, az_deg


def pairwise_spherical_dist_azimuth_km(
    src_lat,
    src_lon,
    obs_lat,
    obs_lon,
    r_earth_km=6371,
    max_pairs=5_000_000,
):
    src_lat = np.asarray(src_lat)
    src_lon = np.asarray(src_lon)
    obs_lat = np.asarray(obs_lat)
    obs_lon = np.asarray(obs_lon)

    M = len(src_lat)
    N = len(obs_lat)
    max_pairs = int(max_pairs)
    if max_pairs <= 0:
        raise ValueError("max_pairs must be positive")
    obs_chunk_size = max(1, min(N, max_pairs // max(M, 1)))

    dist_km_arr = np.empty(M * N, dtype=np.float64)
    az_deg_arr = np.empty(M * N, dtype=np.float64)
    dist_km_grid = dist_km_arr.reshape(M, N)
    az_deg_grid = az_deg_arr.reshape(M, N)

    src_lat_rad = np.deg2rad(src_lat)[:, None]
    src_lon_rad = np.deg2rad(src_lon)[:, None]
    obs_lat_rad = np.deg2rad(obs_lat)
    obs_lon_rad = np.deg2rad(obs_lon)
    cos_src_lat = np.cos(src_lat_rad)
    sin_src_lat = np.sin(src_lat_rad)

    for obs_start in range(0, N, obs_chunk_size):
        obs_end = min(obs_start + obs_chunk_size, N)
        lat2_rad = obs_lat_rad[None, obs_start:obs_end]
        lon2_rad = obs_lon_rad[None, obs_start:obs_end]

        dlat = lat2_rad - src_lat_rad
        dlon = lon2_rad - src_lon_rad
        sin_half_dlat = np.sin(dlat / 2.0)
        sin_half_dlon = np.sin(dlon / 2.0)
        cos_lat2 = np.cos(lat2_rad)
        sin_lat2 = np.sin(lat2_rad)

        a = (
            sin_half_dlat * sin_half_dlat
            + cos_src_lat * cos_lat2 * sin_half_dlon * sin_half_dlon
        )
        central_angle = 2.0 * np.arctan2(
            np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a))
        )
        dist_km_grid[:, obs_start:obs_end] = r_earth_km * central_angle

        y = np.sin(dlon) * cos_lat2
        x = cos_src_lat * sin_lat2 - sin_src_lat * cos_lat2 * np.cos(dlon)
        az_deg_grid[:, obs_start:obs_end] = (
            np.rad2deg(np.arctan2(y, x)) + 360.0
        ) % 360.0

    return dist_km_arr, az_deg_arr


def read_source_array(source_inds, path_input, shift2corner=False):
    """Read selected planes in order, padding shorter STFs with trailing zeros."""
    planes = []
    for ind_src in source_inds:
        path = os.path.join(path_input, "source_plane%d.csv" % ind_src)
        source_plane = (
            pd.read_csv(path, index_col=False, header=None)
            .dropna()
            .to_numpy(dtype=float, copy=True)
        )
        if shift2corner:
            # source_plane columns:
            # 3: strike(deg), 4: dip(deg)
            # 6: length_strike(km), 7: length_dip(km)
            strike_rad = np.deg2rad(source_plane[:, 3])
            dip_rad = np.deg2rad(source_plane[:, 4])
            length_strike_km = source_plane[:, 6]
            length_dip_km = source_plane[:, 7]

            # NED-xyz
            # Strike vector (s_vec)
            s_vec_x = np.cos(strike_rad)  # North
            s_vec_y = np.sin(strike_rad)  # East

            # Dip vector (d_vec)
            d_vec_x = -np.sin(strike_rad) * np.cos(dip_rad)  # North
            d_vec_y = np.cos(strike_rad) * np.cos(dip_rad)  # East
            d_vec_z = np.sin(dip_rad)  # Down

            # Calculate the shift vector from the center to the top-left corner.
            shift_x = -0.5 * (s_vec_x * length_strike_km + d_vec_x * length_dip_km)
            shift_y = -0.5 * (s_vec_y * length_strike_km + d_vec_y * length_dip_km)
            shift_z = -0.5 * (d_vec_z * length_dip_km)

            source_plane[:, 0] = source_plane[:, 0] + shift_x / d2km
            source_plane[:, 1] = source_plane[:, 1] + shift_y / (
                d2km * np.cos(np.deg2rad(source_plane[:, 0] - shift_x / d2km / 2))
            )
            source_plane[:, 2] = source_plane[:, 2] + shift_z

        planes.append(source_plane)

    if not planes:
        return None
    if len(planes) == 1:
        return planes[0]
    width = max(plane.shape[1] for plane in planes)
    source_array = np.zeros((sum(map(len, planes)), width))
    start = 0
    for plane in planes:
        if plane.shape[1] < 10:
            raise ValueError("Source rows need at least 10 columns before the STF")
        source_array[start : start + len(plane), : plane.shape[1]] = plane
        start += len(plane)
    return source_array


def reshape_sub_faults(sub_faults, sub_fms, sub_lengths, num_strike, num_dip):
    """
    Calculate the four corner coordinates for each sub-fault and return them as a mesh.
    This function is suitable for both planar and curved faults.

    Parameters:
        sub_faults (np.ndarray): Array of sub-fault center coordinates (N, 3) in NED, units in meters.
        sub_fms (np.ndarray): Array with strike (deg) and dip (deg) for each sub-fault (N, 2).
        sub_lengths (np.ndarray): Array with length_strike (m) and length_dip (m) for each sub-fault (N, 2).
        num_strike (int): Number of sub-faults along strike.
        num_dip (int): Number of sub-faults along dip.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: X, Y, Z coordinate meshes of shape (num_strike + 1, num_dip + 1).
    """

    # do not modify the input array of the caller
    sub_faults = np.array(sub_faults, dtype=float, copy=True)
    strike_rad = np.deg2rad(sub_fms[:, 0])
    dip_rad = np.deg2rad(sub_fms[:, 1])
    length_strike_m = sub_lengths[:, 0]
    length_dip_m = sub_lengths[:, 1]

    # NED-xyz
    # Strike vector (s_vec)
    s_vec_x = np.cos(strike_rad) * length_strike_m  # North
    s_vec_y = np.sin(strike_rad) * length_strike_m  # East

    # Dip vector (d_vec)
    d_vec_x = -np.sin(strike_rad) * np.cos(dip_rad) * length_dip_m  # North
    d_vec_y = np.cos(strike_rad) * np.cos(dip_rad) * length_dip_m  # East
    d_vec_z = np.sin(dip_rad) * length_dip_m  # Down

    sub_faults[:, 0] = sub_faults[:, 0] - 0.5 * (s_vec_x + d_vec_x)
    sub_faults[:, 1] = sub_faults[:, 1] - 0.5 * (s_vec_y + d_vec_y)
    sub_faults[:, 2] = sub_faults[:, 2] - 0.5 * d_vec_z

    X = np.zeros((num_strike + 1, num_dip + 1))
    Y = np.zeros((num_strike + 1, num_dip + 1))
    Z = np.zeros((num_strike + 1, num_dip + 1))

    X[:-1, :-1] = sub_faults[:, 0].reshape(num_strike, num_dip)
    Y[:-1, :-1] = sub_faults[:, 1].reshape(num_strike, num_dip)
    Z[:-1, :-1] = sub_faults[:, 2].reshape(num_strike, num_dip)

    X[-1, :-1] = X[-2, :-1] + s_vec_x.reshape(num_strike, num_dip)[-1, :]
    Y[-1, :-1] = Y[-2, :-1] + s_vec_y.reshape(num_strike, num_dip)[-1, :]
    Z[-1, :-1] = Z[-2, :-1]

    X[:-1, -1] = X[:-1, -2] + d_vec_x.reshape(num_strike, num_dip)[:, -1]
    Y[:-1, -1] = Y[:-1, -2] + d_vec_y.reshape(num_strike, num_dip)[:, -1]
    Z[:-1, -1] = Z[:-1, -2] + d_vec_z.reshape(num_strike, num_dip)[:, -1]

    X[-1, -1] = X[-2, -1] + s_vec_x.reshape(num_strike, num_dip)[-1, -1]
    Y[-1, -1] = Y[-2, -1] + s_vec_y.reshape(num_strike, num_dip)[-1, -1]
    Z[-1, -1] = Z[-2, -1]

    return X, Y, Z


def reshape_sub_faults_flat(sub_faults, num_strike, num_dip, zoom_x, zoom_y):
    mu_strike = sub_faults[num_dip] - sub_faults[0]
    mu_dip = sub_faults[1] - sub_faults[0]
    sub_faults = sub_faults - mu_strike / 2 - mu_dip / 2
    X: np.ndarray = sub_faults[:, 0]
    Y: np.ndarray = sub_faults[:, 1]
    Z: np.ndarray = sub_faults[:, 2]

    X = X.reshape(num_strike, num_dip)
    Y = Y.reshape(num_strike, num_dip)
    Z = Z.reshape(num_strike, num_dip)

    X = zoom(X, [zoom_x, zoom_y])
    Y = zoom(Y, [zoom_x, zoom_y])
    Z = zoom(Z, [zoom_x, zoom_y])

    X = np.concatenate([X, np.array([X[:, -1] + mu_dip[0]]).T], axis=1)
    Y = np.concatenate([Y, np.array([Y[:, -1] + mu_dip[1]]).T], axis=1)
    Z = np.concatenate([Z, np.array([Z[:, -1] + mu_dip[2]]).T], axis=1)

    X = np.concatenate([X, np.array([X[-1, :] + mu_strike[0]])], axis=0)
    Y = np.concatenate([Y, np.array([Y[-1, :] + mu_strike[1]])], axis=0)
    Z = np.concatenate([Z, np.array([Z[-1, :] + mu_strike[2]])], axis=0)

    return X, Y, Z


def group(inp_list, num_in_each_group):
    group_list = []
    for i in range(len(inp_list) // num_in_each_group):
        group_list.append(inp_list[i * num_in_each_group : (i + 1) * num_in_each_group])
    rest = len(inp_list) % num_in_each_group
    if rest != 0:
        group_list.append(inp_list[-rest:])
    return group_list


def cal_max_dist_from_2d_points(A: np.ndarray, B: np.ndarray):
    """
    :param A: (m,2)
    :param B: (n,2)
    :return: max_distance
    """
    differences = A[:, np.newaxis, :] - B[np.newaxis, :, :]
    squared_distances = np.sum(differences**2, axis=2)
    distances = np.sqrt(squared_distances)
    max_distance = np.max(distances)
    return max_distance


def cal_min_max_dist_from_points(A: np.ndarray, B: np.ndarray):
    """
    :param A: (m,3) or (m,2)
    :param B: (n,3) or (n,2)
    :return: dmin, dmax, (imin, jmin), (imax, jmax)
    """
    diff = A[:, None, :] - B[None, :, :]
    dist2 = np.einsum(
        "mni,mni->mn", diff, diff
    )  # 等同于 (diff**2).sum(axis=-1)，更高效
    jmin = dist2.argmin()
    jmax = dist2.argmax()
    m_, n_ = dist2.shape
    imin, jmin = divmod(jmin, n_)
    imax, jmax = divmod(jmax, n_)
    return (
        np.sqrt(dist2[imin, jmin]),
        np.sqrt(dist2[imax, jmax]),
        (imin, jmin),
        (imax, jmax),
    )


def create_rotate_z_mat(gamma):
    """
    Generates a rotation matrix about the Z-axis.

    Parameters:
        gamma : float
            Rotation angle in radians.

    Returns:
        R : numpy.ndarray
            A 3x3 rotation matrix.
    """
    R = np.array(
        [
            [np.cos(gamma), -np.sin(gamma), 0],
            [np.sin(gamma), np.cos(gamma), 0],
            [0, 0, 1],
        ]
    )
    return R


def rotate_symmetric_tensor_series(tensor, gamma):
    """
    Rotates a series of symmetric tensors without using an explicit loop.

    Parameters:
        tensor: numpy array of shape (n, 6)
            Each row is [xx, xy, xz, yy, yz, zz] representing a symmetric tensor.
        gamma: float
            Rotation angle (in radians) used to create the rotation matrix.

    Returns:
        rotated_tensor: numpy array of shape (n, 6)
            Rotated tensor components in the same order as the input.
    """
    # Create the 3x3 rotation matrix (assumed to be defined elsewhere).
    R = create_rotate_z_mat(gamma)
    n = tensor.shape[0]

    # Construct full symmetric matrices from the condensed tensor representation.
    A = np.empty((n, 3, 3), dtype=tensor.dtype)
    A[:, 0, 0] = tensor[:, 0]
    A[:, 0, 1] = tensor[:, 1]
    A[:, 0, 2] = tensor[:, 2]
    A[:, 1, 0] = tensor[:, 1]
    A[:, 1, 1] = tensor[:, 3]
    A[:, 1, 2] = tensor[:, 4]
    A[:, 2, 0] = tensor[:, 2]
    A[:, 2, 1] = tensor[:, 4]
    A[:, 2, 2] = tensor[:, 5]

    # Rotate each tensor using batch matrix multiplication:
    # Compute rotated_A = R.T @ A @ R for each tensor.
    rotated_A = np.einsum("ij,njk,kl->nil", R.T, A, R)

    # Extract the independent components from the rotated tensors.
    rotated_tensor = np.empty((n, 6), dtype=tensor.dtype)
    rotated_tensor[:, 0] = rotated_A[:, 0, 0]
    rotated_tensor[:, 1] = rotated_A[:, 0, 1]
    rotated_tensor[:, 2] = rotated_A[:, 0, 2]
    rotated_tensor[:, 3] = rotated_A[:, 1, 1]
    rotated_tensor[:, 4] = rotated_A[:, 1, 2]
    rotated_tensor[:, 5] = rotated_A[:, 2, 2]

    return rotated_tensor


def convert_earth_model_nd2inp(path_nd, path_output):
    with open(path_nd, "r") as fr:
        lines = fr.readlines()
    lines_new = []
    for i in range(len(lines)):
        temp = lines[i].split()
        if len(temp) > 1:
            lines_new.append(temp)
    for i in range(len(lines_new)):
        # print(lines_new[i])
        lines_new[i] = "  ".join([str(int(i + 1))] + lines_new[i]) + "\n"  # type: ignore
    # with open(path_output, "w") as fw:
    #     fw.writelines(lines_new)
    return lines_new


def convert_earth_model_nd2nd_without_Q(path_nd, path_output, epsilon=0):
    with open(path_nd, "r") as fr:
        lines = fr.readlines()
    data = []
    for i in range(len(lines)):
        temp = lines[i].split()
        if len(temp) > 1:
            data.append([float(_) for _ in temp[:-2]])
    data = np.array(data)
    for i in range(len(data) - 1):
        if (
            (data[i, 0] == data[i + 1, 0])
            and (data[i, 2] != 0)
            and (data[i + 1, 2] != 0)
        ):
            data[i + 1, 0] = data[i + 1, 0] + epsilon

    ind_data = 0
    lines_new = []
    for i in range(len(lines)):
        temp = lines[i].split()
        if len(temp) > 1:
            lines_new.append(["%10.5f" % float(_) for _ in data[ind_data]])
            lines_new[i] = "  ".join(lines_new[i]) + "\n"
            ind_data += 1
        else:
            lines_new.append(lines[i].strip() + "\n")
    with open(path_output, "w") as fw:
        fw.writelines(lines_new)
    return lines_new


def read_nd(path_nd, with_Q=False):
    with open(path_nd, "r") as fr:
        lines = fr.readlines()
    lines_new = []
    for i in range(len(lines)):
        temp = lines[i].split()
        if len(temp) > 1:
            for j in range(len(temp)):
                lines_new.append(float(temp[j]))
    if with_Q:
        nd_model = np.array(lines_new).reshape(-1, 6)
    else:
        nd_model = np.array(lines_new).reshape(-1, 4)
    return nd_model


def read_layerd_material(path_layerd_dat, depth_in_km):
    # thickness, rho, vp, vs, qp, qs
    depth_in_m = depth_in_km * 1e3
    dat = np.atleast_2d(np.loadtxt(path_layerd_dat))
    inds = np.argwhere((np.cumsum(dat[:, 0]) - depth_in_m) >= 0)
    if len(inds) == 0:
        # deeper than the bottom interface, use the last layer (half-space)
        return dat[-1]
    return dat[inds[0][0]]


def create_stf(tau, srate):
    t = np.linspace(0, tau, round(tau * srate) + 1, endpoint=True)
    stf = (2 / tau) * (np.sin(np.pi * t / tau)) ** 2
    return stf


def group_planes(strike_array):
    """
    It is necessary to ensure that the sub faults on
    the same fault plane have the same strikes!!!
    :param strike_array: numpy array

    Returns:
    np.array: An array containing the lengths of each group.
    """
    # Find the indices where the value changes
    # a[1:] != a[:-1] produces a boolean array that's True
    # at positions where a value differs from its predecessor.
    change_indices = np.where(strike_array[1:] != strike_array[:-1])[0] + 1

    # Include the start and end indices to get boundaries for each group.
    boundaries = np.concatenate(([0], change_indices, [len(strike_array)]))

    # The difference between consecutive boundaries gives the group lengths.
    lengths = np.diff(boundaries)
    return lengths


def cal_grid_num(value_range, delta, decimals=8):
    """
    Number of grid points in the closed interval value_range with interval delta.
    The ratio is rounded before ceil to avoid an extra point caused by floating
    point errors, e.g. (27.3 - 26.9) / 0.01 = 40.00000000000021.
    """
    ratio = round((value_range[1] - value_range[0]) / delta, decimals)
    return int(np.ceil(ratio) + 1)


def cal_geo_ticks(value_range, n_grid, delta_tick=None, reverse=False):
    """
    Tick positions and labels for a plot axis whose n_grid cells (centered at
    integer positions 0..n_grid-1) span value_range linearly.

    :param value_range: [min, max] of the coordinate (deg).
    :param n_grid: Number of grid points along the axis (after zooming).
    :param delta_tick: Tick interval (deg), chosen automatically if None.
    :param reverse: If True, position 0 corresponds to value_range[1].
    :return: positions, tick_values, tick_labels
    """
    v0, v1 = float(value_range[0]), float(value_range[1])
    span = v1 - v0
    if delta_tick is None:
        delta_tick = 10.0
        for dt in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            if span / dt <= 6:
                delta_tick = dt
                break
    start = np.ceil(round(v0 / delta_tick, 8)) * delta_tick
    ticks = np.arange(start, v1 + 1e-9 * max(1.0, abs(v1)), delta_tick)
    step = span / (n_grid - 1) if n_grid > 1 else 1.0
    if reverse:
        positions = (v1 - ticks) / step
    else:
        positions = (ticks - v0) / step
    text = "%g" % delta_tick
    decimals = len(text.split(".")[1]) if "." in text else 0
    labels = ["%.*f" % (decimals, t) for t in ticks]
    return positions, ticks, labels


def orient_principal_axes(R, eps=1e-12):
    """
    Remove the arbitrary signs of eigenvectors returned by LAPACK, so that the
    outputs related to each principal axis are reproducible.

    :param R: (..., 3, 3), columns are the ordered principal axes in NED axis.
    :return: Copy of R, columns 0 and 2 point downward (if horizontal: north,
             then east), column 1 = column 2 x column 0 (right-handed).
    """
    R = np.array(R, dtype=float, copy=True)
    for j in (0, 2):
        v = R[..., :, j]
        vn, ve, vd = v[..., 0], v[..., 1], v[..., 2]
        s = np.where(np.abs(vd) > eps, np.sign(vd), np.sign(vn))
        s = np.where((np.abs(vd) <= eps) & (np.abs(vn) <= eps), np.sign(ve), s)
        s = np.where(s == 0, 1.0, s)
        R[..., :, j] = v * np.asarray(s)[..., None]
    R[..., :, 1] = np.cross(R[..., :, 2], R[..., :, 0])
    return R


def static_stress_ned2enz(stress_ned):
    """
    [sigma_nn, sigma_ne, sigma_nd, sigma_ee, sigma_ed, sigma_dd] ->
    [sigma_ee, sigma_en, sigma_ez, sigma_nn, sigma_nz, sigma_zz]
    :param stress_ned: shape (6,) or (N, 6)
    """
    stress_ned = np.asarray(stress_ned)
    stress_enz = stress_ned[..., [3, 1, 4, 0, 2, 5]].copy()
    stress_enz[..., 2] = -stress_enz[..., 2]
    stress_enz[..., 4] = -stress_enz[..., 4]
    return stress_enz


def bool2int(input_bool):
    if input_bool:
        return 1
    else:
        return 0


def ignore_slip_source_array(source_array, slip_thresh):
    source_array = source_array.copy()
    inds_ignore_slip = np.argwhere(source_array[:, 8] < slip_thresh)
    source_array[inds_ignore_slip, 8] = 0
    source_array[inds_ignore_slip, 9] = 0
    return source_array


def cut_stf_modify_source_array(source_array, cut_stf):
    source_array = np.array(source_array, dtype=float, copy=True)
    sub_stfs = source_array[:, 10:].copy()
    source_array[:, 10 + cut_stf :] = 0
    m0_stf_origin = np.sum(sub_stfs, axis=1)
    m0_stf_cut = np.sum(source_array[:, 10:], axis=1)
    cut_ratio = np.zeros_like(m0_stf_cut)
    inds_not_0 = np.argwhere(m0_stf_origin != 0).flatten()
    cut_ratio[inds_not_0] = m0_stf_cut[inds_not_0] / m0_stf_origin[inds_not_0]
    source_array[:, 8] = cut_ratio * source_array[:, 8]
    source_array[:, 9] = cut_ratio * source_array[:, 9]
    return source_array


if __name__ == "__main__":
    pass
