import contextlib
import datetime
import hashlib
import math
import os
from itertools import product
from typing import Union
import pickle
import json
from multiprocessing import get_context
import warnings

# import warnings
# warnings.filterwarnings('error', category=RuntimeWarning)

import numpy as np
import pandas as pd
from scipy import signal
from tqdm import tqdm

from pygrnwang import create_qssp2027 as _qssp_inputs
from pygrnwang.create_qssp2027_bulk import (
    pre_process_qssp2027,
    create_grnlib_qssp2027_parallel,
)
from pygrnwang.read_qssp2027 import seek_qssp2027
from pygrnwang.create_qseis2027_bulk import (
    pre_process_qseis2027,
    create_grnlib_qseis2027_parallel,
)
from pygrnwang.read_qseis2027 import seek_qseis2027
from pygrnwang.focal_mechanism import plane2nd, check_convert_fm, mt2plane
from pygrnwang.signal_process import resample

from .configuration import CfsConfig
from .signal_process import correct_zero_frequency
from .cfs_static import (
    _optimal_slip_direction,
    cal_coulomb_failure_stress,
    cal_coulomb_failure_stress_poroelasticity,
)
from .utils import (
    read_source_array,
    bool2int,
    ignore_slip_source_array,
    cut_stf_modify_source_array,
    spherical_dist_azimuth_km,
    static_stress_ned2enz,
    cal_grid_num,
    orient_principal_axes,
)


def _check_backend(info, use_spherical):
    expected = "qssp2027" if use_spherical else "qseis2027"
    if info.get("backend") != expected or info.get("waveform_dtype") != "float32":
        raise ValueError(
            f"Expected a {expected} float32 library, found "
            f"{info.get('backend', 'an unmarked library')}. Rebuild in a new output directory."
        )


def _qssp_controls(config):
    """Use the original keyword set for fixed runs with older pygrnwang builds."""
    controls = dict(max_slowness=config.max_slowness, min_harmonic=config.min_harmonic,
                    max_harmonic=config.max_harmonic)
    if config.harmonic_tolerance in (None, 0) and all(
        value is not None and value > 0 for value in controls.values()
    ):
        return controls
    resolve = getattr(_qssp_inputs, "resolve_harmonic_tolerance", None)
    if resolve is None:
        raise RuntimeError(
            "Automatic or adaptive degrees require pygrnwang and QSSP2027 "
            "with harmonic_tolerance support. Update both before building the library."
        )
    controls["harmonic_tolerance"] = resolve(
        **controls, harmonic_tolerance=config.harmonic_tolerance
    )
    return controls


def create_dynamic_lib(config: CfsConfig):
    """Build native float32 stress kernels for all requested receiver depths."""
    flags = config.output_observables
    count, stress = (11, 5) if config.use_spherical else (5, 3)
    if flags is None or len(flags) != count or flags[stress] != 1:
        raise ValueError(
            f"output_observables must have {count} flags with stress enabled at index {stress}"
        )
    # Preprocessing rewrites the metadata. Reject legacy files before that happens.
    metadata = os.path.join(config.path_green_dynamic, "green_lib_info.json")
    if os.path.isfile(metadata):
        with open(metadata, encoding="utf-8") as stream:
            previous = json.load(stream)
        _check_backend(previous, config.use_spherical)
        if config.use_spherical and previous.get("basis_mode") != "spgrn":
            raise ValueError("Use a new output directory for the compact QSSP2027 basis.")
    elif os.path.isdir(config.path_green_dynamic) and os.listdir(config.path_green_dynamic):
        raise ValueError("Nonempty library without metadata. Use a new output directory.")

    s = datetime.datetime.now()
    if config.use_spherical:
        dt = config.sampling_interval_cfs
        lead = _qssp_lead_samples(config.time_reduction, dt)
        native_window = config.time_window + lead * dt
        pre_process_qssp2027(
            basis_mode="spgrn",
            receiver_depth_batch_size=config.receiver_depth_batch_size,
            processes_num=config.processes_num,
            path_green=config.path_green_dynamic,
            event_depth_list=config.event_depth_list,
            receiver_depth_list=config.receiver_depth_list,
            spec_time_window=max(config.spec_time_window, native_window),
            sampling_interval=config.sampling_interval_cfs,
            max_frequency=config.max_frequency,
            anti_alias=config.anti_alias,
            turning_point_filter=config.turning_point_filter,
            turning_point_d1=config.turning_point_d1,
            turning_point_d2=config.turning_point_d2,
            free_surface_filter=bool2int(config.free_surface),
            gravity_fc=config.gravity_fc,
            gravity_harmonic=config.gravity_harmonic,
            cal_sph=config.cal_sph,
            cal_tor=config.cal_tor,
            **_qssp_controls(config),
            source_radius=config.source_radius,
            source_duration=config.wavelet_duration * config.sampling_interval_cfs,
            output_observables=config.output_observables,
            time_window=native_window,
            time_reduction=config.time_reduction,
            dist_range=config.grn_dist_range,
            delta_dist=config.grn_delta_dist,
            path_nd=config.path_nd,
            earth_model_layer_num=config.earth_model_layer_num,
            physical_dispersion=config.physical_dispersion,
        )
        create_grnlib_qssp2027_parallel(
            path_green=config.path_green_dynamic,
            cal_spec=True,
            check_finished=config.check_finished,
            convert_pd2bin=True,
            remove_pd=True,
        )
    else:
        pre_process_qseis2027(
            receiver_depth_mode="multi",
            receiver_depth_batch_size=config.receiver_depth_batch_size,
            processes_num=config.processes_num,
            path_green=config.path_green_dynamic,
            event_depth_list=config.event_depth_list,
            receiver_depth_list=config.receiver_depth_list,
            dist_range=config.grn_dist_range,
            delta_dist=config.grn_delta_dist,
            N_each_group=100,
            time_window=config.time_window,
            sampling_interval=config.sampling_interval_cfs,
            output_observables=config.output_observables,
            slowness_int_algorithm=config.slowness_int_algorithm,
            eps_estimate_wavenumber=config.eps_estimate_wavenumber,
            source_radius_ratio=config.source_radius_ratio,
            slowness_window=config.slowness_window,
            time_reduction_velo=config.time_reduction_velo,
            wavenumber_sampling_rate=config.wavenumber_sampling_rate,
            anti_alias=config.anti_alias,
            free_surface=1-bool2int(config.free_surface),
            wavelet_duration=config.wavelet_duration,
            wavelet_type=config.wavelet_type,
            flat_earth_transform=config.flat_earth_transform,
            path_nd=config.path_nd,
            earth_model_layer_num=config.earth_model_layer_num,
        )
        create_grnlib_qseis2027_parallel(
            path_green=config.path_green_dynamic,
            check_finished=config.check_finished,
            convert_pd2bin=True,
            remove_pd=True,
        )
    e = datetime.datetime.now()
    print("run time:", e - s)


def _qssp_lead_samples(time_reduction, dt):
    # pygrnwang interpolates fractional shifts. Keep both neighbors of
    # the final sample, snapping only floating point noise at integer offsets.
    offset = -time_reduction * (1 / dt)
    nearest = round(offset)
    if abs(offset - nearest) <= 8 * np.finfo(float).eps * max(1, abs(offset)):
        offset = nearest
    return max(0, math.ceil(offset))


def _output_samples(info, use_spherical):
    count = round(info["sampling_num"])
    if use_spherical:
        count -= _qssp_lead_samples(info.get("time_reduction", 0), info["sampling_interval"])
    if count <= 0:
        raise ValueError("No post-origin samples available. Rebuild the QSSP library.")
    return count


def _qssp_tail_slowness(path_green):
    """Keep the late-time bound independent of QSSP's automatic spectral cutoff."""
    # Use the exact layers retained when building this library, even after a move.
    model = os.path.join(path_green, "qssp2027_model.dat")
    vs = np.loadtxt(model, skiprows=1, usecols=3, ndmin=1)
    solid = vs[np.isfinite(vs) & (vs > 0)]
    if not solid.size:
        raise ValueError("QSSP stress tail processing requires a positive shear speed.")
    return float(1.0 / solid.min() + 0.1)


def _check_qssp_revision(info):
    """Identify earlier spectra or waveforms that may need recomputing."""
    if info.get("spectral_revision", 0) >= 3:
        return
    if info.get("harmonic_tolerance") or any(
            info.get(name) == 0 for name in ("max_slowness", "min_harmonic", "max_harmonic")):
        warnings.warn(
            "This QSSP2027 library predates spectral revision 3. Rebuild automatic "
            "spectra and waveforms before comparing stress and ΔCFS.",
            RuntimeWarning, stacklevel=3,
        )
    elif info.get("source_radius", 0) <= 0:
        # Fortran input depths are rounded to the nearest 0.01 km.
        sources = {round(float(z), 2) for z in info.get("event_depth_list", ())}
        if any(round(float(z), 2) in sources for z in info.get("receiver_depth_list", ())):
            warnings.warn(
                "This QSSP2027 library may contain earlier same-depth point-source "
                "waveforms. Resynthesize them with spectral revision 3 or later "
                "before comparing stress and ΔCFS.",
                RuntimeWarning, stacklevel=3,
            )


def _read_green_info(path_green):
    """Check a library once on load for both batch and single-point calls."""
    with open(os.path.join(path_green, "green_lib_info.json"), encoding="utf-8") as stream:
        info = json.load(stream)
    if info.get("backend") == "qssp2027":
        _check_qssp_revision(info)
    return info


def _load_green_info(config):
    info = _read_green_info(config.path_green_dynamic)
    available = _output_samples(info, config.use_spherical)
    if available != config.sampling_num:
        raise ValueError(
            f"The library provides {available} output samples, expected "
            f"{config.sampling_num}. Rebuild it in a new directory with the "
            "configured time window, including any pre-origin samples."
        )
    _check_backend(info, config.use_spherical)
    if not math.isclose(info["sampling_interval"], config.sampling_interval_cfs, rel_tol=1e-10):
        raise ValueError("Library sampling interval differs from sampling_interval_cfs.")
    if config.use_spherical:
        requested = _qssp_controls(config)
        # Older QSSP2027 libraries always used manual cutoffs.
        requested.setdefault("harmonic_tolerance", 0.0)
        for key, value in requested.items():
            stored = info.get(key, 0.0 if key == "harmonic_tolerance" else None)
            if stored != value:
                raise ValueError(f"QSSP library {key}={stored}, requested {value}. "
                                 "Rebuild in a new directory or use the original settings.")
        if config.max_slowness == 0:
            # Compute once, before distributing receivers to worker processes.
            info["tail_slowness"] = _qssp_tail_slowness(config.path_green_dynamic)
    return info


def _depth_nodes(depth, grid):
    if grid is None:
        return [(depth, 1.0)]
    grid = np.atleast_1d(grid)
    if not grid.size:
        raise ValueError("Empty depth grid")
    if depth <= grid[0]:
        return [(grid[0], 1.0)]
    if depth >= grid[-1]:
        return [(grid[-1], 1.0)]
    index = np.searchsorted(grid, depth)
    low, high = grid[index - 1], grid[index]
    if high == depth:
        return [(high, 1.0)]
    fraction = (depth - low) / (high - low)
    if fraction <= 1e-4:
        return [(low, 1.0)]
    return [(low, 1 - fraction), (high, fraction)]


def _distance_nodes(dist, info):
    if "grn_dist_range" not in info:
        return [(dist, 1.0)]
    start = info["grn_dist_range"][0]
    step = info["grn_delta_dist"]
    index = max(0.0, (dist - start) / step)
    lower = math.floor(index)
    fraction = index - lower
    low = start + lower * step
    if fraction < 1e-4:
        return [(low, 1.0)]
    return [(low, 1 - fraction), (start + (lower + 1) * step, fraction)]


def _interpolated_stress(
    path_green, info, use_spherical, source_depth, obs_depth,
    distance, azimuth, mechanism, n_samples,
):
    """Remove each node's own pre-P baseline before trilinear interpolation."""
    seek = seek_qssp2027 if use_spherical else seek_qseis2027
    rate = 1 / info["sampling_interval"]
    src = _depth_nodes(source_depth, info.get("event_depth_list"))
    rec = _depth_nodes(obs_depth, info.get("receiver_depth_list"))
    distances = _distance_nodes(distance, info)
    # A noncoincident request can still assign a positive weight to the
    # singular grid node. Keep the original weights and the complete trace.
    if (use_spherical and info.get("source_radius", 0) <= 0
            and any(d == 0 and w > 0 for d, w in distances)
            and any(round(float(s), 2) == round(float(r), 2) and ws * wr > 0
                    for (s, ws), (r, wr) in product(src, rec))):
        warnings.warn(
            "Stress interpolation includes a coincident QSSP2027 point-source node. "
            "Its cutoff-dependent stress can affect ΔCFS even at a nearby receiver.",
            RuntimeWarning, stacklevel=2,
        )
    result = np.zeros((6, n_samples))
    earliest_p, latest_phase = np.inf, 0.0
    for (z_src, ws), (z_rec, wr), (dist, wd) in product(src, rec, distances):
        trace, arrivals, *_ = seek(
            path_green=path_green,
            event_depth_km=z_src,
            receiver_depth_km=z_rec,
            az_deg=azimuth,
            dist_km=dist,
            focal_mechanism=mechanism,
            srate=rate,
            before_p=None,
            pad_zeros=True,
            shift=False,
            rotate=True,
            only_seismograms=False,
            output_type="stress",
            model_name=info["path_nd_without_Q"],
            green_info=info,
            interpolate_type=0,
        )
        # Discard QSSP's trailing shift padding, not physical post-origin samples.
        # Accumulate unit-moment stresses in double precision before STF scaling.
        trace = np.asarray(trace[:, :n_samples], dtype=np.float64)
        if arrivals is None:
            arrivals = {}
        p = arrivals.get("p_onset")
        s = arrivals.get("s_onset")
        if p is None or not np.isfinite(p):
            # No reliable pre-P interval. Preserve the trace and signal that
            # timing-based processing of the combined waveform is unsafe.
            earliest_p = np.nan
        else:
            if p > 0:
                stop = max(1, round((p - 1) * rate))
                trace = trace - trace[:, :stop].mean(axis=1, keepdims=True)
            earliest_p = min(earliest_p, p)
            latest_phase = max(latest_phase, p)
        if s is not None and np.isfinite(s):
            latest_phase = max(latest_phase, s)
        result += (ws * wr * wd) * trace
    return result, earliest_p, latest_phase


def _zero_integral(samples):
    # Scale the tolerance by total absolute amplitude so even tiny positive
    # STFs remain valid while cancellation at roundoff level counts as zero.
    return abs(np.sum(samples)) <= np.finfo(float).eps * np.sum(np.abs(samples))


def synthesize_dynamic_stress(
    path_green,
    source_array,
    obs_array_single_point,
    srate_stf,
    static_stress=None,
    max_slowness=None,
    green_info=None,
    use_spherical=False,
):
    """
    :param path_green: Root directory of Green's function library created
                       by the QSEIS2027 or QSSP2027 builder.
    :param source_array: 2D numpy array, each line contains
                        [lat(deg), lon(deg), depth(km), strike(deg), dip(deg), rake(deg),
                        length_strike(km), length_dip(km), slip(m), m0(Nm),
                        stf_array(dimensionless)]
                        The stf at the end will be normalized by m0.
    :param obs_array_single_point: 1D numpy array,
                        [lat(deg), lon(deg), depth(km)]
    :param srate_stf: Sampling rate of stf in Hz.
    :param static_stress: Static stress tensor used for correcting zero-frequency values.
    :param max_slowness: Optional slowness bound (s/km) for late-time processing.
    :param green_info:
    :param use_spherical:
    :return: stress_ned, shape is (sampling_num, 6)
    """
    if green_info is None:
        green_info = _read_green_info(path_green)
    _check_backend(green_info, use_spherical)
    if use_spherical and max_slowness == 0:
        max_slowness = green_info.get("tail_slowness") or _qssp_tail_slowness(path_green)
    sampling_num = _output_samples(green_info, use_spherical)
    srate_cfs = 1 / green_info["sampling_interval"]

    stress_enz = np.zeros((sampling_num, 6))
    sub_faults_source = source_array[:, :3]
    sub_fms = source_array[:, 3:6]
    sub_m0s = source_array[:, 9]
    sub_stfs = source_array[:, 10:]
    tp_min = np.inf
    latest_time = 0.0
    last_stf_sample = 0
    missing_p = False
    for i in range(sub_faults_source.shape[0]):
        if sub_m0s[i] == 0:
            continue
        stf = np.asarray(sub_stfs[i], dtype=float)
        if _zero_integral(stf):
            continue
        sub_stf = resample(stf, srate_old=srate_stf, srate_new=srate_cfs, zero_phase=True)
        if _zero_integral(sub_stf):
            continue
        sub_stf = sub_stf / (np.sum(sub_stf) / srate_cfs) * sub_m0s[i]
        dist_in_km, az_in_deg = spherical_dist_azimuth_km(
            lat1=sub_faults_source[i][0],
            lon1=sub_faults_source[i][1],
            lat2=obs_array_single_point[0],
            lon2=obs_array_single_point[1],
        )
        src_depth = sub_faults_source[i, 2]
        rec_depth = obs_array_single_point[2]
        stress_enz_1source, tp_i, last_phase = _interpolated_stress(
            path_green, green_info, use_spherical, src_depth, rec_depth,
            dist_in_km, az_in_deg, sub_fms[i], sampling_num,
        )
        missing_p |= not np.isfinite(tp_i)
        tp_min = min(tp_min, tp_i)
        if max_slowness is not None:
            # A horizontal-distance bound alone can precede the direct waves
            # for deep sources. Also protect the latest contributing P/S onset.
            distance = math.hypot(dist_in_km, src_depth - rec_depth)
            latest_time = max(latest_time, distance * max_slowness, last_phase)
            last_stf_sample = max(last_stf_sample, np.flatnonzero(stf)[-1] + 1)
        conv_result = (
            signal.convolve(
                stress_enz_1source.T, sub_stf[:, None], mode="full", method="auto"
            )
            / srate_cfs
        )
        stress_enz_1source = conv_result[:sampling_num, :]
        stress_enz = stress_enz + stress_enz_1source
    if missing_p:
        warnings.warn(
            "Missing P onset. Retained uncorrected nodes and skipped tail and "
            "zero-frequency corrections for this receiver.", RuntimeWarning,
        )
    elif max_slowness is not None and np.isfinite(tp_min):
        wavelet_duration = (
            round(green_info["source_duration"] * srate_cfs)
            if use_spherical else green_info["wavelet_duration"]
        )
        tc2 = min(
            sampling_num,
            math.ceil(
                latest_time * srate_cfs
                + 1.5 * wavelet_duration
                + last_stf_sample * srate_cfs / srate_stf
            ),
        )
        if static_stress is not None:
            tc1 = max(0, math.ceil(tp_min * srate_cfs))
            if tc2 - tc1 > 1:
                rate = np.diff(stress_enz, axis=0, prepend=0.0) * srate_cfs
                for j in range(6):
                    corrected = correct_zero_frequency(
                        data=rate[:, j], srate=srate_cfs, A0=static_stress[j],
                        f_c=min(4, tc2 - tc1), tc1=tc1, tc2=tc2, ratio_interp=0,
                    )
                    stress_enz[:, j] = np.cumsum(corrected) / srate_cfs
        elif tc2 < sampling_num:
            i0 = min(tc2 + round(10 * srate_cfs), sampling_num - 1)
            i1 = min(max(i0 + 1, tc2 + round(20 * srate_cfs)), sampling_num)
            stress_enz[tc2:] = stress_enz[i0:i1].mean(axis=0)

    # sigma_ee, sigma_en, sigma_ez, sigma_nn, sigma_nz, sigma_zz
    # sigma_nn, sigma_ne, sigma_nd, sigma_ee, sigma_ed, sigma_dd
    stress_ned = np.zeros_like(stress_enz)
    stress_ned[:, 0] = stress_enz[:, 3]
    stress_ned[:, 1] = stress_enz[:, 1]
    stress_ned[:, 2] = -stress_enz[:, 4]
    stress_ned[:, 3] = stress_enz[:, 0]
    stress_ned[:, 4] = -stress_enz[:, 2]
    stress_ned[:, 5] = stress_enz[:, 5]
    return stress_ned


def stress_cache_signature(
    path_green,
    source_array,
    obs_array_single_point,
    srate_stf,
    static_stress,
    max_slowness,
    green_info,
    use_spherical,
):
    """
    Parameters that determine the synthesized dynamic stress of one obs point.
    The cached *_stress_ned.npy is only reused when its signature is identical.
    """
    source_array = np.ascontiguousarray(source_array, dtype=np.float64)
    return {
        "synthesis_version": 4,
        "path_green": os.path.abspath(path_green),
        "green_info_sha1": hashlib.sha1(
            json.dumps(green_info, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "source_array_sha1": hashlib.sha1(source_array.tobytes()).hexdigest()
        + "_%dx%d" % source_array.shape,
        "obs_point": [float(v) for v in np.asarray(obs_array_single_point)[:3]],
        "srate_stf": float(srate_stf),
        "static_stress": None
        if static_stress is None
        else [float(v) for v in np.asarray(static_stress).ravel()],
        "max_slowness": None if max_slowness is None else float(max_slowness),
        "use_spherical": bool(use_spherical),
    }


def load_or_synthesize_stress_ned(
    path_green,
    source_array,
    obs_array_single_point,
    srate_stf,
    static_stress,
    max_slowness,
    green_info,
    use_spherical,
    path_results_each,
    file_name,
    check_finish,
):
    """
    Synthesize the dynamic stress in NED axis [nn, ne, nd, ee, ed, dd], or load it
    from path_results_each when check_finish is True and the cached result was
    computed with the same parameters (see stress_cache_signature).
    The synthesized stress and its signature are saved to path_results_each.
    """
    if path_results_each is None:
        return synthesize_dynamic_stress(
            path_green=path_green,
            source_array=source_array,
            obs_array_single_point=obs_array_single_point,
            srate_stf=srate_stf,
            static_stress=static_stress,
            max_slowness=max_slowness,
            green_info=green_info,
            use_spherical=use_spherical,
        )
    signature = stress_cache_signature(
        path_green,
        source_array,
        obs_array_single_point,
        srate_stf,
        static_stress,
        max_slowness,
        green_info,
        use_spherical,
    )
    path_stress_ned = os.path.join(path_results_each, file_name + "_stress_ned.npy")
    path_signature = os.path.join(path_results_each, file_name + "_stress_ned.json")
    if check_finish and os.path.exists(path_stress_ned) and os.path.exists(path_signature):
        try:
            with open(path_signature, "r") as fr:
                cached_signature = json.load(fr)
        except (OSError, ValueError):
            cached_signature = None
        if cached_signature == signature:
            return np.load(path_stress_ned)
    stress_ned = synthesize_dynamic_stress(
        path_green=path_green,
        source_array=source_array,
        obs_array_single_point=obs_array_single_point,
        srate_stf=srate_stf,
        static_stress=static_stress,
        max_slowness=max_slowness,
        green_info=green_info,
        use_spherical=use_spherical,
    )
    np.save(path_stress_ned, stress_ned)
    with open(path_signature, "w") as fw:
        json.dump(signature, fw)
    return stress_ned


def cal_stress_vector_ned_dynamic(stress_ned, n):
    stress_tensor_ned = np.array(
        [
            [stress_ned[:, 0], stress_ned[:, 1], stress_ned[:, 2]],
            [stress_ned[:, 1], stress_ned[:, 3], stress_ned[:, 4]],
            [stress_ned[:, 2], stress_ned[:, 4], stress_ned[:, 5]],
        ]
    ).T  # shape (n, 3, 3)
    sigma_vector = np.einsum("ijk,k->ij", stress_tensor_ned, n.flatten())
    return sigma_vector


def _receiver_name(point):
    return "%.4f_%.4f_%.4f" % tuple(map(float, point[:3]))


def _receiver_result_dirs(path_results_each, obs_plane, *, create=False):
    """Keep legacy point names, isolating repeated names by input row."""
    seen = set()
    directories = []
    for i, point in enumerate(obs_plane):
        name = _receiver_name(point)
        directory = path_results_each
        if name in seen:
            # Allocate before launching workers. All projections and the stress
            # cache for this receiver must use the same private directory.
            directory = os.path.join(path_results_each, f"row_{i}")
            if create:
                os.makedirs(directory, exist_ok=True)
        seen.add(name)
        directories.append(directory)
    return directories


def cal_cfs_dynamic_single_point_fm(
    path_green: str,
    source_array: Union[np.ndarray, str],
    obs_array_single_point: np.ndarray,
    srate_stf: float,
    mu_f: float = 0.4,
    B_pore: float = 0,
    max_slowness: float = None,
    green_info: dict = None,
    path_results_each: str = None,
    use_spherical: bool = False,
    static_stress=None,
    check_finish: bool = False,
):
    """
    :param path_green: Root directory of Green's function library created
                       by the QSEIS2027 or QSSP2027 builder.
    :param source_array: 2D numpy array, each line contains
                        [lat(deg), lon(deg), depth(km), strike(deg), dip(deg), rake(deg),
                        length_strike(km), length_dip(km), slip(m), m0(Nm),
                        stf_array(dimensionless)]
                        The stf at the end will be normalized by m0.
    :param obs_array_single_point: 1D numpy array,
                        [lat(deg), lon(deg), depth(km),
                        strike(deg), dip(deg), rake(deg)]
    :param srate_stf: Sampling rate of stf in Hz.
    :param mu_f: Coefficient or effective coefficient of friction.
    :param B_pore: Skempton's coefficient. If zero, the mu_f means effective coefficient of friction.
    :param max_slowness: Optional slowness bound (s/km) for late-time processing.
    :param green_info:
    :param path_results_each:
    :param use_spherical:
    :param static_stress: Static stress tensor used for correcting zero-frequency values.
    :param check_finish: If True, read the stress_ned.npy file if it already exists

    Note: The sampling interval for all return values
          is the same as green_info['sampling_interval']
    :return: (
        stress_ned,
        n,
        d,
        sigma,
        tau,
        cfs
    )
    """
    print("obs point:", obs_array_single_point)
    file_name = _receiver_name(obs_array_single_point)

    if isinstance(source_array, str):
        source_array = np.load(source_array)

    if green_info is None:
        green_info = _read_green_info(path_green)

    stress_ned = load_or_synthesize_stress_ned(
        path_green=path_green,
        source_array=source_array,
        obs_array_single_point=obs_array_single_point,
        srate_stf=srate_stf,
        static_stress=static_stress,
        max_slowness=max_slowness,
        green_info=green_info,
        use_spherical=use_spherical,
        path_results_each=path_results_each,
        file_name=file_name,
        check_finish=check_finish,
    )

    n_obs, d_obs = plane2nd(*obs_array_single_point[3:])
    n = np.array([n_obs.flatten()]).T
    d = np.array([d_obs.flatten()]).T
    sigma_vector = cal_stress_vector_ned_dynamic(stress_ned, n)
    sigma = np.dot(sigma_vector, n).flatten()
    tau = np.dot(sigma_vector, d).flatten()
    if B_pore == 0:
        cfs = cal_coulomb_failure_stress(norm_stress=sigma, shear_stress=tau, mu_f=mu_f)
    else:
        mean_stress = (stress_ned[:, 0] + stress_ned[:, 3] + stress_ned[:, 5]) / 3
        cfs = cal_coulomb_failure_stress_poroelasticity(
            norm_stress=sigma,
            shear_stress=tau,
            mean_stress=mean_stress,
            mu_f=mu_f,
            B_pore=B_pore,
        )

    if path_results_each is not None:
        results = (
            stress_ned,
            np.ones((len(stress_ned), 3)) * n.flatten(),
            np.ones((len(stress_ned), 3)) * d.flatten(),
            sigma,
            tau,
            cfs,
        )
        np.save(
            str(
                os.path.join(
                    path_results_each,
                    file_name + "_cfs.npy",
                )
            ),
            cfs,
        )
        for j in range(len(result_name_list)):
            np.save(
                str(
                    os.path.join(
                        path_results_each,
                        file_name + "_%s.npy" % result_name_list[j],
                    )
                ),
                results[j + 1],
            )
    return (
        stress_ned,
        np.ones((len(stress_ned), 3)) * n.flatten(),
        np.ones((len(stress_ned), 3)) * d.flatten(),
        sigma,
        tau,
        cfs,
    )


def cal_cfs_dynamic_single_point_opt_rake(
    path_green: str,
    source_array: Union[np.ndarray, str],
    obs_array_single_point: np.ndarray,
    srate_stf: float,
    tectonic_stress: Union[list[float], np.ndarray],
    mu_f: float = 0.4,
    B_pore: float = 0,
    max_slowness: float = None,
    green_info: dict = None,
    path_results_each: str = None,
    use_spherical: bool = False,
    static_stress=None,
    check_finish: bool = False,
):
    """
    :param path_green: Root directory of Green's function library created
                       by the QSEIS2027 or QSSP2027 builder.
    :param source_array: 2D numpy array, each line contains
                        [lat(deg), lon(deg), depth(km), strike(deg), dip(deg), rake(deg),
                        length_strike(km), length_dip(km), slip(m), m0(Nm),
                        stf_array(dimensionless)]
                        The stf at the end will be normalized by m0.
    :param obs_array_single_point: 1D numpy array,
                        [lat(deg), lon(deg), depth(km),
                        strike(deg), dip(deg), rake(deg)]
    :param srate_stf: Sampling rate of stf in Hz.
    :param tectonic_stress: Tectonic stress tensor in NED axis,
            [s_nn, s_ne, s_nd, s_ee, s_ed, s_dd] (Pa);
    :param mu_f: Coefficient or effective coefficient of friction.
    :param B_pore: Skempton's coefficient. If zero, the mu_f means effective coefficient of friction.
    :param max_slowness: Optional slowness bound (s/km) for late-time processing.
    :param green_info:
    :param path_results_each:
    :param use_spherical:
    :param static_stress: Static stress tensor used for correcting zero-frequency values.
    :param check_finish: If True, read the stress_ned.npy file if it already exists

    Note: The sampling interval for all return values
          is the same as green_info['sampling_interval']
    :return: (
        stress_ned,
        n,
        d,
        sigma,
        tau,
        cfs,
        rake
    )
    """
    print("obs point:", obs_array_single_point)
    file_name = _receiver_name(obs_array_single_point)

    if isinstance(source_array, str):
        source_array = np.load(source_array)

    if green_info is None:
        green_info = _read_green_info(path_green)

    # Synthesize (or load cached) dynamic stress in NED axis: [nn, ne, nd, ee, ed, dd]
    stress_ned = load_or_synthesize_stress_ned(
        path_green=path_green,
        source_array=source_array,
        obs_array_single_point=obs_array_single_point,
        srate_stf=srate_stf,
        static_stress=static_stress,
        max_slowness=max_slowness,
        green_info=green_info,
        use_spherical=use_spherical,
        path_results_each=path_results_each,
        file_name=file_name,
        check_finish=check_finish,
    )

    N = stress_ned.shape[0]
    tectonic_stress = np.asarray(tectonic_stress, dtype=float).reshape(6)
    # Total stress at each time = dynamic + tectonic (Voigt 6 components)
    stress_total = stress_ned + tectonic_stress

    # Get plane normal n and two in-plane orthonormal directions via plane2nd:
    # - rake = 0° -> strike-parallel slip direction (basis u)
    # - rake = 90° -> up-dip slip direction (basis v)
    n0, d_r0 = plane2nd(
        float(obs_array_single_point[3]),  # strike (deg)
        float(obs_array_single_point[4]),  # dip (deg)
        0.0,  # rake=0°
    )
    _, d_r90 = plane2nd(
        float(obs_array_single_point[3]),
        float(obs_array_single_point[4]),
        90.0,  # rake=90°
    )
    n = n0.flatten()  # (3,)
    u = d_r0.flatten()  # (3,) - along strike
    v = d_r90.flatten()  # (3,) - along dip

    sigma_vec_total = cal_stress_vector_ned_dynamic(stress_total, n)  # (N,3)
    stress_scale = np.max(np.abs(stress_ned), axis=1) + np.max(np.abs(tectonic_stress))
    d_opt, rake_deg = _optimal_slip_direction(sigma_vec_total, u, v, stress_scale)

    # Stress changes (earthquake-induced only) projected on n and d_opt,
    # consistent with cal_cfs_static_single_point_opt_rake
    sigma_vec = cal_stress_vector_ned_dynamic(stress_ned, n)  # (N,3)
    sigma_n = np.einsum("ij,j->i", sigma_vec, n)  # (N,)
    tau = np.einsum("ij,ij->i", sigma_vec, d_opt)  # (N,)

    if B_pore == 0:
        cfs = cal_coulomb_failure_stress(
            norm_stress=sigma_n, shear_stress=tau, mu_f=mu_f
        )
    else:
        mean_stress = (stress_ned[:, 0] + stress_ned[:, 3] + stress_ned[:, 5]) / 3.0
        cfs = cal_coulomb_failure_stress_poroelasticity(
            norm_stress=sigma_n,
            shear_stress=tau,
            mean_stress=mean_stress,
            mu_f=mu_f,
            B_pore=B_pore,
        )

    if path_results_each is not None:
        results = (
            stress_ned,  # keep the raw dynamic part for _stress_ned.npy
            np.ones((N, 3)) * n[None, :],  # normal_vector
            d_opt,  # rupture_vector (time-varying, optimal)
            sigma_n,  # normal_stress
            tau,  # shear_stress
        )
        np.save(
            str(
                os.path.join(
                    path_results_each,
                    file_name + "_os_cfs.npy",
                )
            ),
            cfs,
        )
        for j in range(len(result_name_list)):
            np.save(
                str(
                    os.path.join(
                        path_results_each,
                        file_name + "_os_%s.npy" % result_name_list[j],
                    )
                ),
                results[j + 1],
            )
        np.save(os.path.join(path_results_each, file_name + "_os_rake.npy"), rake_deg)

    return (
        stress_ned,
        np.ones((N, 3)) * n[None, :],
        d_opt,
        sigma_n,
        tau,
        cfs,
        rake_deg,
    )


def cal_cfs_dynamic_single_point_oop(
    path_green: str,
    source_array: Union[np.ndarray, str],
    obs_array_single_point: np.ndarray,
    srate_stf: float,
    tectonic_stress_type: int,
    tectonic_stress: Union[list[float], np.ndarray],
    mu_f: float = 0.4,
    B_pore: float = 0,
    max_slowness: float = None,
    green_info: dict = None,
    path_results_each: str = None,
    use_spherical: bool = False,
    static_stress=None,
    check_finish: bool = False,
):
    """
    :param path_green: Root directory of Green's function library created
                       by the QSEIS2027 or QSSP2027 builder.
    :param source_array: 2D numpy array, each line contains
                        [lat(deg), lon(deg), depth(km), strike(deg), dip(deg), rake(deg),
                        length_strike(km), length_dip(km), slip(m), m0(Nm),
                        stf_array(dimensionless)]
                        The stf at the end will be normalized by m0.
    :param obs_array_single_point: 1D numpy array,
                        [lat(deg), lon(deg), depth(km)]
    :param srate_stf: Sampling rate of stf in Hz.
    :param static_stress: Static stress tensor used for correcting zero-frequency values.
    :param tectonic_stress_type: 1 for stress, 2 for orientations
    :param tectonic_stress:
            When tectonic_stress_type=1, tectonic stress tensor in NED axis,
            [s_nn, s_ne, s_nd, s_ee, s_ed, s_dd] (Pa);
            when tectonic_stress_type=2, tectonic stress tensor in NED axis,
            [azimuth1, plunge1, azimuth2, plunge2, azimuth3, plunge3] (deg);
    :param mu_f: Coefficient or effective coefficient of friction.
    :param B_pore: Skempton's coefficient. If zero, the mu_f means effective coefficient of friction.
    :param max_slowness: Optional slowness bound (s/km) for late-time processing.
    :param green_info:
    :param path_results_each:
    :param use_spherical:
    :param check_finish: If True, read the stress_ned.npy file if it already exists

    Note: The sampling interval for all return values is the same as green'info ['sampling_interval ']
    :return: (
        stress_ned,
        n1,
        d1,
        sigma1,
        tau1,
        n2,
        d2,
        sigma2,
        tau2,
        cfs,
    )

    """
    print("obs point:", obs_array_single_point)
    file_name = _receiver_name(obs_array_single_point)
    if isinstance(source_array, str):
        source_array = np.load(source_array)
    if green_info is None:
        green_info = _read_green_info(path_green)

    stress_ned = load_or_synthesize_stress_ned(
        path_green=path_green,
        source_array=source_array,
        obs_array_single_point=obs_array_single_point,
        srate_stf=srate_stf,
        static_stress=static_stress,
        max_slowness=max_slowness,
        green_info=green_info,
        use_spherical=use_spherical,
        path_results_each=path_results_each,
        file_name=file_name,
        check_finish=check_finish,
    )

    N = stress_ned.shape[0]

    # --- Stack (N,6) components [nn,ne,nd,ee,ed,dd] into symmetric tensors (N,3,3) ---
    # sigma_nn, sigma_ne, sigma_nd, sigma_ee, sigma_ed, sigma_dd  (N,6)
    s_nn = stress_ned[:, 0]
    s_ne = stress_ned[:, 1]
    s_nd = stress_ned[:, 2]
    s_ee = stress_ned[:, 3]
    s_ed = stress_ned[:, 4]
    s_dd = stress_ned[:, 5]

    sigma = np.empty((N, 3, 3), dtype=stress_ned.dtype)
    sigma[:, 0, 0] = s_nn
    sigma[:, 0, 1] = s_ne
    sigma[:, 0, 2] = s_nd
    sigma[:, 1, 0] = s_ne
    sigma[:, 1, 1] = s_ee
    sigma[:, 1, 2] = s_ed
    sigma[:, 2, 0] = s_nd
    sigma[:, 2, 1] = s_ed
    sigma[:, 2, 2] = s_dd

    # Build tectonic stress tensor T (3x3) or principal-axis matrix R
    if tectonic_stress_type == 1:
        # tectonic_stress = [s_nn, s_ne, s_nd, s_ee, s_ed, s_dd] (Pa)
        t = np.asarray(tectonic_stress, dtype=float)
        T = np.array(
            [[t[0], t[1], t[2]], [t[1], t[3], t[4]], [t[2], t[4], t[5]]], dtype=float
        )
        # Batched eigendecomposition for S = sigma + T
        S = sigma + T  # broadcast to (N,3,3)
        # S is symmetric: batched eigh returns real, ascending eigenvalues
        evals, evecs = np.linalg.eigh(S)  # evals: (N,3), evecs: (N,3,3)
        # Descending order; columns are principal directions. Remove the arbitrary
        # eigenvector signs so that plane 1 / plane 2 are labeled reproducibly.
        R = orient_principal_axes(evecs[:, :, ::-1])
    elif tectonic_stress_type == 2:
        # tectonic_stress = [az1, pl1, az2, pl2, az3, pl3] (deg)
        ts = np.asarray(tectonic_stress, dtype=float)
        R_const = np.zeros((3, 3), dtype=float)
        for i in range(3):
            phi = np.deg2rad(ts[2 * i])  # azimuth
            delta = np.deg2rad(ts[2 * i + 1])  # plunge
            R_const[:, i] = [
                np.cos(phi) * np.cos(delta),
                np.sin(phi) * np.cos(delta),
                np.sin(delta),
            ]
        R_const = R_const[
            :, ::-1
        ]  # keep the same column order convention as the static implementation
        R = np.broadcast_to(R_const, (N, 3, 3)).copy()
    else:
        raise ValueError("tectonic_stress_type must be 1 or 2")

    # Two candidate fault planes in principal-stress coordinates
    # closed-form as in the static version
    theta = (np.pi / 4.0) if (mu_f == 0) else 0.5 * np.arctan(1.0 / mu_f)
    n_prin1 = np.array([np.cos(theta), 0.0, np.sin(theta)], dtype=float)
    d_prin1 = np.array([np.sin(theta), 0.0, -np.cos(theta)], dtype=float)
    n_prin2 = np.array([np.cos(theta), 0.0, -np.sin(theta)], dtype=float)
    d_prin2 = np.array([np.sin(theta), 0.0, np.cos(theta)], dtype=float)

    # Rotate to NED coordinates in batch
    # (N,3,3) @ (3,) -> (N,3)
    n1 = R @ n_prin1
    d1 = R @ d_prin1
    n2 = R @ n_prin2
    d2 = R @ d_prin2

    # If the z-component of normal is positive (upward), flip both normal and slip to keep the same orientation rule as the static version
    flip1 = n1[:, 2] > 0.0
    n1[flip1] = -n1[flip1]
    d1[flip1] = -d1[flip1]
    flip2 = n2[:, 2] > 0.0
    n2[flip2] = -n2[flip2]
    d2[flip2] = -d2[flip2]

    # Batched stress projections onto normal/slip directions
    sigvec1 = np.einsum("nij,nj->ni", sigma, n1)  # (N,3)
    sigvec2 = np.einsum("nij,nj->ni", sigma, n2)

    sigma1 = np.einsum("ni,ni->n", sigvec1, n1)  # (N,)
    tau1 = np.einsum("ni,ni->n", sigvec1, d1)  # (N,)

    sigma2 = np.einsum("ni,ni->n", sigvec2, n2)
    tau2 = np.einsum("ni,ni->n", sigvec2, d2)

    if B_pore == 0:
        cfs = cal_coulomb_failure_stress(
            norm_stress=sigma2, shear_stress=tau2, mu_f=mu_f
        )
    else:
        mean_stress = (sigma[:, 0, 0] + sigma[:, 1, 1] + sigma[:, 2, 2]) / 3.0
        cfs = cal_coulomb_failure_stress_poroelasticity(
            norm_stress=sigma2,
            shear_stress=tau2,
            mean_stress=mean_stress,
            mu_f=mu_f,
            B_pore=B_pore,
        )

    if path_results_each is not None:
        results = (
            stress_ned,
            [n1, d1, sigma1, tau1],
            [n2, d2, sigma2, tau2],
            cfs,
        )
        np.save(os.path.join(path_results_each, file_name + "_oop_cfs.npy"), cfs)
        for jj in range(2):
            for j, key in enumerate(result_name_list):
                np.save(
                    os.path.join(
                        path_results_each, f"{file_name}_oop_{key}{jj + 1}.npy"
                    ),
                    results[jj + 1][j],
                )

    return (
        stress_ned,
        n1,
        d1,
        sigma1,
        tau1,
        n2,
        d2,
        sigma2,
        tau2,
        cfs,
    )


def load_static_stress_enz(config: CfsConfig, file_name: str, n_points: int):
    """
    Load the static stress tensors computed by cfs_static (NED axis) and convert
    them to ENZ axis for the zero-frequency correction.
    Return None if config.correct_zero_freq is False.
    """
    if not config.correct_zero_freq:
        return None
    if config.max_slowness is None:
        warnings.warn(
            "correct_zero_freq is True but max_slowness is None, "
            "the zero-frequency correction will not be applied."
        )
    path_static_stress = os.path.join(config.path_output_results_static, file_name)
    if not os.path.exists(path_static_stress):
        raise FileNotFoundError(
            "%s not found, compute static stress before the dynamic stress "
            "when correct_zero_freq is True." % path_static_stress
        )
    stress_ned = np.load(path_static_stress)
    if stress_ned.shape[0] != n_points:
        raise ValueError(
            "%s has %d points, but %d obs points are used in dynamic computing."
            % (path_static_stress, stress_ned.shape[0], n_points)
        )
    return static_stress_ned2enz(stress_ned)


def prepare_compute_cfs(config: CfsConfig):
    source_array = read_source_array(
        source_inds=config.source_inds,
        path_input=config.path_input,
    )
    if config.slip_thresh > 0:
        source_array = ignore_slip_source_array(source_array, config.slip_thresh)
    if config.cut_stf > 0:
        source_array = cut_stf_modify_source_array(source_array, config.cut_stf)
    green_info = _load_green_info(config)
    path_results_each = os.path.join(config.path_output, "grn_d", "results_each")
    os.makedirs(path_results_each, exist_ok=True)
    np.save(os.path.join(path_results_each, "source_array.npy"), source_array)
    for ind_obs in config.obs_inds:
        obs_plane = pd.read_csv(
            str(os.path.join(config.path_input, "obs_plane%d.csv" % ind_obs)),
            index_col=False,
            header=None,
        ).to_numpy()
        static_stress_obs = load_static_stress_enz(
            config, "stress_tensor_plane%d.npy" % ind_obs, len(obs_plane)
        )
        result_dirs = _receiver_result_dirs(path_results_each, obs_plane, create=True)
        if config.optimal_type == 0:
            inp_list = []
            for i in range(len(obs_plane)):
                inp = [
                    config.path_green_dynamic,
                    obs_plane[i, :6],
                    1 / config.sampling_interval_stf,
                    config.mu_f,
                    config.B_pore,
                    config.max_slowness,
                    green_info,
                    result_dirs[i],
                    config.use_spherical,
                    None if static_stress_obs is None else static_stress_obs[i],
                ]
                inp_list.append(inp)
            with open(
                os.path.join(path_results_each, "group_list_%d.pkl" % ind_obs), "wb"
            ) as fw:
                pickle.dump(inp_list, fw)  # type: ignore
        elif config.optimal_type == 1:
            inp_list = []
            for i in range(len(obs_plane)):
                inp = [
                    config.path_green_dynamic,
                    obs_plane[i, :5],
                    1 / config.sampling_interval_stf,
                    config.tectonic_stress,
                    config.mu_f,
                    config.B_pore,
                    config.max_slowness,
                    green_info,
                    result_dirs[i],
                    config.use_spherical,
                    None if static_stress_obs is None else static_stress_obs[i],
                ]
                inp_list.append(inp)
            with open(
                os.path.join(path_results_each, "group_list_%d.pkl" % ind_obs), "wb"
            ) as fw:
                pickle.dump(inp_list, fw)  # type: ignore
        elif config.optimal_type == 2:
            inp_list = []
            for i in range(len(obs_plane)):
                inp = [
                    config.path_green_dynamic,
                    obs_plane[i, :3],
                    1 / config.sampling_interval_stf,
                    config.tectonic_stress_type,
                    config.tectonic_stress,
                    config.mu_f,
                    config.B_pore,
                    config.max_slowness,
                    green_info,
                    result_dirs[i],
                    config.use_spherical,
                    None if static_stress_obs is None else static_stress_obs[i],
                ]
                inp_list.append(inp)
            with open(
                os.path.join(path_results_each, "group_list_%d.pkl" % ind_obs), "wb"
            ) as fw:
                pickle.dump(inp_list, fw)  # type: ignore


def build_parallel_jobs(input_list, path_source_array, optimal_type, check_finished):
    """
    Convert the pickled input lists into positional args of the target function.
    Each input list ends with `static_stress`, the targets take `check_finish`
    as the next positional argument.
    """
    jobs = []
    for args in input_list:
        # [path_green, source_array, ..., static_stress, check_finish]
        args = [args[0], path_source_array] + args[1:] + [check_finished]
        jobs.append(args)
    return jobs


# Thread-count variables of OpenMP, Intel MKL, OpenBLAS and Apple Accelerate
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@contextlib.contextmanager
def limit_worker_threads(num_threads: int = 1):
    """
    Set the thread-count environment variables while worker processes are started.

    BLAS/OpenMP libraries read these variables when numpy is imported, so they only
    take effect in newly spawned child processes, not in the current process.
    The original values are restored on exit, so they do not leak into later code
    or subprocesses.
    """
    old_values = {key: os.environ.get(key) for key in THREAD_ENV_VARS}
    for key in THREAD_ENV_VARS:
        os.environ[key] = str(num_threads)
    try:
        yield
    finally:
        for key, value in old_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_parallel_jobs(target, jobs, processes_num: int):
    """
    Run target(*job) for every job in a pool of spawned worker processes.

    - The "spawn" start method is used through a local context, the global start
      method of the program is not changed. "spawn" is the only method on Windows
      and the default on macOS. On Linux it avoids forking a parent whose BLAS/OpenMP
      thread pools are already initialized: a forked child keeps all these threads
      (the thread-count variables are ignored) and some OpenMP runtimes may hang.
    - Each worker uses one BLAS/OpenMP thread to avoid oversubscription.
    - Workers are reused for all chunks, so numpy/scipy/pygrnwang are imported only
      once per worker.

    Scripts calling this function must be protected by `if __name__ == "__main__":`.
    """
    if len(jobs) == 0:
        return
    processes_num = max(1, min(int(processes_num), len(jobs)))
    chunksize = max(1, math.ceil(len(jobs) / (processes_num * 4)))
    ctx = get_context("spawn")
    with limit_worker_threads(1):
        with ctx.Pool(processes=processes_num) as pool:
            pool.starmap(target, jobs, chunksize=chunksize)


def compute_dynamic_cfs_parallel(config: CfsConfig):
    s = datetime.datetime.now()

    prepare_compute_cfs(config)
    path_results_each = str(os.path.join(config.path_output, "grn_d", "results_each"))
    path_source_array = str(os.path.join(path_results_each, "source_array.npy"))
    for ind_obs in config.obs_inds:
        print("Parallel computing cfs on Plane No.%d" % ind_obs)
        print("This process may take a long time.")
        with open(
            os.path.join(path_results_each, f"group_list_{ind_obs}.pkl"), "rb"
        ) as fr:
            input_list = pickle.load(fr)

        jobs = build_parallel_jobs(
            input_list, path_source_array, config.optimal_type, config.check_finished
        )

        if config.optimal_type == 0:
            target = cal_cfs_dynamic_single_point_fm
        elif config.optimal_type == 1:
            target = cal_cfs_dynamic_single_point_opt_rake
        elif config.optimal_type == 2:
            target = cal_cfs_dynamic_single_point_oop
        else:
            raise ValueError("optimal_type must be 0/1/2")

        run_parallel_jobs(target, jobs, config.processes_num)

        obs_plane = pd.read_csv(
            os.path.join(config.path_input, f"obs_plane{ind_obs}.csv"),
            index_col=False,
            header=None,
        ).to_numpy()
        read_stress_results(
            config=config,
            obs_plane=obs_plane,
            ind_obs=ind_obs,
        )

    e = datetime.datetime.now()
    print("run time:", e - s)


def compute_dynamic_cfs_sequential(config: CfsConfig):
    s = datetime.datetime.now()
    source_array = read_source_array(
        source_inds=config.source_inds,
        path_input=config.path_input,
    )
    if config.slip_thresh > 0:
        source_array = ignore_slip_source_array(source_array, config.slip_thresh)
    if config.cut_stf > 0:
        source_array = cut_stf_modify_source_array(source_array, config.cut_stf)
    green_info = _load_green_info(config)
    path_results_each = os.path.join(config.path_output, "grn_d", "results_each")
    os.makedirs(path_results_each, exist_ok=True)
    for ind_obs in config.obs_inds:
        obs_plane = pd.read_csv(
            str(os.path.join(config.path_input, "obs_plane%d.csv" % ind_obs)),
            index_col=False,
            header=None,
        ).to_numpy()
        static_stress_obs = load_static_stress_enz(
            config, "stress_tensor_plane%d.npy" % ind_obs, len(obs_plane)
        )
        result_dirs = _receiver_result_dirs(path_results_each, obs_plane, create=True)

        if config.optimal_type == 0:
            for i in tqdm(
                range(len(obs_plane)),
                desc="Computing dynamic Coulomb Failure Stress change at No.%d plane"
                "(fixed focal mechanism)" % ind_obs,
            ):
                static_stress = None if static_stress_obs is None else static_stress_obs[i]
                cal_cfs_dynamic_single_point_fm(
                    path_green=config.path_green_dynamic,
                    source_array=source_array,
                    obs_array_single_point=obs_plane[i, :6],
                    srate_stf=1 / config.sampling_interval_stf,
                    mu_f=config.mu_f,
                    B_pore=config.B_pore,
                    static_stress=static_stress,
                    max_slowness=config.max_slowness,
                    green_info=green_info,
                    path_results_each=result_dirs[i],
                    use_spherical=config.use_spherical,
                    check_finish=config.check_finished,
                )
        elif config.optimal_type == 1:
            for i in tqdm(
                range(len(obs_plane)),
                desc="Computing dynamic Coulomb Failure Stress change at No.%d plane"
                "(optimal rake)" % ind_obs,
            ):
                cal_cfs_dynamic_single_point_opt_rake(
                    path_green=config.path_green_dynamic,
                    source_array=source_array,
                    obs_array_single_point=obs_plane[i, :5],
                    srate_stf=1 / config.sampling_interval_stf,
                    tectonic_stress=config.tectonic_stress,
                    mu_f=config.mu_f,
                    B_pore=config.B_pore,
                    static_stress=None if static_stress_obs is None else static_stress_obs[i],
                    max_slowness=config.max_slowness,
                    green_info=green_info,
                    path_results_each=result_dirs[i],
                    use_spherical=config.use_spherical,
                    check_finish=config.check_finished,
                )
        elif config.optimal_type == 2:
            for i in tqdm(
                range(len(obs_plane)),
                desc="Computing dynamic Coulomb Failure Stress change at No.%d plane"
                "(optimally oriented planes)" % ind_obs,
            ):
                cal_cfs_dynamic_single_point_oop(
                    path_green=config.path_green_dynamic,
                    source_array=source_array,
                    obs_array_single_point=obs_plane[i, :3],
                    srate_stf=1 / config.sampling_interval_stf,
                    tectonic_stress_type=config.tectonic_stress_type,
                    tectonic_stress=config.tectonic_stress,
                    mu_f=config.mu_f,
                    B_pore=config.B_pore,
                    static_stress=None if static_stress_obs is None else static_stress_obs[i],
                    max_slowness=config.max_slowness,
                    green_info=green_info,
                    path_results_each=result_dirs[i],
                    use_spherical=config.use_spherical,
                    check_finish=config.check_finished,
                )
        read_stress_results(
            config=config,
            obs_plane=obs_plane,
            ind_obs=ind_obs,
        )
    e = datetime.datetime.now()
    print("run time:", e - s)


result_name_list = [
    "normal_vector",
    "rupture_vector",
    "normal_stress",
    "shear_stress",
]


def read_stress_results(config: CfsConfig, obs_plane, ind_obs):
    print("Outputting results for No.%d obs_plane to csv files" % ind_obs)
    path_results_each = os.path.join(config.path_output, "grn_d", "results_each")
    path_output_results = config.path_output_results_dynamic
    os.makedirs(path_output_results, exist_ok=True)

    if config.optimal_type == 0:
        file_info = [[item, "_%s.npy" % item, 1] for item in result_name_list]
        file_info[0][2] = 3
        file_info[1][2] = 3
        file_info = file_info + [["cfs", "_cfs.npy", 1]]
    elif config.optimal_type == 1:
        file_info = [[item, "_os_%s.npy" % item, 1] for item in result_name_list]
        file_info[0][2] = 3
        file_info[1][2] = 3
        file_info = file_info + [["rake", "_os_rake.npy", 1], ["cfs", "_os_cfs.npy", 1]]
    elif config.optimal_type == 2:
        file_info1 = [
            [item + "1", "_oop_%s1.npy" % item, 1] for item in result_name_list
        ]
        file_info2 = [
            [item + "2", "_oop_%s2.npy" % item, 1] for item in result_name_list
        ]
        file_info1[0][2] = 3
        file_info1[1][2] = 3
        file_info2[0][2] = 3
        file_info2[1][2] = 3
        file_info = file_info1 + file_info2 + [["cfs", "_oop_cfs.npy", 1]]
    else:
        raise ValueError("optimal_type must be 0/1/2")
    file_info = [["stress_ned", "_stress_ned.npy", 6]] + file_info
    data = {
        key: np.zeros((len(obs_plane) * col_num, config.sampling_num))
        for key, _, col_num in file_info
    }
    for i, directory in enumerate(_receiver_result_dirs(path_results_each, obs_plane)):
        fname = _receiver_name(obs_plane[i])
        for key, suffix, col_num in file_info:
            arr = np.load(os.path.join(directory, fname + suffix))
            data[key][i * col_num : (i + 1) * col_num] = arr.T

    for key, arr in data.items():
        if config.optimal_type == 0:
            out_name = "%s_dynamic_plane%d.csv" % (key, ind_obs)
        elif config.optimal_type == 1:
            out_name = "%s_dynamic_plane%d.csv" % (key + "_os", ind_obs)
        elif config.optimal_type == 2:
            out_name = "%s_dynamic_plane%d.csv" % (key + "_oop", ind_obs)
        else:
            raise ValueError("optimal_type must be 0/1/2")
        pd.DataFrame(arr).to_csv(
            os.path.join(path_output_results, out_name), header=False, index=False
        )


def prepare_compute_cfs_fix_depth(
    config: CfsConfig, obs_depth: float = None, receiver_mechanism=None
):
    if obs_depth is None:
        obs_depth = config.fixed_obs_depth
    if receiver_mechanism is None:
        receiver_mechanism = config.receiver_mechanism
    source_array = read_source_array(
        source_inds=config.source_inds,
        path_input=config.path_input,
    )
    if config.slip_thresh > 0:
        source_array = ignore_slip_source_array(source_array, config.slip_thresh)
    if config.cut_stf > 0:
        source_array = cut_stf_modify_source_array(source_array, config.cut_stf)
    if config.optimal_type in (0, 1) and receiver_mechanism is None:
        mt_mean = np.zeros(6)
        for i in range(len(source_array)):
            mt_i = check_convert_fm(source_array[i, 3:6])
            mt_i = np.array(mt_i) * source_array[i, 9]
            mt_mean = mt_mean + mt_i
        receiver_mechanism = mt2plane(mt=mt_mean)[0]
        print(
            "receiver_mechanism is (strike, dip, rake)=(%.2f, %.2f, %.2f) deg."
            % (receiver_mechanism[0], receiver_mechanism[1], receiver_mechanism[2])
        )
    green_info = _load_green_info(config)
    path_results_each = os.path.join(config.path_output, "grn_d", "results_each")
    os.makedirs(path_results_each, exist_ok=True)

    Nx = cal_grid_num(config.obs_lat_range, config.obs_delta_lat)
    Ny = cal_grid_num(config.obs_lon_range, config.obs_delta_lon)

    obs_plane = np.zeros((Nx * Ny, 6))
    obs_plane[:, 2] = obs_plane[:, 2] + obs_depth
    lat_array = np.linspace(config.obs_lat_range[0], config.obs_lat_range[1], Nx)
    lon_array = np.linspace(config.obs_lon_range[0], config.obs_lon_range[1], Ny)
    for i in range(Nx):
        for j in range(Ny):
            ind = j + i * Ny
            obs_plane[ind, :2] = np.array([lat_array[i], lon_array[j]])
    if config.optimal_type == 0:
        obs_plane[:, 3] = obs_plane[:, 3] + receiver_mechanism[0]
        obs_plane[:, 4] = obs_plane[:, 4] + receiver_mechanism[1]
        obs_plane[:, 5] = obs_plane[:, 5] + receiver_mechanism[2]
    elif config.optimal_type == 1:
        obs_plane[:, 3] = obs_plane[:, 3] + receiver_mechanism[0]
        obs_plane[:, 4] = obs_plane[:, 4] + receiver_mechanism[1]
        obs_plane = obs_plane[:, :5]
    elif config.optimal_type == 2:
        obs_plane = obs_plane[:, :3]

    np.save(os.path.join(path_results_each, "source_array.npy"), source_array)
    np.save(
        os.path.join(path_results_each, "obs_plane_%.2f.npy" % obs_depth), obs_plane
    )
    static_stress_obs = load_static_stress_enz(
        config, "stress_tensor_dep_%.2f.npy" % obs_depth, len(obs_plane)
    )
    result_dirs = _receiver_result_dirs(path_results_each, obs_plane, create=True)

    if config.optimal_type == 0:
        inp_list = []
        for i in range(len(obs_plane)):
            inp = [
                config.path_green_dynamic,
                obs_plane[i, :6],
                1 / config.sampling_interval_stf,
                config.mu_f,
                config.B_pore,
                config.max_slowness,
                green_info,
                result_dirs[i],
                config.use_spherical,
                None if static_stress_obs is None else static_stress_obs[i],
            ]
            inp_list.append(inp)
        with open(
            os.path.join(path_results_each, "group_list_%.2f.pkl" % obs_depth), "wb"
        ) as fw:
            pickle.dump(inp_list, fw)  # type: ignore
    elif config.optimal_type == 1:
        inp_list = []
        for i in range(len(obs_plane)):
            inp = [
                config.path_green_dynamic,
                obs_plane[i, :5],
                1 / config.sampling_interval_stf,
                config.tectonic_stress,
                config.mu_f,
                config.B_pore,
                config.max_slowness,
                green_info,
                result_dirs[i],
                config.use_spherical,
                None if static_stress_obs is None else static_stress_obs[i],
            ]
            inp_list.append(inp)
        with open(
            os.path.join(path_results_each, "group_list_%.2f.pkl" % obs_depth), "wb"
        ) as fw:
            pickle.dump(inp_list, fw)  # type: ignore
    elif config.optimal_type == 2:
        inp_list = []
        for i in range(len(obs_plane)):
            inp = [
                config.path_green_dynamic,
                obs_plane[i, :3],
                1 / config.sampling_interval_stf,
                config.tectonic_stress_type,
                config.tectonic_stress,
                config.mu_f,
                config.B_pore,
                config.max_slowness,
                green_info,
                result_dirs[i],
                config.use_spherical,
                None if static_stress_obs is None else static_stress_obs[i],
            ]
            inp_list.append(inp)
        with open(
            os.path.join(path_results_each, "group_list_%.2f.pkl" % obs_depth), "wb"
        ) as fw:
            pickle.dump(inp_list, fw)  # type: ignore


def compute_dynamic_cfs_fix_depth_parallel(
    config: CfsConfig, obs_depth: float = None, receiver_mechanism=None
):
    s = datetime.datetime.now()
    if obs_depth is None:
        obs_depth = config.fixed_obs_depth

    prepare_compute_cfs_fix_depth(config, obs_depth, receiver_mechanism)
    path_results_each = str(os.path.join(config.path_output, "grn_d", "results_each"))
    path_source_array = str(os.path.join(path_results_each, "source_array.npy"))
    print("Parallel computing cfs on  %.2f km depth" % obs_depth)
    print("This process may take a long time.")
    with open(
        os.path.join(path_results_each, f"group_list_%.2f.pkl" % obs_depth), "rb"
    ) as fr:
        input_list = pickle.load(fr)

    jobs = build_parallel_jobs(
        input_list, path_source_array, config.optimal_type, config.check_finished
    )

    if config.optimal_type == 0:
        target = cal_cfs_dynamic_single_point_fm
    elif config.optimal_type == 1:
        target = cal_cfs_dynamic_single_point_opt_rake
    elif config.optimal_type == 2:
        target = cal_cfs_dynamic_single_point_oop
    else:
        raise ValueError("optimal_type must be 0/1/2")

    run_parallel_jobs(target, jobs, config.processes_num)

    obs_plane = np.load(
        os.path.join(path_results_each, "obs_plane_%.2f.npy" % obs_depth)
    )
    read_stress_results_fix_depth(
        config=config,
        obs_plane=obs_plane,
        obs_depth=obs_depth,
    )

    e = datetime.datetime.now()
    print("run time:", e - s)


def compute_dynamic_cfs_fix_depth_sequential(
    config: CfsConfig,
    obs_depth: float = None,
    receiver_mechanism: list = None,
    obs_lat_range: list = None,
    obs_lon_range: list = None,
    obs_delta_lat: float = None,
    obs_delta_lon: float = None,
):
    """
    Compute static Coulomb failure stress change at fixed depth.

    :param config:
    :param obs_depth: Observation depth, Default equals to config.fixed_obs_depth, unit km.
    :param receiver_mechanism: [strike, dip, rake] of receiver fault, default equals to
                               config.receiver_mechanism, if both None, set as the
                               mean focal mechanism of the source faults.
    :param obs_lat_range: Default equals to config.obs_x_range, unit deg.
    :param obs_lon_range: Default equals to config.obs_y_range, unit deg.
    :param obs_delta_lat: Default equals to config.obs_delta_x, unit deg.
    :param obs_delta_lon: Default equals to config.obs_delta_y, unit deg.
    """
    if obs_depth is None:
        obs_depth = config.fixed_obs_depth
    if receiver_mechanism is None:
        receiver_mechanism = config.receiver_mechanism

    if obs_lat_range is None:
        obs_lat_range = config.obs_lat_range
    if obs_lon_range is None:
        obs_lon_range = config.obs_lon_range
    if obs_delta_lat is None:
        obs_delta_lat = config.obs_delta_lat
    if obs_delta_lon is None:
        obs_delta_lon = config.obs_delta_lon

    s = datetime.datetime.now()

    source_array = read_source_array(
        source_inds=config.source_inds,
        path_input=config.path_input,
    )
    if config.slip_thresh > 0:
        source_array = ignore_slip_source_array(source_array, config.slip_thresh)
    if config.cut_stf > 0:
        source_array = cut_stf_modify_source_array(source_array, config.cut_stf)
    if config.optimal_type in (0, 1) and receiver_mechanism is None:
        mt_mean = np.zeros(6)
        for i in range(len(source_array)):
            mt_i = check_convert_fm(source_array[i, 3:6])
            mt_i = np.array(mt_i) * source_array[i, 9]
            mt_mean = mt_mean + mt_i
        receiver_mechanism = mt2plane(mt=mt_mean)[0]
        print(
            "receiver_mechanism is (strike, dip, rake)=(%.2f, %.2f, %.2f) deg."
            % (receiver_mechanism[0], receiver_mechanism[1], receiver_mechanism[2])
        )
    green_info = _load_green_info(config)
    path_results_each = os.path.join(config.path_output, "grn_d", "results_each")
    os.makedirs(path_results_each, exist_ok=True)

    Nx = cal_grid_num(obs_lat_range, obs_delta_lat)
    Ny = cal_grid_num(obs_lon_range, obs_delta_lon)

    obs_plane = np.zeros((Nx * Ny, 6))
    obs_plane[:, 2] = obs_plane[:, 2] + obs_depth
    lat_array = np.linspace(obs_lat_range[0], obs_lat_range[1], Nx)
    lon_array = np.linspace(obs_lon_range[0], obs_lon_range[1], Ny)
    for i in range(Nx):
        for j in range(Ny):
            ind = j + i * Ny
            obs_plane[ind, :2] = np.array([lat_array[i], lon_array[j]])
    if config.optimal_type == 0:
        obs_plane[:, 3] = obs_plane[:, 3] + receiver_mechanism[0]
        obs_plane[:, 4] = obs_plane[:, 4] + receiver_mechanism[1]
        obs_plane[:, 5] = obs_plane[:, 5] + receiver_mechanism[2]
    elif config.optimal_type == 1:
        obs_plane[:, 3] = obs_plane[:, 3] + receiver_mechanism[0]
        obs_plane[:, 4] = obs_plane[:, 4] + receiver_mechanism[1]

    static_stress_obs = load_static_stress_enz(
        config, "stress_tensor_dep_%.2f.npy" % obs_depth, len(obs_plane)
    )
    result_dirs = _receiver_result_dirs(path_results_each, obs_plane, create=True)

    for i in tqdm(
        range(len(obs_plane)),
        desc="Computing dynamic Coulomb Failure Stress change at depth %f" % obs_depth,
    ):
        static_stress = None if static_stress_obs is None else static_stress_obs[i]
        if config.optimal_type == 0:
            cal_cfs_dynamic_single_point_fm(
                path_green=config.path_green_dynamic,
                source_array=source_array,
                obs_array_single_point=obs_plane[i, :6],
                srate_stf=1 / config.sampling_interval_stf,
                mu_f=config.mu_f,
                B_pore=config.B_pore,
                static_stress=static_stress,
                max_slowness=config.max_slowness,
                green_info=green_info,
                path_results_each=result_dirs[i],
                use_spherical=config.use_spherical,
                check_finish=config.check_finished,
            )
        elif config.optimal_type == 1:
            cal_cfs_dynamic_single_point_opt_rake(
                path_green=config.path_green_dynamic,
                source_array=source_array,
                obs_array_single_point=obs_plane[i, :5],
                tectonic_stress=config.tectonic_stress,
                srate_stf=1 / config.sampling_interval_stf,
                mu_f=config.mu_f,
                B_pore=config.B_pore,
                static_stress=static_stress,
                max_slowness=config.max_slowness,
                green_info=green_info,
                path_results_each=result_dirs[i],
                use_spherical=config.use_spherical,
                check_finish=config.check_finished,
            )
        elif config.optimal_type == 2:
            cal_cfs_dynamic_single_point_oop(
                path_green=config.path_green_dynamic,
                source_array=source_array,
                obs_array_single_point=obs_plane[i, :3],
                tectonic_stress_type=config.tectonic_stress_type,
                tectonic_stress=config.tectonic_stress,
                srate_stf=1 / config.sampling_interval_stf,
                mu_f=config.mu_f,
                B_pore=config.B_pore,
                static_stress=static_stress,
                max_slowness=config.max_slowness,
                green_info=green_info,
                path_results_each=result_dirs[i],
                use_spherical=config.use_spherical,
                check_finish=config.check_finished,
            )
    read_stress_results_fix_depth(
        config=config,
        obs_plane=obs_plane,
        obs_depth=obs_depth,
    )
    e = datetime.datetime.now()
    print("run time:", e - s)


def read_stress_results_fix_depth(config: CfsConfig, obs_plane, obs_depth):
    print("Outputting results for depth %f km to csv files" % obs_depth)
    path_results_each = os.path.join(config.path_output, "grn_d", "results_each")
    path_output_results = config.path_output_results_dynamic
    os.makedirs(path_output_results, exist_ok=True)

    if config.optimal_type == 0:
        file_info = [[item, "_%s.npy" % item, 1] for item in result_name_list]
        file_info[0][2] = 3
        file_info[1][2] = 3
        file_info = file_info + [["cfs", "_cfs.npy", 1]]
    elif config.optimal_type == 1:
        file_info = [[item, "_os_%s.npy" % item, 1] for item in result_name_list]
        file_info[0][2] = 3
        file_info[1][2] = 3
        file_info = file_info + [["cfs", "_os_cfs.npy", 1], ["rake", "_os_rake.npy", 1]]
    elif config.optimal_type == 2:
        file_info1 = [
            [item + "1", "_oop_%s1.npy" % item, 1] for item in result_name_list
        ]
        file_info2 = [
            [item + "2", "_oop_%s2.npy" % item, 1] for item in result_name_list
        ]
        file_info1[0][2] = 3
        file_info1[1][2] = 3
        file_info2[0][2] = 3
        file_info2[1][2] = 3
        file_info = file_info1 + file_info2 + [["cfs", "_oop_cfs.npy", 1]]
    else:
        raise ValueError("optimal_type must be 0/1/2")
    file_info = [["stress_ned", "_stress_ned.npy", 6]] + file_info
    data = {
        key: np.zeros((len(obs_plane) * col_num, config.sampling_num))
        for key, _, col_num in file_info
    }
    for i, directory in enumerate(_receiver_result_dirs(path_results_each, obs_plane)):
        fname = _receiver_name(obs_plane[i])
        for key, suffix, col_num in file_info:
            arr = np.load(os.path.join(directory, fname + suffix))
            data[key][i * col_num : (i + 1) * col_num] = arr.T

    for key, arr in data.items():
        if config.optimal_type == 0:
            out_name = "%s_dynamic_dep_%.2f.csv" % (key, obs_depth)
        elif config.optimal_type == 1:
            out_name = "%s_dynamic_dep_%.2f.csv" % (key + "_os", obs_depth)
        elif config.optimal_type == 2:
            out_name = "%s_dynamic_dep_%.2f.csv" % (key + "_oop", obs_depth)
        else:
            raise ValueError("optimal_type must be 0/1/2")
        pd.DataFrame(arr).to_csv(
            os.path.join(path_output_results, out_name), header=False, index=False
        )


def run_all_dynamic(config: CfsConfig):
    create_dynamic_lib(config)
    if config.processes_num == 1:
        compute_dynamic_cfs_sequential(config)
    else:
        compute_dynamic_cfs_parallel(config)
    if not config.fixed_obs_depth_enabled():
        print("fixed_obs_depth <= 0, skip computing dynamic dCFS at fixed depth.")
    elif config.processes_num == 1:
        compute_dynamic_cfs_fix_depth_sequential(config)
    else:
        compute_dynamic_cfs_fix_depth_parallel(config)


if __name__ == "__main__":
    pass
