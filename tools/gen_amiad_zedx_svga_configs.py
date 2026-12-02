#!/usr/bin/env python3
"""Generate the OKVIS2-X configs of the AMIAD rig (4 ZED X, SVGA 960x600, + Epson IMU) for every
combination of ZED: 4 x 1 ZED, 6 x 2 ZED, 4 x 3 ZED, 1 x 4 ZED (15 configs).

Source (same calibration as Basalt, so both VIOs use identical extrinsics / intrinsics / time offsets):
    basalt_ros/config/svga/zedx_4stereo_calib_zed_real.json   T_imu_cam, intrinsics (front, rear, left, right)
    basalt_ros/launch/vio_composed_zedx_real.launch.py        PAIR_TIME_OFFSET_NS, UNCALIBRATED_TIME_OFFSET_NS
Output:
    OKVIS2-X/config/amiad_zedx_svga/okvis2_<set>.yaml, <set> = ZED in rig order joined by '_',
    e.g. okvis2_front.yaml, okvis2_rear_right.yaml, okvis2_front_rear_left_right.yaml

    camera i      : T_SC = T_imu_cam, rectified pinhole (no distortion); cam 2k / 2k+1 = left / right
                    image of the k-th ZED of the set (rig order front, rear, left, right)
    image_delay   : -(mean Kalibr timeshift of the calibrated ZEDs of the set), as Basalt's
                    cam_time_offset_ns (Kalibr/Basalt: t_imu = t_cam + offset;
                    OKVIS: t_cam_correct = t_cam - image_delay). The SVGA right ZED has no Kalibr
                    timeshift: left out of the mean; alone it uses UNCALIBRATED_TIME_OFFSET_NS (as Basalt).
    other sections: COMMON below (same tuning as amiad_nav/config/okvis2x/svga)

Run again after a new calibration:
    python3 OKVIS2-X/tools/gen_amiad_zedx_svga_configs.py [--src <colcon_ws/src>]
"""
import argparse
import ast
import itertools
import json
import os

import numpy as np

RESOLUTION = 'svga'
ARMS = ('front', 'rear', 'left', 'right')          # order of zedx_4stereo_calib_zed_real.json
SETS = [list(c) for n in range(1, len(ARMS) + 1) for c in itertools.combinations(ARMS, n)]
# Per camera set changes of COMMON (from amiad_nav/scripts/tools/gen_okvis2x_configs.py: replays of
# amiad_outdoor_clean_2 scored against FAST-LIO)
SET_OVERRIDES = {
    ('front', 'left', 'right'): {'estimator_parameters.enforce_realtime': 'false'},
}
TOPIC = '/zed_{arm}/zed_node/{side}/gray/rect/image'

COMMON = """\
camera_parameters:
    timestamp_tolerance: 0.005 # [s] stereo frame out-of-sync tolerance
    sync_cameras: {sync} # the cameras that will be synchronised
    image_delay: {delay:.9f} # [s] timestamp_camera_correct = timestamp_camera - image_delay
    online_calibration:
        do_extrinsics: false
        do_extrinsics_final_ba: false
        sigma_r: 0.01
        sigma_alpha: 0.1
        sigma_r_final_ba: 0.03
        sigma_alpha_final_ba: 0.3
    deep_stereo_indices: [0, 1]
    fov_scale: 1.0

imu_parameters:
    use: true
    a_max: 160.0 # acceleration saturation [m/s^2]
    g_max: 10.0 # gyro saturation [rad/s]
    # Kalibr (EpsonIMU/imu_epson.yaml, as in the Basalt calibration) x10
    sigma_g_c: 2.516851e-04 # gyro noise density [rad/s/sqrt(Hz)]  (Kalibr 2.5169e-05)
    sigma_a_c: 5.457397e-03 # accelerometer noise density [m/s^2/sqrt(Hz)]  (Kalibr 5.4574e-04)
    sigma_gw_c: 4.878092e-06 # gyro drift noise density [rad/s^2/sqrt(Hz)]  (Kalibr 4.8781e-07)
    sigma_aw_c: 6.113997e-04 # accelerometer drift noise density [m/s^3/sqrt(Hz)]  (Kalibr 6.1140e-05)
    sigma_bg: 0.01 # gyro bias prior [rad/s]
    sigma_ba: 0.1 # accelerometer bias prior [m/s^2]
    g: 9.81007 # Earth's acceleration due to gravity [m/s^2]
    g0: [0.0, 0.0, 0.0] # initial gyro bias [rad/s]
    a0: [0.0, 0.0, 0.0] # initial accelerometer bias [m/s^2]
    s_a: [1.0, 1.0, 1.0]
    # body = IMU (imu_link)
    T_BS:
        [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]

frontend_parameters:
    detection_threshold: 38.0
    absolute_threshold: 150.0
    matching_threshold: 60.0
    octaves: 0
    max_num_keypoints: 700 # per camera
    keyframe_overlap: 0.60
    use_cnn: false
    parallelise_detection: true
    num_matching_threads: 4

# pure VIO, like Basalt (do_loop_closures: true for VI-SLAM)
estimator_parameters:
    num_keyframes: 5
    num_loop_closure_frames: 3
    num_imu_frames: 3
    do_loop_closures: false
    do_final_ba: false
    enforce_realtime: true
    realtime_min_iterations: 3
    realtime_max_iterations: 10
    realtime_time_limit: 0.035
    realtime_num_threads: 3
    full_graph_iterations: 15
    full_graph_num_threads: 2
    p_dbow: 0.4
    drift_percentage_heuristic: 1.35

output_parameters:
    display_topview: false
    display_matches: false
    display_overhead: false
    enable_submapping: false
"""


def quat_to_rot(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def basalt_constants(launch_file, names):
    """Module-level literals of the Basalt launch (single source of the per-ZED Kalibr timeshift)."""
    with open(launch_file) as f:
        tree = ast.parse(f.read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, 'id', None) in names:
                    found[t.id] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    if missing:
        raise RuntimeError(f'{sorted(missing)} not found in {launch_file}')
    return found


def camera_block(arm, side, T, intr, res):
    R = quat_to_rot(T['qx'], T['qy'], T['qz'], T['qw'])
    t = [T['px'], T['py'], T['pz']]
    rows = [list(R[i]) + [t[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    mat = ',\n          '.join(', '.join(f'{v:12.9f}' for v in r) for r in rows)
    i = intr['intrinsics']
    return (f"     # zed_{arm} {side}: {TOPIC.format(arm=arm, side=side)} (rectified: no distortion)\n"
            f"     - {{T_SC:\n         [{mat}],\n"
            f"        image_dimension: [{res[0]}, {res[1]}],\n"
            f"        distortion_coefficients: [0.0, 0.0, 0.0, 0.0],\n"
            f"        distortion_type: radialtangential,\n"
            f"        focal_length: [{i['fx']}, {i['fy']}],\n"
            f"        principal_point: [{i['cx']}, {i['cy']}],\n"
            f"        cam_model: pinhole,\n"
            f"        camera_type: gray,\n"
            f"        slam_use: okvis}}\n")


def apply_overrides(common, overrides):
    for path, value in overrides.items():
        section, key = path.split('.')
        lines, in_section, done = common.split('\n'), False, False
        for i, line in enumerate(lines):
            if line and not line[0].isspace():
                in_section = line.split(':')[0] == section
            elif in_section and line.strip().startswith(key + ':'):
                indent = line[:len(line) - len(line.lstrip())]
                lines[i] = f'{indent}{key}: {value} # tuned for this camera set'
                done = True
                break
        if not done:
            raise RuntimeError(f'SET_OVERRIDES: no {path} in COMMON')
        common = '\n'.join(lines)
    return common


def make_config(calib, offsets, uncalibrated_offset, arms):
    v = calib['value0']
    if len(v['T_imu_cam']) != 2 * len(ARMS):
        raise RuntimeError(f'calibration has {len(v["T_imu_cam"])} cameras, expected {2 * len(ARMS)}')
    cams = []
    for arm in arms:
        for k, side in enumerate(('left', 'right')):
            idx = 2 * ARMS.index(arm) + k
            cams.append(camera_block(arm, side, v['T_imu_cam'][idx], v['intrinsics'][idx],
                                     v['resolution'][idx]))
    # same rule as Basalt make_calib(): mean of the calibrated ZEDs, else the uncalibrated default
    used = [offsets[a] for a in arms if offsets.get(a) is not None] or [uncalibrated_offset]
    offset_ns = round(sum(used) / len(used))
    delay = -offset_ns * 1e-9
    missing = [a for a in arms if offsets.get(a) is None]
    note = ''
    if missing:
        note = (f'# {", ".join(missing)} ZED: no Kalibr timeshift at {RESOLUTION} (extrinsics as in the '
                f'Basalt file, timeshift left out of image_delay)\n')
    header = (f'%YAML:1.0\n'
              f'# OKVIS2-X, AMIAD real rig: ZED X {" + ".join(arms)} ({RESOLUTION} 960x600, '
              f'{2 * len(arms)} cameras) + Epson IMU (/imu/data, frame imu_link).\n'
              f'# GENERATED by OKVIS2-X/tools/gen_amiad_zedx_svga_configs.py from\n'
              f'# basalt_ros/config/{RESOLUTION}/zedx_4stereo_calib_zed_real.json (same calibration as'
              f' Basalt): do not edit by hand.\n'
              f'# T_SC = T_imu_cam, rectified pinhole intrinsics, image_delay = -mean cam_time_offset of'
              f' the ZEDs ({offset_ns} ns).\n{note}')
    sync = '[' + ', '.join(str(i) for i in range(2 * len(arms))) + ']'
    common = apply_overrides(COMMON.format(sync=sync, delay=delay), SET_OVERRIDES.get(tuple(arms), {}))
    return header + 'cameras:\n' + ''.join(cams) + '\n' + common


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default=os.path.normpath(os.path.join(here, '..', '..')),
                    help='colcon_ws/src holding basalt_ros (default: next to OKVIS2-X)')
    ap.add_argument('--out', default=os.path.normpath(os.path.join(here, '..', 'config', 'amiad_zedx_svga')),
                    help='output folder (default: OKVIS2-X/config/amiad_zedx_svga)')
    args = ap.parse_args()
    consts = basalt_constants(
        os.path.join(args.src, 'basalt_ros', 'launch', 'vio_composed_zedx_real.launch.py'),
        ('PAIR_TIME_OFFSET_NS', 'UNCALIBRATED_TIME_OFFSET_NS'))
    with open(os.path.join(args.src, 'basalt_ros', 'config', RESOLUTION,
                           'zedx_4stereo_calib_zed_real.json')) as f:
        calib = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    for arms in SETS:
        out = os.path.join(args.out, f'okvis2_{"_".join(arms)}.yaml')
        with open(out, 'w') as f:
            f.write(make_config(calib, consts['PAIR_TIME_OFFSET_NS'][RESOLUTION],
                                consts['UNCALIBRATED_TIME_OFFSET_NS'][RESOLUTION], arms))
        print(out)


if __name__ == '__main__':
    main()
