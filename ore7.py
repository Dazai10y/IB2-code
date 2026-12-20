#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Int-Ball2 ステレオ視差による障害物回避＋ゴール到達ノード（ore7：UserNodeStatus int8対策版）

流れ:
  start(id=1) → -90度旋回（左カメラを正面/進行方向へ） → ゴールAへ前進しつつステレオ監視
  → 途中に障害物を検知したら、カメラに見えている空き方向へ 0.15m の余裕を持って迂回し、ゴールAへ到達する

■ 3つの使い方（~preset）
    turn_only : 実際に旋回だけして終わる                        （dry_run=False, 旋回あり, 移動・回避なし）
    observe   : ゴールは送らず、距離と物体位置・回避判定をログに出す（dry_run=True,  旋回なし, 移動・回避あり）
    run       : 旋回してから、ゴールAへの移動と障害物回避を実行する（dry_run=False, 旋回あり, 移動・回避あり）

■ ゴール地点Aの指定（rosparam で後から入力）
    rosparam set /stereo_avoidance_node/goal_x 2.0
    rosparam set /stereo_avoidance_node/goal_y 0.0
    rosparam set /stereo_avoidance_node/goal_z 0.0
"""

import math
import threading
import time

import numpy as np
import cv2
import rospy
import tf
import message_filters
from tf.transformations import (
    quaternion_matrix,
    quaternion_from_euler,
    quaternion_multiply,
    quaternion_conjugate,
    euler_from_quaternion,
)

from std_srvs.srv import Trigger
from platform_msgs.msg import (
    UserNodeStatus,
    UserLogic,
)
from platform_msgs.srv import (
    StopProcessingUserNode,
    StopProcessingUserNodeResponse,
)
from sensor_msgs.msg import (
    Image,
    CameraInfo,
)
from std_msgs.msg import Time
from ib2_msgs.msg import CtlCommandActionGoal, CtlStatusType
from visualization_msgs.msg import Marker, MarkerArray


def _quat_normalize(q):
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def _quat_angle_deg(q_a, q_b):
    """2つのクォータニオン間の最短回転角 [deg]"""
    qa = _quat_normalize(q_a)
    qb = _quat_normalize(q_b)
    rel = quaternion_multiply(quaternion_conjugate(qa), qb)
    w = min(1.0, abs(float(rel[3])))
    return math.degrees(2.0 * math.acos(w))


class StereoObstacleDetector:
    """
    左右ステレオ画像から視差を計算し、障害物の距離・位置・空き方向を求める。
    """

    MIN_VALID_PIXELS = 20
    SEG_JUMP_DISP = 2.5
    MIN_OBJ_FRAC = 0.002
    MAX_OBSTACLES = 8
    WALL_EXTENT = 1.2
    ZONE_MIN_VALID = 0.5

    def __init__(self, tf_listener, target_frame="body", min_depth=0.2, max_depth=2.5,
                 scale=0.5, min_valid_ratio=0.02, min_interval=0.2, debug_pub=None,
                 marker_pub=None, world_frame="dock_body", detect_obstacles=True):
        self.tf_listener = tf_listener
        self.target_frame = target_frame
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.scale = float(scale)
        self.min_valid_ratio = min_valid_ratio
        self.min_interval = min_interval
        self.debug_pub = debug_pub
        self.marker_pub = marker_pub
        self.world_frame = world_frame
        self.detect_obstacles = bool(detect_obstacles)

        self.lock = threading.Lock()
        self.latest_result = None
        self._last_proc = 0.0

        self.params_ready = False
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.baseline = None
        self.ref_is_right = False

        window_size = 5
        self.num_disp = 64 if self.scale <= 0.5 else 128
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disp,
            blockSize=window_size,
            P1=8 * 1 * window_size ** 2,
            P2=32 * 1 * window_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def _ros_image_to_gray(self, msg):
        ch = max(1, msg.step // msg.width)
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, ch))
        if ch == 1:
            return np.ascontiguousarray(img[:, :, 0])
        if msg.encoding == "rgb8":
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if msg.encoding == "bgr8":
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if msg.encoding == "rgba8":
            return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        if msg.encoding == "bgra8":
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        return np.ascontiguousarray(img[:, :, 0])

    def update_camera_params(self, left_info, right_info):
        if self.params_ready:
            return True

        fx = left_info.P[0]
        if fx <= 0:
            rospy.logwarn_throttle(5.0, "camera_info の焦点距離が不正です")
            return False

        l_frame = left_info.header.frame_id.lstrip('/')
        r_frame = right_info.header.frame_id.lstrip('/')
        try:
            self.tf_listener.waitForTransform(l_frame, r_frame, rospy.Time(0), rospy.Duration(1.0))
            trans, rot = self.tf_listener.lookupTransform(l_frame, r_frame, rospy.Time(0))
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"Baseline TF failed ({l_frame} -> {r_frame}): {e}")
            return False

        tx_opt = -trans[1]
        ty_opt = -trans[2]
        tz_opt = trans[0]

        baseline = abs(tx_opt)
        if baseline < 1e-3:
            rospy.logwarn_throttle(5.0, f"左右カメラが横に並んでいません: trans={trans}")
            return False
        if abs(ty_opt) > 0.005 or abs(tz_opt) > 0.005:
            rospy.logwarn(f"左右カメラの位置が横方向以外にもずれています: trans={trans}")
        angle = 2.0 * math.acos(min(1.0, abs(rot[3])))
        if angle > 0.01:
            rospy.logwarn(f"左右カメラの向きが平行ではありません({math.degrees(angle):.2f} deg)。整流が必要です")

        self.fx = fx
        self.fy = left_info.P[5]
        self.cx = left_info.P[2]
        self.cy = left_info.P[6]
        self.baseline = baseline
        self.ref_is_right = (tx_opt < 0)
        self.params_ready = True

        rospy.loginfo(
            f"stereo params: fx={self.fx:.1f} baseline(TF)={self.baseline:.3f}m "
            f"ref={'right' if self.ref_is_right else 'left'}"
        )
        return True

    def _store(self, **kw):
        kw["rx_time"] = rospy.Time.now()
        with self.lock:
            self.latest_result = kw

    def _boxes(self, h, w):
        u0 = min(self.num_disp, w - 3)
        cols = w - u0
        c1, c2 = u0 + cols // 3, u0 + 2 * cols // 3
        r1, r2 = h // 3, 2 * h // 3
        return {
            "center": (slice(r1, r2), slice(c1, c2)),
            "left": (slice(r1, r2), slice(u0, c1)),
            "right": (slice(r1, r2), slice(c2, w)),
            "up": (slice(0, r1), slice(c1, c2)),
            "down": (slice(r2, h), slice(c1, c2)),
        }

    def _zone_info(self, depth, valid_mask):
        h, w = depth.shape
        boxes = self._boxes(h, w)
        center_valid = 0.0
        zones = {}
        for name, (rs, cs) in boxes.items():
            vm = valid_mask[rs, cs]
            frac = float(np.count_nonzero(vm)) / max(1, vm.size)
            if name == "center":
                center_valid = frac
            elif frac < self.ZONE_MIN_VALID:
                zones[name] = 0.0
            else:
                zones[name] = float(np.percentile(depth[rs, cs][vm], 10))
        return center_valid, zones

    def _publish_debug(self, ref_msg, depth, valid_mask, center_valid, zones, min_dist, obstacles=None):
        pub = self.debug_pub
        if pub is None or pub.get_num_connections() == 0:
            return
        span = max(1e-6, self.max_depth - self.min_depth)
        norm = np.clip((depth - self.min_depth) / span, 0.0, 1.0)
        val = ((1.0 - norm) * 255.0).astype(np.uint8)
        vis = cv2.applyColorMap(val, cv2.COLORMAP_JET)
        vis[~valid_mask] = 0
        h, w = depth.shape
        for name, (rs, cs) in self._boxes(h, w).items():
            cv2.rectangle(vis, (cs.start, rs.start), (cs.stop - 1, rs.stop - 1), (255, 255, 255), 1)
        for o in (obstacles or []):
            bx, by, bw, bh = o["bbox_px"]
            color = (0, 255, 0) if o["kind"] == "object" else (255, 0, 255)
            cv2.rectangle(vis, (bx, by), (bx + bw - 1, by + bh - 1), color, 2)
            cv2.putText(vis, f"#{o['id']} {o['nearest']:.2f}m", (bx + 3, by + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        txt = f"min {min_dist:.2f}m center_valid {center_valid:.2f}" if min_dist is not None else "unknown"
        cv2.putText(vis, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        out = Image()
        out.header = ref_msg.header
        out.height, out.width = vis.shape[0], vis.shape[1]
        out.encoding = "bgr8"
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = np.ascontiguousarray(vis).tobytes()
        pub.publish(out)

    def _extract_obstacles(self, depth, disparity, valid_mask, in_range, fx_s, fy_s, cx_s, cy_s,
                           cam_frame, rot_body, trans_body):
        if not self.detect_obstacles:
            return []
        try:
            self.tf_listener.waitForTransform(self.world_frame, cam_frame, rospy.Time(0), rospy.Duration(0.2))
            t_w, q_w = self.tf_listener.lookupTransform(self.world_frame, cam_frame, rospy.Time(0))
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"TF error ({cam_frame} -> {self.world_frame}): {e}")
            return []
        rot_w = quaternion_matrix(q_w)[:3, :3]
        h, w = depth.shape

        disp_s = cv2.medianBlur(np.where(valid_mask, disparity, 0.0).astype(np.float32), 5)
        edge = np.zeros((h, w), dtype=bool)
        both_x = valid_mask[:, 1:] & valid_mask[:, :-1]
        jump_x = both_x & (np.abs(disp_s[:, 1:] - disp_s[:, :-1]) > self.SEG_JUMP_DISP)
        both_y = valid_mask[1:, :] & valid_mask[:-1, :]
        jump_y = both_y & (np.abs(disp_s[1:, :] - disp_s[:-1, :]) > self.SEG_JUMP_DISP)
        edge[:, 1:] |= jump_x
        edge[:, :-1] |= jump_x
        edge[1:, :] |= jump_y
        edge[:-1, :] |= jump_y

        seg = (in_range & ~edge).astype(np.uint8)
        seg = cv2.morphologyEx(seg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(seg, connectivity=4)

        min_area = max(30, int(self.MIN_OBJ_FRAC * h * w))
        u0 = min(self.num_disp, w - 3)
        obstacles = []
        for i in range(1, n):
            bx, by, bw, bh, area = [int(v) for v in stats[i]]
            if area < min_area:
                continue
            vs, us = np.nonzero(labels == i)
            step = max(1, len(us) // 3000)
            vs, us = vs[::step], us[::step]
            z = depth[vs, us]
            x_cam = (us - cx_s) * z / fx_s
            y_cam = (vs - cy_s) * z / fy_s
            pts = np.vstack((z, -x_cam, -y_cam)).T
            pts_body = (rot_body @ pts.T).T + np.array(trans_body)
            pts_world = (rot_w @ pts.T).T + np.array(t_w)

            d_body = np.linalg.norm(pts_body, axis=1)
            order = np.argsort(d_body)
            k = order[int(len(order) * 0.05)]
            lo = np.percentile(pts_world, 5, axis=0)
            hi = np.percentile(pts_world, 95, axis=0)
            size = hi - lo

            touches = (int(bx <= u0 + 1) + int(bx + bw >= w - 1) + int(by <= 1) + int(by + bh >= h - 1))
            wall_like = touches >= 2 or float(np.max(size)) > self.WALL_EXTENT

            obstacles.append({
                "kind": "wall-like" if wall_like else "object",
                "nearest": float(d_body[k]),
                "near_point_world": pts_world[k],
                "center_world": np.median(pts_world, axis=0),
                "center_body": np.median(pts_body, axis=0),
                "size": size,
                "depth": float(np.median(z)),
                "area_px": area,
                "bbox_px": (bx, by, bw, bh),
            })

        obstacles.sort(key=lambda o: o["nearest"])
        obstacles = obstacles[:self.MAX_OBSTACLES]
        for idx, o in enumerate(obstacles):
            o["id"] = idx
        return obstacles

    def _publish_markers(self, obstacles):
        pub = self.marker_pub
        if pub is None:
            return
        arr = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self.world_frame
        clear.header.stamp = rospy.Time(0)
        clear.ns = "obstacle"
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for o in obstacles:
            c = o["center_world"]
            sz = np.maximum(o["size"], 0.05)
            is_obj = (o["kind"] == "object")
            cube = Marker()
            cube.header.frame_id = self.world_frame
            cube.header.stamp = rospy.Time(0)
            cube.ns, cube.id = "obstacle", o["id"]
            cube.type, cube.action = Marker.CUBE, Marker.ADD
            cube.pose.position.x, cube.pose.position.y, cube.pose.position.z = float(c[0]), float(c[1]), float(c[2])
            cube.pose.orientation.w = 1.0
            cube.scale.x, cube.scale.y, cube.scale.z = float(sz[0]), float(sz[1]), float(sz[2])
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = (
                (0.1, 0.9, 0.2, 0.55) if is_obj else (0.8, 0.2, 0.8, 0.25))
            cube.lifetime = rospy.Duration(1.0)
            arr.markers.append(cube)

            txt = Marker()
            txt.header.frame_id = self.world_frame
            txt.header.stamp = rospy.Time(0)
            txt.ns, txt.id = "obstacle_text", o["id"]
            txt.type, txt.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            txt.pose.position.x, txt.pose.position.y = float(c[0]), float(c[1])
            txt.pose.position.z = float(c[2] + sz[2] / 2.0 + 0.1)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.08
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            txt.text = f"#{o['id']} {o['kind']} {o['nearest']:.2f}m"
            txt.lifetime = rospy.Duration(1.0)
            arr.markers.append(txt)
        pub.publish(arr)

    def stereo_callback(self, left_msg, right_msg, left_info, right_info):
        now = time.monotonic()
        if now - self._last_proc < self.min_interval:
            return
        if not self.update_camera_params(left_info, right_info):
            return
        self._last_proc = now

        gray_l = self._ros_image_to_gray(left_msg)
        gray_r = self._ros_image_to_gray(right_msg)
        if self.ref_is_right:
            gray_ref, gray_oth, ref_msg = gray_r, gray_l, right_msg
        else:
            gray_ref, gray_oth, ref_msg = gray_l, gray_r, left_msg

        s = self.scale
        if s != 1.0:
            gray_ref = cv2.resize(gray_ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            gray_oth = cv2.resize(gray_oth, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        fx_s, fy_s = self.fx * s, self.fy * s
        cx_s, cy_s = self.cx * s, self.cy * s

        disparity = self.stereo.compute(gray_ref, gray_oth).astype(np.float32) / 16.0
        valid_mask = (disparity > 1.0)
        valid_ratio = float(np.count_nonzero(valid_mask)) / valid_mask.size

        if valid_ratio < self.min_valid_ratio:
            self._store(valid=False, min_dist=None, valid_ratio=valid_ratio,
                        center_valid=0.0, zones={k: 0.0 for k in ("left", "right", "up", "down")},
                        zone_dirs=None, cam_forward_body=None, obstacles=[])
            self._publish_debug(ref_msg, np.zeros_like(disparity), valid_mask, 0.0, {}, None)
            self._publish_markers([])
            return

        depth = np.zeros_like(disparity)
        depth[valid_mask] = (fx_s * self.baseline) / disparity[valid_mask]
        center_valid, zones = self._zone_info(depth, valid_mask)

        cam_frame = ref_msg.header.frame_id.lstrip('/')
        try:
            self.tf_listener.waitForTransform(self.target_frame, cam_frame, rospy.Time(0), rospy.Duration(0.2))
            trans, rot = self.tf_listener.lookupTransform(self.target_frame, cam_frame, rospy.Time(0))
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"TF transform error ({cam_frame} -> {self.target_frame}): {e}")
            return
        rot_mat = quaternion_matrix(rot)[:3, :3]

        cam_forward_body = rot_mat[:, 0]
        zone_dirs = {
            "left": rot_mat[:, 1],
            "right": -rot_mat[:, 1],
            "up": rot_mat[:, 2],
            "down": -rot_mat[:, 2],
        }

        in_range = valid_mask & (depth >= self.min_depth) & (depth <= self.max_depth)
        v_idx, u_idx = np.where(in_range)

        if len(u_idx) < self.MIN_VALID_PIXELS:
            self._store(valid=True, min_dist=float("inf"), valid_ratio=valid_ratio,
                        center_valid=center_valid, zones=zones, zone_dirs=zone_dirs,
                        cam_forward_body=cam_forward_body, obstacles=[])
            self._publish_debug(ref_msg, depth, valid_mask, center_valid, zones, float("inf"))
            self._publish_markers([])
            return

        u_sub = u_idx[::4]
        v_sub = v_idx[::4]
        z_cam = depth[v_sub, u_sub]
        x_cam = (u_sub - cx_s) * z_cam / fx_s
        y_cam = (v_sub - cy_s) * z_cam / fy_s

        pts_cam = np.vstack((z_cam, -x_cam, -y_cam)).T
        pts_body = (rot_mat @ pts_cam.T).T + np.array(trans)

        dists = np.linalg.norm(pts_body, axis=1)
        min_dist = float(np.percentile(dists, 5))

        obstacles = self._extract_obstacles(depth, disparity, valid_mask, in_range, fx_s, fy_s, cx_s, cy_s,
                                            cam_frame, rot_mat, trans)
        if obstacles:
            summary = "; ".join(
                f"#{o['id']} {o['kind']} near={o['nearest']:.2f}m "
                f"center=({o['center_world'][0]:.2f},{o['center_world'][1]:.2f},{o['center_world'][2]:.2f})"
                for o in obstacles[:3])
            rospy.loginfo_throttle(2.0, f"obstacles[{len(obstacles)}] in {self.world_frame}: {summary}")

        self._store(valid=True, min_dist=min_dist, valid_ratio=valid_ratio,
                    center_valid=center_valid, zones=zones, zone_dirs=zone_dirs,
                    cam_forward_body=cam_forward_body, obstacles=obstacles)
        self._publish_debug(ref_msg, depth, valid_mask, center_valid, zones, min_dist, obstacles)
        self._publish_markers(obstacles)

    def get_latest_obstacle(self):
        with self.lock:
            return self.latest_result


class UserTemplate:

    MAX_MSG_SIZE = 800
    STALE_SEC = 1.0
    PRESETS = {
        'turn_only': dict(dry_run=False, turn_before_avoid=True,  run_avoidance=False),
        'observe':   dict(dry_run=True,  turn_before_avoid=False, run_avoidance=True),
        'run':       dict(dry_run=False, turn_before_avoid=True,  run_avoidance=True),
    }

    def __init__(self):
        rospy.init_node('stereo_avoidance_node')

        self.__current_logic = None
        self.__logic_in_progress = False
        self.__rate = rospy.Rate(2)
        self.__stop_requested = False
        self.__thread = None
        self.__avoid_count = 0
        self.__last_hold = None
        self.__load_params()
        self.__status = self.__idle_status("IDLE")

        self.__status_publisher = rospy.Publisher('/ib2_user/status', UserNodeStatus, queue_size=1)
        self.__complete_publisher = rospy.Publisher('/ib2_user/complete', Time, queue_size=1)
        self.__goal_publisher = rospy.Publisher('/ctl/command/goal', CtlCommandActionGoal, queue_size=10)
        self.__debug_publisher = rospy.Publisher('/stereo_debug/disparity', Image, queue_size=1)
        self.__marker_publisher = rospy.Publisher('/stereo_debug/obstacles', MarkerArray, queue_size=1)

        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        self.__tf_listener = tf.TransformListener()
        self.__detector = StereoObstacleDetector(
            self.__tf_listener, target_frame="body",
            min_depth=float(rospy.get_param('~min_depth', 0.2)),
            max_depth=float(rospy.get_param('~max_depth', 2.5)),
            scale=rospy.get_param('~scale', 0.5), debug_pub=self.__debug_publisher,
            marker_pub=self.__marker_publisher, world_frame=self.__goal_frame,
            detect_obstacles=bool(rospy.get_param('~detect_obstacles', True)))

        rospy.logwarn(f"stereo_avoidance_node STARTED (node={rospy.get_name()}): {self.__status}")

    # ------------------------------------------------------------------
    # 制御システムの有効化サービス呼び出し
    # ------------------------------------------------------------------
    def __enable_ctl_system(self):
        services_to_try = ['/ctl/ctl_on', '/ctl/nav_on', '/ctl/on']
        for srv_name in services_to_try:
            try:
                rospy.wait_for_service(srv_name, timeout=1.0)
                ctl_on_srv = rospy.ServiceProxy(srv_name, Trigger)
                resp = ctl_on_srv()
                rospy.loginfo(f"Successfully called {srv_name}: {resp.message}")
                return True
            except (rospy.ROSException, rospy.ServiceException):
                continue
        rospy.logwarn("Could not call CTL ON service directly. Proceeding anyway, but ensure GSE is in CTL/NAV mode.")
        return False

    # ------------------------------------------------------------------
    # 設定・状態（__status に入れる文字列は int8[800] のため ASCII のみ使用）
    # ------------------------------------------------------------------
    def __idle_status(self, prefix="IDLE"):
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        return (f"{prefix}: node started ({mode}, goal=({self.__goal_x:.2f},{self.__goal_y:.2f},{self.__goal_z:.2f})) "
                f"- waiting for /ib2_user/start")

    def __param(self, name, default):
        preset = str(rospy.get_param('~preset', ''))
        if preset in self.PRESETS and name in self.PRESETS[preset]:
            return self.PRESETS[preset][name]
        return rospy.get_param('~' + name, default)

    def __load_params(self):
        self.__preset = str(rospy.get_param('~preset', ''))
        if self.__preset and self.__preset not in self.PRESETS:
            rospy.logwarn(f"preset='{self.__preset}' は不正です（turn_only / observe / run）。無視します")
            self.__preset = ''
        self.__dry_run = bool(self.__param('dry_run', True))
        self.__turn_before_avoid = bool(self.__param('turn_before_avoid', True))
        self.__run_avoidance = bool(self.__param('run_avoidance', True))

        # ゴール地点Aの座標（rosparam set /stereo_avoidance_node/goal_x 等で後から設定）
        self.__goal_x = float(rospy.get_param('~goal_x', 1.5))
        self.__goal_y = float(rospy.get_param('~goal_y', 0.0))
        self.__goal_z = float(rospy.get_param('~goal_z', 0.0))
        self.__face_goal = bool(rospy.get_param('~face_goal', True))

        # 認識誤差を考慮した回避余裕（0.15m = 15cm）
        self.__safety_margin = float(rospy.get_param('~safety_margin', 0.15))
        self.__body_radius = float(rospy.get_param('~body_radius', 0.15))
        self.__safe_dist = float(rospy.get_param('~safe_dist', 0.45))
        self.__avoid_step = float(rospy.get_param('~avoid_step', 0.25))
        self.__forward_step = float(rospy.get_param('~forward_step', 0.35))
        self.__min_clear = float(rospy.get_param('~min_clear', 0.85))
        self.__min_center_valid = float(rospy.get_param('~min_center_valid', 0.5))

        self.__hold_resend_sec = float(rospy.get_param('~hold_resend_sec', 5.0))
        self.__stall_sec = float(rospy.get_param('~stall_sec', 8.0))
        self.__max_avoid_count = int(rospy.get_param('~max_avoid_count', 8))
        self.__turn_yaw_deg = float(rospy.get_param('~turn_yaw_deg', -90.0))
        self.__turn_wait_sec = float(rospy.get_param('~turn_wait_sec', 30.0))
        self.__turn_tol_deg = float(rospy.get_param('~turn_tol_deg', 8.0))
        self.__run_time_sec = float(rospy.get_param('~run_time_sec', 180.0))
        self.__goal_frame = str(rospy.get_param('~goal_frame', 'dock_body'))
        self.__goal_header_frame = str(rospy.get_param('~goal_header_frame', 'iss_body'))
        self.__arrive_tol = float(rospy.get_param('~arrive_tol', 0.15))
        self.__move_timeout = float(rospy.get_param('~move_timeout', 40.0))
        self.__goal_repeat = max(1, int(rospy.get_param('~goal_repeat', 5)))

    def __wait(self, seconds):
        end = rospy.Time.now() + rospy.Duration(seconds)
        while not self.__stop_requested and not rospy.is_shutdown() and rospy.Time.now() < end:
            rospy.sleep(0.1)

    # ------------------------------------------------------------------
    # 位置取得・ゴール送信
    # ------------------------------------------------------------------
    def __get_current_pose(self):
        try:
            self.__tf_listener.waitForTransform(self.__goal_frame, "body", rospy.Time(0), rospy.Duration(1.0))
            trans, rot = self.__tf_listener.lookupTransform(self.__goal_frame, "body", rospy.Time(0))
            rpy = euler_from_quaternion(rot)
            return {
                "x": trans[0], "y": trans[1], "z": trans[2],
                "roll": math.degrees(rpy[0]),
                "pitch": math.degrees(rpy[1]),
                "yaw": math.degrees(rpy[2]),
                "rot_quat": _quat_normalize(rot),
            }
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"Failed to get TF transform ({self.__goal_frame} -> body): {e}")
            return None

    def __publish_goal_quat(self, x, y, z, quat, tag_prefix="wp"):
        q = _quat_normalize(quat)
        now = rospy.Time.now()

        msg = CtlCommandActionGoal()
        msg.header.stamp = now
        msg.header.frame_id = self.__goal_header_frame
        msg.goal_id.stamp = now
        msg.goal_id.id = f"{tag_prefix}_{now.to_nsec()}"

        def set_target_fields(target_obj):
            target_obj.header.stamp = now
            target_obj.header.frame_id = self.__goal_header_frame
            target_obj.pose.position.x = float(x)
            target_obj.pose.position.y = float(y)
            target_obj.pose.position.z = float(z)
            target_obj.pose.orientation.x = float(q[0])
            target_obj.pose.orientation.y = float(q[1])
            target_obj.pose.orientation.z = float(q[2])
            target_obj.pose.orientation.w = float(q[3])

        mode_abs = CtlStatusType.MOVE_TO_ABSOLUTE_TARGET
        if hasattr(msg.goal, 'goal'):
            if hasattr(msg.goal.goal, 'target'):
                set_target_fields(msg.goal.goal.target)
            if hasattr(msg.goal.goal, 'type'):
                msg.goal.goal.type.type = mode_abs

        for attr in ['cmd', 'ctl_cmd']:
            if hasattr(msg.goal, attr):
                cmd_obj = getattr(msg.goal, attr)
                if hasattr(cmd_obj, 'target'):
                    set_target_fields(cmd_obj.target)
                if hasattr(cmd_obj, 'type'):
                    cmd_obj.type.type = mode_abs

        if hasattr(msg.goal, 'target'):
            set_target_fields(msg.goal.target)
        if hasattr(msg.goal, 'type'):
            msg.goal.type.type = mode_abs

        yaw_deg = math.degrees(euler_from_quaternion(q)[2])
        if self.__dry_run:
            rospy.loginfo(
                f"[DRY-RUN] skip publish goal({tag_prefix}): pos=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw_deg:.1f}deg")
            return False

        if self.__goal_publisher.get_num_connections() == 0:
            rospy.logwarn("/ctl/command/goal を購読しているノードがありません")

        rospy.loginfo(
            f"Sending Goal({tag_prefix}): pos=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw_deg:.1f}deg "
            f"(header={self.__goal_header_frame}, x{self.__goal_repeat})")
        for _ in range(self.__goal_repeat):
            self.__goal_publisher.publish(msg)
            rospy.sleep(0.1)
        return True

    def __hold_here(self, pose, reason, force=False):
        now = rospy.Time.now()
        tag = "DRY-RUN " if self.__dry_run else ""
        if (not force and self.__last_hold is not None
                and (now - self.__last_hold).to_sec() < self.__hold_resend_sec):
            self.__status = f"{tag}HOLD: {reason}"
            return
        self.__last_hold = now
        self.__status = f"{tag}HOLD: {reason}"
        rospy.logwarn(self.__status)
        self.__publish_goal_quat(pose["x"], pose["y"], pose["z"], pose["rot_quat"], tag_prefix="hold")

    # ------------------------------------------------------------------
    # 旋回（左カメラを進行方向へ向ける）
    # ------------------------------------------------------------------
    def __turn_to_yaw(self, target_yaw_deg, label="TURN"):
        pose = None
        for _ in range(10):
            if self.__stop_requested or rospy.is_shutdown():
                return
            pose = self.__get_current_pose()
            if pose is not None:
                break
            rospy.sleep(0.5)
        if pose is None:
            raise RuntimeError(f"{label} aborted: TF {self.__goal_frame}->body not available")

        target_quat = _quat_normalize(quaternion_from_euler(0.0, 0.0, math.radians(target_yaw_deg)))
        tag = "DRY-RUN " if self.__dry_run else ""
        self.__status = f"{tag}{label}: cur_yaw={pose['yaw']:.1f}deg -> target_yaw={target_yaw_deg:.1f}deg"
        rospy.logwarn(self.__status)

        sent = self.__publish_goal_quat(pose["x"], pose["y"], pose["z"], target_quat, tag_prefix="turn")
        if not sent:
            return

        deadline = rospy.Time.now() + rospy.Duration(self.__turn_wait_sec)
        rate = rospy.Rate(5)
        reached = False
        while not self.__stop_requested and not rospy.is_shutdown() and rospy.Time.now() < deadline:
            cur = self.__get_current_pose()
            if cur is not None:
                err_deg = _quat_angle_deg(cur["rot_quat"], target_quat)
                self.__status = f"{label}: err={err_deg:.1f}deg (tol={self.__turn_tol_deg:.1f}deg)"
                if err_deg <= self.__turn_tol_deg:
                    reached = True
                    break
            rate.sleep()

        if reached:
            rospy.logwarn(f"{label} complete")
            self.__wait(1.5)
        else:
            rospy.logwarn(f"{label} wait ended without reaching target; continuing")

    def __compute_camera_facing_yaw(self, pose):
        """現在地からゴールAへ向かうベクトルに対して、左カメラ（body +Y）を正面に向けるヨー角を計算"""
        dx = self.__goal_x - pose["x"]
        dy = self.__goal_y - pose["y"]
        if math.hypot(dx, dy) < 0.05:
            return self.__turn_yaw_deg
        yaw_rad = math.atan2(dy, dx) - math.pi / 2.0
        return math.degrees(yaw_rad)

    # ------------------------------------------------------------------
    # 経路上の障害物判定（認識誤差 0.15m の余裕込み）
    # ------------------------------------------------------------------
    def __is_path_blocked(self, obs, pose, target_pos):
        """戻り値の reason は __status に直接入るため ASCII のみ使用"""
        effective_safe_dist = self.__safe_dist + self.__safety_margin
        min_dist = obs["min_dist"]
        if min_dist < effective_safe_dist:
            return True, f"Front too close {min_dist:.2f}m < {effective_safe_dist:.2f}m (margin+{self.__safety_margin:.2f}m)"

        cur_p = np.array([pose["x"], pose["y"], pose["z"]], dtype=np.float64)
        seg = target_pos - cur_p
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-4:
            return False, ""
        seg_dir = seg / seg_len

        clearance_radius = self.__body_radius + self.__safety_margin
        for o in (obs.get("obstacles") or []):
            obj_center = np.asarray(o["center_world"], dtype=np.float64)
            obj_half = np.asarray(o["size"], dtype=np.float64) * 0.5
            obj_radius = float(np.linalg.norm(obj_half))

            rel = obj_center - cur_p
            proj = float(np.dot(rel, seg_dir))
            if -clearance_radius <= proj <= seg_len + clearance_radius:
                closest_on_seg = cur_p + np.clip(proj, 0.0, seg_len) * seg_dir
                dist_to_path = float(np.linalg.norm(obj_center - closest_on_seg))
                if dist_to_path < (obj_radius + clearance_radius):
                    return True, (
                        f"Path blocked by {o['kind']}#{o['id']} "
                        f"(dist={dist_to_path:.2f}m < req={obj_radius + clearance_radius:.2f}m)"
                    )

        return False, ""

    # ------------------------------------------------------------------
    # カメラ視野内の空き方向への回避移動
    # ------------------------------------------------------------------
    def __execute_visible_avoidance(self, obs, pose):
        if self.__avoid_count >= self.__max_avoid_count:
            rospy.logwarn("回避回数上限に達したため安全停止します")
            return False

        zones = obs.get("zones") or {}
        zone_dirs = obs.get("zone_dirs")
        if not zones or zone_dirs is None:
            return False

        best_dir_name = max(zones, key=zones.get)
        best_free_dist = zones[best_dir_name]
        required_clear = self.__min_clear + self.__safety_margin

        if best_free_dist < required_clear:
            rospy.logwarn_throttle(
                2.0,
                f"カメラ視野内に十分な空きがありません（最大 {best_dir_name}={best_free_dist:.2f}m < {required_clear:.2f}m）"
            )
            return False

        vec_body = np.asarray(zone_dirs[best_dir_name], dtype=np.float64)
        rot_mat = quaternion_matrix(pose["rot_quat"])[:3, :3]
        move_dist = self.__avoid_step + self.__safety_margin
        vec_world = rot_mat @ (vec_body * move_dist)

        avoid_x = pose["x"] + float(vec_world[0])
        avoid_y = pose["y"] + float(vec_world[1])
        avoid_z = pose["z"] + float(vec_world[2])

        tag = "DRY-RUN " if self.__dry_run else ""
        self.__status = (
            f"{tag}AVOIDING toward [{best_dir_name}] (free={best_free_dist:.2f}m) "
            f"step={move_dist:.2f}m (margin={self.__safety_margin:.2f}m) "
            f"-> ({avoid_x:.2f}, {avoid_y:.2f}, {avoid_z:.2f})"
        )
        rospy.logwarn(self.__status)

        sent = self.__publish_goal_quat(avoid_x, avoid_y, avoid_z, pose["rot_quat"], tag_prefix="avoid")
        if not sent:
            self.__wait(2.0)
            return True

        self.__avoid_count += 1
        res = self.__move_and_watch(avoid_x, avoid_y, avoid_z, pose["rot_quat"], check_obstacle=False)
        if res == 'stalled':
            cur = self.__get_current_pose()
            if cur is not None:
                self.__hold_here(cur, "Stalled while avoiding (contact prevention)", force=True)
            self.__avoid_count = self.__max_avoid_count
            return False

        self.__wait(1.0)
        return True

    # ------------------------------------------------------------------
    # 移動監視
    # ------------------------------------------------------------------
    def __move_and_watch(self, tx, ty, tz, target_quat, check_obstacle=True):
        deadline = rospy.Time.now() + rospy.Duration(self.__move_timeout)
        rate = rospy.Rate(5)
        best_d = None
        last_improve = rospy.Time.now()
        step_target = np.array([tx, ty, tz], dtype=np.float64)

        while not self.__stop_requested and not rospy.is_shutdown():
            now = rospy.Time.now()
            cur = self.__get_current_pose()
            if cur is None:
                rate.sleep()
                continue

            d = math.sqrt((tx - cur["x"]) ** 2 + (ty - cur["y"]) ** 2 + (tz - cur["z"]) ** 2)
            if d <= self.__arrive_tol:
                return 'reached'

            if check_obstacle:
                obs = self.__detector.get_latest_obstacle()
                if obs is not None:
                    age = (now - obs["rx_time"]).to_sec()
                    if age > self.STALE_SEC or not obs["valid"] or obs["center_valid"] < self.__min_center_valid:
                        self.__hold_here(cur, "Parallax unclear while moving -> hold", force=True)
                        return 'obstacle'
                    blocked, reason = self.__is_path_blocked(obs, cur, step_target)
                    if blocked:
                        rospy.logwarn(f"移動中に障害物検知 → 即時停止して回避へ: {reason}")
                        self.__hold_here(cur, reason, force=True)
                        return 'obstacle'

            self.__status = f"MOVING to ({tx:.2f},{ty:.2f},{tz:.2f}) rem={d:.2f}m"

            if best_d is None or d < best_d - 0.02:
                best_d, last_improve = d, now
            elif (now - last_improve).to_sec() > self.__stall_sec:
                rospy.logwarn(f"移動停滞 ({self.__stall_sec:.0f}s): 停止します")
                return 'stalled'

            if now > deadline:
                rospy.logwarn("サブゴール移動タイムアウト")
                return 'timeout'
            rate.sleep()

        return 'stopped'

    # ------------------------------------------------------------------
    # メイン処理：旋回 → ゴールAへの移動＆障害物回避ループ
    # ------------------------------------------------------------------
    def __process_stereo_avoidance(self):
        self.__load_params()
        self.__avoid_count = 0
        self.__last_hold = None
        if not self.__dry_run:
            self.__enable_ctl_system()

        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        self.__status = f"STARTED: ({mode}, goal=({self.__goal_x:.2f},{self.__goal_y:.2f},{self.__goal_z:.2f}))"
        rospy.logwarn(
            f"start: preset={self.__preset or '-'} dry_run={self.__dry_run} "
            f"goal=({self.__goal_x:.2f}, {self.__goal_y:.2f}, {self.__goal_z:.2f}) "
            f"safety_margin={self.__safety_margin:.2f}m"
        )

        # 1) 開始時の旋回（turn_only / run）
        if self.__turn_before_avoid and not self.__stop_requested:
            init_pose = self.__get_current_pose()
            if self.__face_goal and self.__run_avoidance and init_pose is not None:
                yaw_deg = self.__compute_camera_facing_yaw(init_pose)
            else:
                yaw_deg = self.__turn_yaw_deg
            self.__turn_to_yaw(yaw_deg, label="TURN(LEFT_CAM_TO_FRONT)")

        if self.__stop_requested:
            return
        if not self.__run_avoidance:
            self.__status = "TURN ONLY: finished (run_avoidance=false)"
            rospy.logwarn(self.__status)
            return

        # 2) ステレオカメラ購読開始
        sub_l_img = message_filters.Subscriber('/camera_left/image_raw', Image)
        sub_r_img = message_filters.Subscriber('/camera_right/image_raw', Image)
        sub_l_info = message_filters.Subscriber('/camera_left/camera_info', CameraInfo)
        sub_r_info = message_filters.Subscriber('/camera_right/camera_info', CameraInfo)
        subs = [sub_l_img, sub_r_img, sub_l_info, sub_r_info]

        sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.1)
        sync.registerCallback(self.__detector.stereo_callback)

        try:
            self.__navigate_to_goal_with_avoidance()
        finally:
            for s in subs:
                s.sub.unregister()

    def __navigate_to_goal_with_avoidance(self):
        start_time = rospy.Time.now()
        run_time = rospy.Duration(self.__run_time_sec)
        loop_rate = rospy.Rate(5)
        goal_pos = np.array([self.__goal_x, self.__goal_y, self.__goal_z], dtype=np.float64)

        while (not self.__stop_requested and not rospy.is_shutdown()
               and rospy.Time.now() - start_time < run_time):
            self.__dry_run = bool(self.__param('dry_run', True))

            obs = self.__detector.get_latest_obstacle()
            pose = self.__get_current_pose()
            if obs is None or pose is None:
                self.__status = "Waiting for stereo images / TF..."
                loop_rate.sleep()
                continue

            # ゴール地点Aへの到達判定
            cur_pos = np.array([pose["x"], pose["y"], pose["z"]], dtype=np.float64)
            dist_to_goal = float(np.linalg.norm(goal_pos - cur_pos))
            if dist_to_goal <= self.__arrive_tol:
                self.__status = f"GOAL REACHED: ({self.__goal_x:.2f}, {self.__goal_y:.2f}, {self.__goal_z:.2f})"
                rospy.logwarn(self.__status)
                self.__hold_here(pose, "Reached Goal A", force=True)
                return

            # ステレオ画像の鮮度・有効性チェック
            age = (rospy.Time.now() - obs["rx_time"]).to_sec()
            if age > self.STALE_SEC or not obs["valid"] or obs["center_valid"] < self.__min_center_valid:
                self.__hold_here(
                    pose,
                    f"Parallax unknown (valid={obs['valid_ratio']:.2f}, center={obs['center_valid']:.2f}) -> hold"
                )
                loop_rate.sleep()
                continue

            # ゴールAへ向かう次の前進ステップ目標を算出
            step_len = min(self.__forward_step, dist_to_goal)
            step_target = cur_pos + ((goal_pos - cur_pos) / dist_to_goal) * step_len

            # 左カメラを常にゴールAの方向へ向けた姿勢を作る
            if self.__face_goal:
                yaw_deg = self.__compute_camera_facing_yaw(pose)
                nav_quat = _quat_normalize(quaternion_from_euler(0.0, 0.0, math.radians(yaw_deg)))
            else:
                nav_quat = pose["rot_quat"]

            # 1) 経路上の障害物チェック（認識誤差 0.15m の余裕込み）
            blocked, reason = self.__is_path_blocked(obs, pose, step_target)
            if blocked:
                rospy.logwarn(f"障害物回避を開始: {reason}")
                moved = self.__execute_visible_avoidance(obs, pose)
                if not moved:
                    self.__hold_here(pose, f"Cannot avoid (no clear space): {reason}")
                loop_rate.sleep()
                continue

            # 2) 障害物がなければ、ゴールAへ向かって1ステップ前進する
            self.__last_hold = None
            tag = "DRY-RUN " if self.__dry_run else ""
            self.__status = (
                f"{tag}FORWARD to Goal A: step->({step_target[0]:.2f},{step_target[1]:.2f},{step_target[2]:.2f}) "
                f"(rem={dist_to_goal:.2f}m, min_obs={obs['min_dist']:.2f}m)"
            )
            rospy.loginfo(self.__status)

            sent = self.__publish_goal_quat(
                step_target[0], step_target[1], step_target[2], nav_quat, tag_prefix="fwd"
            )
            if not sent:
                loop_rate.sleep()
                continue

            move_res = self.__move_and_watch(
                step_target[0], step_target[1], step_target[2], nav_quat, check_obstacle=True
            )
            if move_res == 'stalled':
                cur = self.__get_current_pose()
                if cur is not None:
                    self.__hold_here(cur, "Stalled while moving forward (contact prevention)", force=True)
                return

            loop_rate.sleep()

    # ------------------------------------------------------------------
    # 実行管理（start / stop / complete）
    # ------------------------------------------------------------------
    def __process_complete(self):
        self.__status = 'process_complete'
        rospy.loginfo('Finish processing and notifying platform...')
        complete_msg = Time()
        complete_msg.data = rospy.Time.now()
        for _ in range(5):
            self.__complete_publisher.publish(complete_msg)
            rospy.sleep(0.1)
        self.__status = self.__idle_status("IDLE(done)")

    def __process_execution(self, process_list):
        try:
            for process in process_list:
                if self.__stop_requested:
                    break
                rospy.loginfo('Call {}'.format(process.__name__))
                process()
        except rospy.ROSInterruptException:
            rospy.loginfo("interrupted by ROS shutdown")
        except Exception as e:
            rospy.logerr(f"logic failed: {e}")
            self.__status = f"ERROR: {e}"
        finally:
            self.__logic_in_progress = False
            self.__current_logic = None

    def __callback_start(self, msg):
        rospy.loginfo('start {}'.format(msg))
        if self.__logic_in_progress:
            rospy.logwarn(f"start IGNORED: already running ({self.__current_logic}). "
                          f"先に rosservice call /ib2_user/stop を実行してください")
            self.__status = 'Another logic is running: {}'.format(self.__current_logic)
            return

        if msg.id != 1:
            self.__status = 'Unimplemented logic: {}'.format(msg)
            rospy.logwarn(self.__status)
            return

        self.__load_params()
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        self.__status = f"STARTED: logic id=1 ({mode}, frame={self.__goal_frame})"
        rospy.logwarn(self.__status)

        self.__logic_in_progress = True
        self.__current_logic = msg
        process_list = [
            self.__process_stereo_avoidance,
            self.__process_complete,
        ]
        self.__thread = threading.Thread(target=self.__process_execution, args=[process_list])
        self.__thread.start()

    def __stop_processing(self, request):
        self.__stop_requested = True
        if self.__thread:
            self.__thread.join()
            self.__thread = None
        self.__logic_in_progress = False
        self.__load_params()
        self.__status = self.__idle_status("IDLE(stopped)")
        self.__current_logic = None
        self.__stop_requested = False
        return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.SUCCESS)

    def run(self):
        try:
            while not rospy.is_shutdown():
                # UserNodeStatus.msg は int8[800] (-128〜127) のため ASCII に変換して範囲外エラーを防ぐ
                safe_str = self.__status.encode('ascii', errors='replace').decode('ascii')
                msg = list(safe_str.encode('ascii')[:UserTemplate.MAX_MSG_SIZE])
                if len(msg) < UserTemplate.MAX_MSG_SIZE:
                    msg.extend([0] * (UserTemplate.MAX_MSG_SIZE - len(msg)))
                self.__status_publisher.publish(UserNodeStatus(
                    stamp=rospy.Time.now(),
                    msg=msg
                ))
                self.__rate.sleep()
        except rospy.ROSInterruptException:
            pass


if __name__ == '__main__':
    UserTemplate().run()
