#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Int-Ball2 ステレオ視差による側面障害物回避ユーザーノード（改良版）

流れ:  start(id=1) → -90度旋回（左カメラを正面へ） → ステレオで距離を測り、近ければ退避

パラメータ（~ は /stereo_avoidance_node/ 。start のたびに読み直す）:
  ~dry_run            True       : Trueの間は /ctl/command/goal を送らない（ログのみ）
  ~turn_before_avoid  True       : 開始時に旋回する
  ~turn_yaw_deg       -90.0      : 旋回後の向き [deg]。goal_frame 基準の「絶対角度」（何度startしても同じ向き）
  ~turn_wait_sec      30.0       : 旋回完了待ちの最大時間 [s]（シミュレータ時間）
  ~turn_tol_deg       8.0        : 旋回完了とみなす角度誤差 [deg]
  ~run_avoidance      True       : Falseなら旋回だけして終わる（旋回の単体確認用）
  ~run_time_sec       120.0      : 回避監視を続ける時間 [s]
  ~goal_frame         dock_body  : 現在位置を取る座標系 ＝ ゴールの座標値の基準
  ~goal_header_frame  iss_body   : ゴールメッセージに書くラベル（成功実績のある値）
  ~safe_dist          1.2        : 回避を発動する距離 [m]（bodyの原点から）
  ~avoid_step         0.5        : 1回の回避で動く距離 [m]
  ~arrive_tol         0.15       : 到着とみなす距離誤差 [m]
  ~move_timeout       40.0       : 到着待ちの最大時間 [s]
  ~max_avoid_count    5          : 1回の実行で送る回避ゴールの上限（暴走防止）
  ~goal_repeat        5          : ゴールの送信回数（同じ内容を繰り返す）
  ~scale              0.5        : ステレオ計算の画像縮小率（起動時に読む）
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
    左右ステレオ画像から視差を計算し、機体基準(body)での最短距離と
    回避方向を算出するモジュール。

    ・基線長と「どちらのカメラを基準画像にするか」はTFから自動で決める
    ・視差が取れないとき（無地の壁など）は「不明(valid=False)」として返す
    ・回避方向は「カメラの視線方向の逆」に固定する
    """

    MIN_VALID_PIXELS = 20

    def __init__(self, tf_listener, target_frame="body", min_depth=0.4, max_depth=2.5,
                 scale=0.5, min_valid_ratio=0.02, min_interval=0.2):
        self.tf_listener = tf_listener
        self.target_frame = target_frame
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.scale = float(scale)
        self.min_valid_ratio = min_valid_ratio
        self.min_interval = min_interval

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
        num_disp = 64 if self.scale <= 0.5 else 128
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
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
        """cv_bridgeを使わずNumPyでグレースケール配列へ変換"""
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
        """焦点距離はcamera_infoから、基線長と左右の並びはTFから決める。成功でTrue"""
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

        # camera linkの軸(X前,Y左,Z上) → 光学座標系(X右,Y下,Z前)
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
        # 「右」カメラが物理的に左にある場合は、右画像を基準にする
        self.ref_is_right = (tx_opt < 0)
        self.params_ready = True

        rospy.loginfo(
            f"stereo params: fx={self.fx:.1f} baseline(TF)={self.baseline:.3f}m "
            f"baseline(P[3])={abs(right_info.P[3]) / fx:.3f}m "
            f"ref={'right' if self.ref_is_right else 'left'}"
        )
        return True

    def _store(self, **kw):
        kw["rx_time"] = rospy.Time.now()   # 受信時刻（古い結果の判定用）
        with self.lock:
            self.latest_result = kw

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

        # 視差がほとんど取れない（無地の壁など）→「不明」。「障害物なし」とは区別する
        if valid_ratio < self.min_valid_ratio:
            self._store(valid=False, min_dist=None, avoid_vec_body=np.zeros(3), valid_ratio=valid_ratio)
            return

        depth = np.zeros_like(disparity)
        depth[valid_mask] = (fx_s * self.baseline) / disparity[valid_mask]
        in_range = valid_mask & (depth >= self.min_depth) & (depth <= self.max_depth)
        v_idx, u_idx = np.where(in_range)

        # 視差は取れているが、範囲内に障害物がない → 障害物なし
        if len(u_idx) < self.MIN_VALID_PIXELS:
            self._store(valid=True, min_dist=float("inf"), avoid_vec_body=np.zeros(3), valid_ratio=valid_ratio)
            return

        u_sub = u_idx[::4]
        v_sub = v_idx[::4]
        z_cam = depth[v_sub, u_sub]
        x_cam = (u_sub - cx_s) * z_cam / fx_s
        y_cam = (v_sub - cy_s) * z_cam / fy_s

        # 光学座標(Z前,X右,Y下) → cameraX_link(X前,Y左,Z上)
        pts_cam = np.vstack((z_cam, -x_cam, -y_cam)).T

        cam_frame = ref_msg.header.frame_id.lstrip('/')
        try:
            self.tf_listener.waitForTransform(self.target_frame, cam_frame, rospy.Time(0), rospy.Duration(0.2))
            trans, rot = self.tf_listener.lookupTransform(self.target_frame, cam_frame, rospy.Time(0))
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"TF transform error ({cam_frame} -> {self.target_frame}): {e}")
            return
        rot_mat = quaternion_matrix(rot)[:3, :3]
        pts_body = (rot_mat @ pts_cam.T).T + np.array(trans)

        dists = np.linalg.norm(pts_body, axis=1)
        min_dist = float(np.percentile(dists, 5))

        # 回避方向：カメラの視線方向(link X軸)の逆に固定
        avoid_dir_body = -rot_mat[:, 0]

        rospy.loginfo_throttle(
            2.0, f"stereo: valid={valid_ratio:.2f} min_dist={min_dist:.2f}m pts={len(u_idx)}")
        self._store(valid=True, min_dist=min_dist, avoid_vec_body=avoid_dir_body, valid_ratio=valid_ratio)

    def get_latest_obstacle(self):
        with self.lock:
            return self.latest_result


class UserTemplate:

    MAX_MSG_SIZE = 800
    STALE_SEC = 1.0   # これより古いステレオ結果は「不明」として扱う

    def __init__(self):
        rospy.init_node('stereo_avoidance_node')

        self.__current_logic = None
        self.__logic_in_progress = False
        self.__rate = rospy.Rate(2)
        self.__stop_requested = False
        self.__thread = None
        self.__avoid_count = 0
        self.__load_params()
        self.__status = self.__idle_status("IDLE")

        self.__status_publisher = rospy.Publisher('/ib2_user/status', UserNodeStatus, queue_size=1)
        self.__complete_publisher = rospy.Publisher('/ib2_user/complete', Time, queue_size=1)
        self.__goal_publisher = rospy.Publisher('/ctl/command/goal', CtlCommandActionGoal, queue_size=10)

        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        self.__tf_listener = tf.TransformListener()
        self.__detector = StereoObstacleDetector(
            self.__tf_listener, target_frame="body", min_depth=0.4, max_depth=2.5,
            scale=rospy.get_param('~scale', 0.5))

        rospy.logwarn(f"stereo_avoidance_node STARTED (node={rospy.get_name()}): {self.__status}")

    # ------------------------------------------------------------------
    # 設定・状態
    # ------------------------------------------------------------------
    def __idle_status(self, prefix="IDLE"):
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        return f"{prefix}: node started ({mode}, frame={self.__goal_frame}) - waiting for /ib2_user/start"

    def __load_params(self):
        self.__dry_run = bool(rospy.get_param('~dry_run', True))
        self.__turn_before_avoid = bool(rospy.get_param('~turn_before_avoid', True))
        self.__turn_yaw_deg = float(rospy.get_param('~turn_yaw_deg', -90.0))
        self.__turn_wait_sec = float(rospy.get_param('~turn_wait_sec', 30.0))
        self.__turn_tol_deg = float(rospy.get_param('~turn_tol_deg', 8.0))
        self.__run_avoidance = bool(rospy.get_param('~run_avoidance', True))
        self.__run_time_sec = float(rospy.get_param('~run_time_sec', 120.0))
        self.__goal_frame = str(rospy.get_param('~goal_frame', 'dock_body'))
        self.__goal_header_frame = str(rospy.get_param('~goal_header_frame', 'iss_body'))
        self.__safe_dist = float(rospy.get_param('~safe_dist', 1.2))
        self.__avoid_step = float(rospy.get_param('~avoid_step', 0.5))
        self.__arrive_tol = float(rospy.get_param('~arrive_tol', 0.15))
        self.__move_timeout = float(rospy.get_param('~move_timeout', 40.0))
        self.__max_avoid_count = int(rospy.get_param('~max_avoid_count', 5))
        self.__goal_repeat = max(1, int(rospy.get_param('~goal_repeat', 5)))

    def __wait(self, seconds):
        """停止要求に反応できる待機"""
        end = rospy.Time.now() + rospy.Duration(seconds)
        while not self.__stop_requested and not rospy.is_shutdown() and rospy.Time.now() < end:
            rospy.sleep(0.1)

    # ------------------------------------------------------------------
    # 位置の取得・ゴールの送信
    # ------------------------------------------------------------------
    def __get_current_pose(self):
        """goal_frame 基準の現在位置・姿勢を取得"""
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
        """絶対位置移動ゴールを送信。実際に送ったらTrue、dry-runならFalse"""
        q = _quat_normalize(quat)
        now = rospy.Time.now()

        msg = CtlCommandActionGoal()
        msg.header.stamp = now
        msg.header.frame_id = self.__goal_header_frame
        msg.goal_id.stamp = now
        msg.goal_id.id = f"{tag_prefix}_{now.to_nsec()}"

        t = msg.goal.target          # CtlCommand.action: goal.target (PoseStamped)
        t.header.stamp = now
        t.header.frame_id = self.__goal_header_frame
        t.pose.position.x = float(x)
        t.pose.position.y = float(y)
        t.pose.position.z = float(z)
        t.pose.orientation.x = float(q[0])
        t.pose.orientation.y = float(q[1])
        t.pose.orientation.z = float(q[2])
        t.pose.orientation.w = float(q[3])

        msg.goal.type.type = CtlStatusType.MOVE_TO_ABSOLUTE_TARGET   # = 40

        yaw_deg = math.degrees(euler_from_quaternion(q)[2])
        if self.__dry_run:
            rospy.loginfo(
                f"[DRY-RUN] skip publish goal: pos=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw_deg:.1f}deg "
                f"(header={self.__goal_header_frame})")
            return False

        if self.__goal_publisher.get_num_connections() == 0:
            rospy.logwarn("/ctl/command/goal を購読しているノードがありません（制御ノードが動いているか確認）")

        rospy.loginfo(
            f"Sending Goal: pos=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw_deg:.1f}deg "
            f"(header={self.__goal_header_frame}, x{self.__goal_repeat})")
        for _ in range(self.__goal_repeat):
            self.__goal_publisher.publish(msg)
            rospy.sleep(0.1)
        return True

    def __wait_until_reached(self, tx, ty, tz):
        """目標位置の近く（arrive_tol以内）に着くまで待つ。着いたらTrue、タイムアウト/停止でFalse"""
        deadline = rospy.Time.now() + rospy.Duration(self.__move_timeout)
        rate = rospy.Rate(5)
        while not self.__stop_requested and not rospy.is_shutdown():
            cur = self.__get_current_pose()
            if cur is not None:
                d = math.sqrt((tx - cur["x"]) ** 2 + (ty - cur["y"]) ** 2 + (tz - cur["z"]) ** 2)
                self.__status = f"MOVING dist_to_goal={d:.2f}m"
                if d <= self.__arrive_tol:
                    rospy.loginfo(f"Reached goal: {d:.3f}m")
                    return True
            if rospy.Time.now() > deadline:
                rospy.logwarn("Move timeout; continuing")
                return False
            rate.sleep()
        return False

    # ------------------------------------------------------------------
    # 旋回
    # ------------------------------------------------------------------
    def __turn_to_left_camera(self):
        """今の位置のまま、向きだけ ~turn_yaw_deg（絶対角度）にする"""
        pose = None
        for _ in range(10):
            if self.__stop_requested or rospy.is_shutdown():
                return
            pose = self.__get_current_pose()
            if pose is not None:
                break
            rospy.sleep(0.5)
        if pose is None:
            raise RuntimeError(f"TURN aborted: TF {self.__goal_frame}->body not available")

        # roll=pitch=0、yaw だけ指定（成功実績のあるコードと同じ指定の仕方）
        target_quat = _quat_normalize(quaternion_from_euler(0.0, 0.0, math.radians(self.__turn_yaw_deg)))

        tag = "DRY-RUN " if self.__dry_run else ""
        self.__status = (f"{tag}TURNING cur_yaw={pose['yaw']:.1f}deg -> target_yaw={self.__turn_yaw_deg:.1f}deg")
        rospy.logwarn(self.__status)

        sent = self.__publish_goal_quat(pose["x"], pose["y"], pose["z"], target_quat, tag_prefix="turn")
        if not sent:
            return

        # 角度誤差が tol 以内になるまで待つ（最大 turn_wait_sec）
        deadline = rospy.Time.now() + rospy.Duration(self.__turn_wait_sec)
        rate = rospy.Rate(5)
        reached = False
        while not self.__stop_requested and not rospy.is_shutdown() and rospy.Time.now() < deadline:
            cur = self.__get_current_pose()
            if cur is not None:
                err_deg = _quat_angle_deg(cur["rot_quat"], target_quat)
                self.__status = f"TURNING err={err_deg:.1f}deg (tol={self.__turn_tol_deg:.1f}deg)"
                if err_deg <= self.__turn_tol_deg:
                    reached = True
                    break
            rate.sleep()

        if reached:
            rospy.logwarn("TURN complete")
            self.__wait(2.0)   # 回転が落ち着くのを待つ
        else:
            rospy.logwarn("TURN wait ended without reaching target; continuing")

    # ------------------------------------------------------------------
    # 回避
    # ------------------------------------------------------------------
    def __process_stereo_avoidance(self):
        self.__load_params()
        self.__avoid_count = 0
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        self.__status = f"STARTED: avoidance running ({mode}, frame={self.__goal_frame})"
        rospy.logwarn(
            f"avoidance start: node={rospy.get_name()} dry_run={self.__dry_run} "
            f"pose_frame={self.__goal_frame} header_frame={self.__goal_header_frame} "
            f"turn={self.__turn_before_avoid}({self.__turn_yaw_deg}deg) run_avoidance={self.__run_avoidance} "
            f"safe_dist={self.__safe_dist} avoid_step={self.__avoid_step} max_avoid_count={self.__max_avoid_count}"
        )

        if self.__turn_before_avoid and not self.__stop_requested:
            self.__turn_to_left_camera()

        if self.__stop_requested:
            return
        if not self.__run_avoidance:
            self.__status = "TURN ONLY: finished (run_avoidance=false)"
            rospy.logwarn(self.__status)
            return

        sub_l_img = message_filters.Subscriber('/camera_left/image_raw', Image)
        sub_r_img = message_filters.Subscriber('/camera_right/image_raw', Image)
        sub_l_info = message_filters.Subscriber('/camera_left/camera_info', CameraInfo)
        sub_r_info = message_filters.Subscriber('/camera_right/camera_info', CameraInfo)
        subs = [sub_l_img, sub_r_img, sub_l_info, sub_r_info]

        sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.1)
        sync.registerCallback(self.__detector.stereo_callback)

        try:
            self.__avoidance_loop()
        finally:
            # 例外で終わっても購読を解除する（残ると start のたびに計算が重なる）
            for s in subs:
                s.sub.unregister()

    def __avoidance_loop(self):
        start_time = rospy.Time.now()
        run_time = rospy.Duration(self.__run_time_sec)
        loop_rate = rospy.Rate(5)
        limit_logged = False

        while (not self.__stop_requested and not rospy.is_shutdown()
               and rospy.Time.now() - start_time < run_time):
            # dry_run だけは実行中も読み直す（rosparam set で切り替えられる）
            self.__dry_run = bool(rospy.get_param('~dry_run', True))

            obs = self.__detector.get_latest_obstacle()
            pose = self.__get_current_pose()

            if obs is None or pose is None:
                self.__status = "Waiting for stereo images / TF..."
                loop_rate.sleep()
                continue

            age = (rospy.Time.now() - obs["rx_time"]).to_sec()
            if age > self.STALE_SEC:
                self.__status = f"UNKNOWN: stereo result is old ({age:.1f}s) -> hold"
                loop_rate.sleep()
                continue
            if not obs["valid"]:
                self.__status = f"UNKNOWN: no depth (valid={obs['valid_ratio']:.2f}) -> hold"
                loop_rate.sleep()
                continue

            min_dist = obs["min_dist"]
            if min_dist >= self.__safe_dist:
                self.__status = f"CLEAR. min_dist:{min_dist:.2f}m"
                loop_rate.sleep()
                continue

            # --- ここから回避 ---
            if self.__avoid_count >= self.__max_avoid_count:
                self.__status = f"LIMIT: avoid goals reached {self.__max_avoid_count} -> hold"
                if not limit_logged:
                    rospy.logwarn(self.__status)
                    limit_logged = True
                loop_rate.sleep()
                continue

            rot_mat = quaternion_matrix(pose["rot_quat"])[:3, :3]
            vec = rot_mat @ (obs["avoid_vec_body"] * self.__avoid_step)
            new_x = pose["x"] + vec[0]
            new_y = pose["y"] + vec[1]
            new_z = pose["z"] + vec[2]

            tag = "DRY-RUN " if self.__dry_run else ""
            self.__status = (f"{tag}AVOID dist:{min_dist:.2f}m -> "
                             f"goal:({new_x:.2f}, {new_y:.2f}, {new_z:.2f})")
            rospy.logwarn(self.__status)

            # 姿勢は維持したまま位置だけ退避
            sent = self.__publish_goal_quat(new_x, new_y, new_z, pose["rot_quat"], tag_prefix="avoid")
            if sent:
                self.__avoid_count += 1
                self.__wait_until_reached(new_x, new_y, new_z)   # 着くまで次のゴールを出さない
                self.__wait(2.0)                                 # 距離の測り直しを待つ
            else:
                self.__wait(3.0)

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
        except Exception as e:
            rospy.logerr(f"logic failed: {e}")
            self.__status = f"ERROR: {e}"
        finally:
            # 成功・失敗・例外のどれでも、次の start を受け付けられる状態に戻す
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

        # 状態フラグは、スレッドを始める「前」に立てる（先に終わっても取り残されない）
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
                msg = list(self.__status.encode(encoding='utf-8')[:UserTemplate.MAX_MSG_SIZE])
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
