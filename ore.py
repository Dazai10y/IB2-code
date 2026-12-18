#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Int-Ball2 ステレオ視差による側面障害物回避ユーザーノード（修正版）

安全のため、初期状態は「ログ出力のみ（ゴール送信なし）」です。
パラメータは、回避ロジックを start するたびに読み直します。

  1) まず何もせず動かし、status / ログの min_dist を実測距離と比べる
  2) ゴールの座標系の確認（シミュレータのみ）:
       rosparam set /stereo_avoidance_node/dry_run false
       rosparam set /stereo_avoidance_node/self_test true
  3) 問題なければ self_test を false に戻して運用

パラメータ（~ は /stereo_avoidance_node/）:
  ~dry_run      True   : Trueの間はゴールを送らない
  ~self_test    False  : 開始時に0.1mだけ動かし、座標系が正しいか実測する
  ~goal_frame   iss_body : ゴールの座標系（現在位置の取得も同じ座標系で行う）
  ~camera_frame cameraL_link : カメラの向き（回避方向）を決める基準フレーム
  ~safe_dist    1.2    : 回避を発動する距離 [m]（bodyの原点から）
  ~avoid_step   0.5    : 1回の回避で動く距離 [m]
  ~scale        0.5    : ステレオ計算の画像縮小率（起動時に読む）
"""

import math
import threading
import time

import numpy as np
import cv2
import rospy
import tf
import message_filters
from tf.transformations import quaternion_matrix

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


class StereoObstacleDetector:
    """
    左右ステレオ画像から視差を計算し、機体基準(body)での最短距離と
    回避方向を算出するモジュール。

    ・基線長と「どちらのカメラを基準画像にするか」はTFから自動で決める
      （camera_info の P[3] は実配置と合わないことがあるため使わない）
    ・視差が取れないとき（無地の壁など）は「不明(valid=False)」として返す
    ・回避方向は「カメラの視線方向の逆」に固定する
    """

    MIN_VALID_PIXELS = 20   # 範囲内の画素がこれ未満なら「障害物なし」とみなす

    def __init__(self, tf_listener, target_frame="body", min_depth=0.4, max_depth=2.5,
                 scale=0.5, min_valid_ratio=0.02, min_interval=0.2):
        self.tf_listener = tf_listener
        self.target_frame = target_frame
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.scale = float(scale)
        self.min_valid_ratio = min_valid_ratio   # 視差が取れた画素の割合がこれ未満なら「不明」
        self.min_interval = min_interval         # 計算間隔の下限 [s]（CPU負荷対策）

        self.lock = threading.Lock()
        self.latest_result = None
        self._last_proc = 0.0

        self.params_ready = False
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.baseline = None
        self.ref_is_right = False   # Trueなら右カメラ画像を基準画像にする

        # StereoSGBM（縮小画像で使うので 64 で足りる。縮小しない場合は 128）
        window_size = 5
        num_disp = 64 if self.scale <= 0.5 else 128   # 16の倍数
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
        # 「右」カメラが光学X方向の負側(=物理的に左)にある場合は、右画像を基準にする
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

        # 視差計算（SGBMは16倍の固定小数点を返すため16.0で割る）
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

        # 計算負荷軽減のため画素を間引き
        u_sub = u_idx[::4]
        v_sub = v_idx[::4]
        z_cam = depth[v_sub, u_sub]
        x_cam = (u_sub - cx_s) * z_cam / fx_s
        y_cam = (v_sub - cy_s) * z_cam / fy_s

        # 光学座標系(Z前,X右,Y下) → cameraX_link(X前,Y左,Z上)
        pts_cam = np.vstack((z_cam, -x_cam, -y_cam)).T

        # 基準画像のカメラのlink → body への変換
        cam_frame = ref_msg.header.frame_id.lstrip('/')
        try:
            self.tf_listener.waitForTransform(self.target_frame, cam_frame, rospy.Time(0), rospy.Duration(0.2))
            trans, rot = self.tf_listener.lookupTransform(self.target_frame, cam_frame, rospy.Time(0))
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"TF transform error ({cam_frame} -> {self.target_frame}): {e}")
            return
        rot_mat = quaternion_matrix(rot)[:3, :3]
        pts_body = (rot_mat @ pts_cam.T).T + np.array(trans)

        # 外れ値対策として、近い側5%点の距離を代表値にする（bodyの原点からの距離）
        dists = np.linalg.norm(pts_body, axis=1)
        min_dist = float(np.percentile(dists, 5))

        # 回避方向：カメラの視線方向(link X軸)の逆。壁に向かう/寄り添う誤動作を避けるため固定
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
        self.__status = ''
        self.__stop_requested = False
        self.__thread = None
        self.__load_params()

        # Publisher
        self.__status_publisher = rospy.Publisher('/ib2_user/status', UserNodeStatus, queue_size=1)
        self.__complete_publisher = rospy.Publisher('/ib2_user/complete', Time, queue_size=1)
        self.__goal_publisher = rospy.Publisher('/ctl/command/goal', CtlCommandActionGoal, queue_size=10)

        # Subscriber & Service
        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        # TF & 障害物検出器
        self.__tf_listener = tf.TransformListener()
        self.__detector = StereoObstacleDetector(
            self.__tf_listener, target_frame="body", min_depth=0.4, max_depth=2.5,
            scale=rospy.get_param('~scale', 0.5))

    def __load_params(self):
        self.__dry_run = bool(rospy.get_param('~dry_run', True))
        self.__self_test = bool(rospy.get_param('~self_test', False))
        self.__goal_frame = rospy.get_param('~goal_frame', 'iss_body')
        self.__camera_frame = rospy.get_param('~camera_frame', 'cameraL_link')
        self.__safe_dist = float(rospy.get_param('~safe_dist', 1.2))
        self.__avoid_step = float(rospy.get_param('~avoid_step', 0.5))

    def __wait(self, seconds):
        """停止要求に反応できる待機"""
        end = rospy.Time.now() + rospy.Duration(seconds)
        while not self.__stop_requested and not rospy.is_shutdown() and rospy.Time.now() < end:
            rospy.sleep(0.1)

    def __get_current_pose(self):
        """goal_frame 基準の現在位置・姿勢（四元数）を取得"""
        try:
            self.__tf_listener.waitForTransform(self.__goal_frame, "body", rospy.Time(0), rospy.Duration(1.0))
            trans, rot = self.__tf_listener.lookupTransform(self.__goal_frame, "body", rospy.Time(0))
            return {"x": trans[0], "y": trans[1], "z": trans[2], "rot_quat": rot}
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"Failed to get TF transform ({self.__goal_frame} -> body): {e}")
            return None

    def __camera_forward_in_body(self):
        """カメラの視線方向(link X軸)を body 座標系で取得"""
        try:
            self.__tf_listener.waitForTransform("body", self.__camera_frame, rospy.Time(0), rospy.Duration(1.0))
            _, rot = self.__tf_listener.lookupTransform("body", self.__camera_frame, rospy.Time(0))
            return quaternion_matrix(rot)[:3, 0]
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"Failed to get camera direction: {e}")
            return None

    def __publish_goal_abs(self, x, y, z, quat):
        """絶対位置移動ゴールを送信（CtlCommandActionGoal: goal.target / goal.type）"""
        now = rospy.Time.now()
        msg = CtlCommandActionGoal()
        msg.header.stamp = now
        msg.goal_id.stamp = now
        msg.goal_id.id = f"avoid_{now.to_nsec()}"

        t = msg.goal.target
        t.header.stamp = now
        t.header.frame_id = self.__goal_frame
        t.pose.position.x = float(x)
        t.pose.position.y = float(y)
        t.pose.position.z = float(z)
        t.pose.orientation.x = quat[0]
        t.pose.orientation.y = quat[1]
        t.pose.orientation.z = quat[2]
        t.pose.orientation.w = quat[3]

        msg.goal.type.type = CtlStatusType.MOVE_TO_ABSOLUTE_TARGET
        self.__goal_publisher.publish(msg)

    def __run_self_test(self):
        """ゴールの座標系が正しいか確認する。0.1mだけ動かして、実際に動いた距離を測る。
        シミュレータで行うこと（座標系が違うと大きく動く可能性がある）。"""
        TEST_STEP = 0.1
        pose = self.__get_current_pose()
        fwd = self.__camera_forward_in_body()
        if pose is None or fwd is None:
            rospy.logwarn("SELF-TEST skipped: TF not available")
            return

        rot_mat = quaternion_matrix(pose["rot_quat"])[:3, :3]
        start = np.array([pose["x"], pose["y"], pose["z"]])
        goal = start + rot_mat @ (-fwd * TEST_STEP)
        rospy.logwarn(f"SELF-TEST: send goal {np.round(goal, 3)} in '{self.__goal_frame}' "
                      f"(expected move {TEST_STEP} m)")
        self.__publish_goal_abs(goal[0], goal[1], goal[2], pose["rot_quat"])

        moved = 0.0
        for _ in range(60):   # 最大30秒、0.5秒ごとに確認
            self.__wait(0.5)
            if self.__stop_requested:
                return
            after = self.__get_current_pose()
            if after is None:
                continue
            moved = float(np.linalg.norm(np.array([after["x"], after["y"], after["z"]]) - start))
            if abs(moved - TEST_STEP) < 0.03:
                break
        ok = abs(moved - TEST_STEP) < 0.05
        rospy.logwarn(f"SELF-TEST {'OK' if ok else 'NG'}: moved {moved:.3f} m (expected {TEST_STEP} m)")
        if not ok:
            rospy.logwarn("SELF-TEST NG: goal_frame を変えて(dock_body/iss_body)再確認してください")

    def __process_stereo_avoidance(self):
        """
        左右カメラの同期購読を開始し、障害物が安全距離以内に近づいたら
        カメラ視線の逆方向へ avoid_step だけ退避するゴールを送信する。
        ステレオ結果が「不明」のときは何もしない。
        """
        self.__load_params()
        rospy.logwarn(f"avoidance start: dry_run={self.__dry_run} goal_frame={self.__goal_frame} "
                      f"safe_dist={self.__safe_dist} avoid_step={self.__avoid_step}")

        if self.__self_test:
            if self.__dry_run:
                rospy.logwarn("self_test は dry_run:=false のときだけ実行します")
            else:
                self.__run_self_test()

        sub_l_img = message_filters.Subscriber('/camera_left/image_raw', Image)
        sub_r_img = message_filters.Subscriber('/camera_right/image_raw', Image)
        sub_l_info = message_filters.Subscriber('/camera_left/camera_info', CameraInfo)
        sub_r_info = message_filters.Subscriber('/camera_right/camera_info', CameraInfo)

        sync = message_filters.ApproximateTimeSynchronizer(
            [sub_l_img, sub_r_img, sub_l_info, sub_r_info],
            queue_size=5,
            slop=0.1
        )
        sync.registerCallback(self.__detector.stereo_callback)

        execution_time = rospy.Duration(secs=120)
        start_time = rospy.Time.now()
        loop_rate = rospy.Rate(5)  # 5Hzで監視

        while not self.__stop_requested and (rospy.Time.now() - start_time < execution_time):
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
            avoid_vec_body = obs["avoid_vec_body"]

            if min_dist < self.__safe_dist:
                # bodyの回避ベクトルを goal_frame の向きへ変換し、現在位置から退避する
                rot_mat = quaternion_matrix(pose["rot_quat"])[:3, :3]
                vec = rot_mat @ (avoid_vec_body * self.__avoid_step)
                new_x = pose["x"] + vec[0]
                new_y = pose["y"] + vec[1]
                new_z = pose["z"] + vec[2]

                tag = "DRY-RUN " if self.__dry_run else ""
                self.__status = (f"{tag}AVOID dist:{min_dist:.2f}m -> "
                                 f"goal:({new_x:.2f}, {new_y:.2f}, {new_z:.2f})")
                rospy.logwarn(self.__status)

                if not self.__dry_run:
                    # 姿勢は維持したまま位置だけ退避
                    self.__publish_goal_abs(new_x, new_y, new_z, pose["rot_quat"])
                self.__wait(3.0)  # 連続送信による指令のバタつき防止
            else:
                self.__status = f"CLEAR. min_dist:{min_dist:.2f}m"

            loop_rate.sleep()

        sub_l_img.sub.unregister()
        sub_r_img.sub.unregister()
        sub_l_info.sub.unregister()
        sub_r_info.sub.unregister()

    def __process_complete(self):
        self.__status = 'process_complete'
        rospy.loginfo('Finish processing and notifying platform...')
        complete_msg = Time()
        complete_msg.data = rospy.Time.now()
        for _ in range(5):
            self.__complete_publisher.publish(complete_msg)
            rospy.sleep(0.1)
        self.__logic_in_progress = False
        self.__status = ''
        self.__current_logic = None

    def __process_execution(self, process_list):
        for process in process_list:
            if self.__stop_requested:
                break
            rospy.loginfo('Call {}'.format(process.__name__))
            process()

    def __callback_start(self, msg):
        rospy.loginfo('start {}'.format(msg))
        if self.__logic_in_progress:
            self.__status = 'Another logic is running: {}'.format(self.__current_logic)
            return

        if msg.id == 1:
            process_list = [
                self.__process_stereo_avoidance,
                self.__process_complete,
            ]
            self.__thread = threading.Thread(target=self.__process_execution, args=[process_list])
            self.__thread.start()
        else:
            self.__status = 'Unimplemented logic: {}'.format(msg)
            rospy.logwarn(self.__status)
            return

        self.__logic_in_progress = True
        self.__current_logic = msg

    def __stop_processing(self, request):
        self.__stop_requested = True
        if self.__thread:
            self.__thread.join()
            self.__thread = None
        self.__logic_in_progress = False
        self.__status = ''
        self.__current_logic = None
        self.__stop_requested = False
        return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.SUCCESS)

    def run(self):
        while not rospy.is_shutdown():
            msg = list(self.__status.encode(encoding='utf-8')[:UserTemplate.MAX_MSG_SIZE])
            if len(msg) < UserTemplate.MAX_MSG_SIZE:
                msg.extend([0] * (UserTemplate.MAX_MSG_SIZE - len(msg)))
            self.__status_publisher.publish(UserNodeStatus(
                stamp=rospy.Time.now(),
                msg=msg
            ))
            self.__rate.sleep()


if __name__ == '__main__':
    UserTemplate().run()
