#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Int-Ball2 ステレオ視差による側面障害物回避ユーザーノード（dock_body統一・dry_run対応）

初期状態は dry_run=True（ゴール送信なし・ログ/status確認のみ）です。
パラメータは /ib2_user/start を受けるたびに読み直します。

  ~dry_run           True       : Trueの間は /ctl/command/goal を送信しない
  ~turn_before_avoid True       : 開始時に ~turn_yaw_deg だけ旋回して左カメラを正面に向ける
  ~turn_yaw_deg      -90.0      : 旋回角度 [deg]（Z軸まわり、-90度で右旋回）
  ~turn_wait_sec     5.0        : 旋回ゴール送信後の待機時間 [s]
  ~goal_frame        dock_body  : 現在位置取得およびゴール送信の基準座標系
  ~safe_dist         1.2        : 回避を発動する距離 [m]
  ~avoid_step        0.5        : 1回の回避で移動する距離 [m]
  ~enable_ctl        False      : Trueのときのみ /ctl/* 有効化サービスを呼び出す
"""

import math
import threading
import numpy as np
import cv2
import rospy
import tf
import message_filters
from tf.transformations import (
    quaternion_from_euler,
    euler_from_quaternion,
    quaternion_matrix,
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
from std_srvs.srv import Trigger
from ib2_msgs.msg import CtlCommandActionGoal


class StereoObstacleDetector:
    """
    左右ステレオ画像とCameraInfoから視差を計算し、
    機体基準(body)での最短距離と回避ベクトルを算出するモジュール。
    """

    def __init__(self, tf_listener, target_frame="body", min_depth=0.4, max_depth=2.5):
        self.tf_listener = tf_listener
        self.target_frame = target_frame
        self.min_depth = min_depth
        self.max_depth = max_depth

        self.lock = threading.Lock()
        self.latest_result = None

        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.baseline = None

        window_size = 5
        min_disp = 0
        num_disp = 64  # 16の倍数
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=min_disp,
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
        """cv_bridgeを使わずNumPyで安全にグレースケール配列へ変換"""
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))
        if msg.encoding == "mono8" or img.shape[2] == 1:
            return np.ascontiguousarray(img[:, :, 0])
        elif msg.encoding == "rgb8":
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif msg.encoding == "bgr8":
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return np.ascontiguousarray(img[:, :, 0])

    def update_camera_params(self, left_info, right_info):
        """CameraInfoの投影行列Pから焦点距離と基線長を取得"""
        if self.fx is not None:
            return
        self.fx = left_info.P[0]
        self.fy = left_info.P[5]
        self.cx = left_info.P[2]
        self.cy = left_info.P[6]

        if self.fx > 0 and abs(right_info.P[3]) > 1e-6:
            self.baseline = abs(right_info.P[3]) / self.fx
        else:
            try:
                l_frame = left_info.header.frame_id.lstrip('/')
                r_frame = right_info.header.frame_id.lstrip('/')
                self.tf_listener.waitForTransform(l_frame, r_frame, rospy.Time(0), rospy.Duration(1.0))
                trans, _ = self.tf_listener.lookupTransform(l_frame, r_frame, rospy.Time(0))
                self.baseline = float(np.linalg.norm(trans))
            except Exception as e:
                rospy.logwarn_throttle(5.0, f"Baseline TF fallback failed: {e}")

    def stereo_callback(self, left_msg, right_msg, left_info, right_info):
        self.update_camera_params(left_info, right_info)
        if self.fx is None or self.baseline is None or self.baseline <= 0:
            return

        gray_l = self._ros_image_to_gray(left_msg)
        gray_r = self._ros_image_to_gray(right_msg)

        disparity = self.stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0

        valid_mask = (disparity > 1.0)
        depth = np.zeros_like(disparity)
        depth[valid_mask] = (self.fx * self.baseline) / disparity[valid_mask]

        in_range = valid_mask & (depth >= self.min_depth) & (depth <= self.max_depth)
        v_idx, u_idx = np.where(in_range)

        if len(u_idx) < 20:
            with self.lock:
                self.latest_result = {
                    "min_dist": float("inf"),
                    "avoid_vec_body": np.zeros(3),
                    "stamp": left_msg.header.stamp
                }
            return

        u_sub = u_idx[::4]
        v_sub = v_idx[::4]
        z_cam = depth[v_sub, u_sub]
        x_cam = (u_sub - self.cx) * z_cam / self.fx
        y_cam = (v_sub - self.cy) * z_cam / self.fy

        pts_cam = np.vstack((x_cam, y_cam, z_cam)).T

        cam_frame = left_msg.header.frame_id.lstrip('/')
        try:
            self.tf_listener.waitForTransform(self.target_frame, cam_frame, rospy.Time(0), rospy.Duration(0.2))
            trans, rot = self.tf_listener.lookupTransform(self.target_frame, cam_frame, rospy.Time(0))
            rot_mat = quaternion_matrix(rot)[:3, :3]
            pts_body = (rot_mat @ pts_cam.T).T + np.array(trans)
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"TF transform error ({cam_frame} -> {self.target_frame}): {e}")
            return

        dists = np.linalg.norm(pts_body, axis=1)
        min_dist = float(np.percentile(dists, 5))

        near_mask = dists <= (min_dist + 0.3)
        near_pts = pts_body[near_mask]
        centroid_body = np.mean(near_pts, axis=0)

        norm = np.linalg.norm(centroid_body)
        if norm > 1e-6:
            avoid_dir_body = -centroid_body / norm
        else:
            avoid_dir_body = np.array([-1.0, 0.0, 0.0])

        with self.lock:
            self.latest_result = {
                "min_dist": min_dist,
                "avoid_vec_body": avoid_dir_body,
                "stamp": left_msg.header.stamp
            }

    def get_latest_obstacle(self):
        with self.lock:
            return self.latest_result


class UserTemplate:

    MAX_MSG_SIZE = 800
    MODE_MOVE_ABS = 40

    def __init__(self):
        rospy.init_node('stereo_avoidance_node')

        self.__current_logic = None
        self.__logic_in_progress = False
        self.__rate = rospy.Rate(2)
        self.__stop_requested = False
        self.__thread = None
        self.__load_params()
        self.__status = self.__idle_status("IDLE")

        self.__status_publisher = rospy.Publisher('/ib2_user/status', UserNodeStatus, queue_size=1)
        self.__complete_publisher = rospy.Publisher('/ib2_user/complete', Time, queue_size=1)
        self.__goal_publisher = rospy.Publisher('/ctl/command/goal', CtlCommandActionGoal, queue_size=10)

        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        self.__tf_listener = tf.TransformListener()
        self.__detector = StereoObstacleDetector(self.__tf_listener, target_frame="body", min_depth=0.4, max_depth=2.5)

        rospy.logwarn(f"stereo_avoidance_node STARTED: {self.__status}")

    def __idle_status(self, prefix="IDLE"):
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        return f"{prefix}: node started ({mode}) - waiting for /ib2_user/start"

    def __load_params(self):
        self.__dry_run = bool(rospy.get_param('~dry_run', True))
        self.__turn_before_avoid = bool(rospy.get_param('~turn_before_avoid', True))
        self.__turn_yaw_deg = float(rospy.get_param('~turn_yaw_deg', -90.0))
        self.__turn_wait_sec = float(rospy.get_param('~turn_wait_sec', 5.0))
        self.__goal_frame = str(rospy.get_param('~goal_frame', 'dock_body'))
        self.__safe_dist = float(rospy.get_param('~safe_dist', 1.2))
        self.__avoid_step = float(rospy.get_param('~avoid_step', 0.5))
        self.__enable_ctl = bool(rospy.get_param('~enable_ctl', False))

    def __wait(self, seconds):
        end = rospy.Time.now() + rospy.Duration(seconds)
        while not self.__stop_requested and not rospy.is_shutdown() and rospy.Time.now() < end:
            rospy.sleep(0.1)

    def __enable_ctl_system(self):
        if not self.__enable_ctl:
            rospy.loginfo("enable_ctl:=false のため CTL ON サービス呼び出しをスキップします")
            return False
        for srv_name in ['/ctl/ctl_on', '/ctl/nav_on', '/ctl/on']:
            try:
                rospy.wait_for_service(srv_name, timeout=1.0)
                ctl_on_srv = rospy.ServiceProxy(srv_name, Trigger)
                resp = ctl_on_srv()
                rospy.loginfo(f"Called {srv_name}: {resp.message}")
                return True
            except (rospy.ROSException, rospy.ServiceException):
                continue
        rospy.logwarn("Could not call CTL ON service directly. Ensure GSE is in CTL/NAV mode.")
        return False

    def __get_current_pose(self):
        """goal_frame(既定 dock_body) 基準の現在位置・姿勢を取得"""
        try:
            self.__tf_listener.waitForTransform(self.__goal_frame, "body", rospy.Time(0), rospy.Duration(1.0))
            trans, rot = self.__tf_listener.lookupTransform(self.__goal_frame, "body", rospy.Time(0))
            rpy = euler_from_quaternion(rot)
            return {
                "x": trans[0], "y": trans[1], "z": trans[2],
                "roll": math.degrees(rpy[0]),
                "pitch": math.degrees(rpy[1]),
                "yaw": math.degrees(rpy[2]),
                "rot_quat": rot
            }
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"Failed to get TF transform ({self.__goal_frame} -> body): {e}")
            return None

    def __publish_goal_abs(self, target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg):
        q = quaternion_from_euler(
            math.radians(roll_deg),
            math.radians(pitch_deg),
            math.radians(yaw_deg)
        )
        msg = CtlCommandActionGoal()
        now = rospy.Time.now()

        msg.header.stamp = now
        msg.header.frame_id = self.__goal_frame
        msg.goal_id.stamp = now
        msg.goal_id.id = f"avoid_{now.to_nsec()}"

        def set_target_fields(target_obj):
            target_obj.header.stamp = now
            target_obj.header.frame_id = self.__goal_frame
            target_obj.pose.position.x = float(target_x)
            target_obj.pose.position.y = float(target_y)
            target_obj.pose.position.z = float(target_z)
            target_obj.pose.orientation.x = q[0]
            target_obj.pose.orientation.y = q[1]
            target_obj.pose.orientation.z = q[2]
            target_obj.pose.orientation.w = q[3]

        if hasattr(msg.goal, 'goal'):
            if hasattr(msg.goal.goal, 'target'):
                set_target_fields(msg.goal.goal.target)
            if hasattr(msg.goal.goal, 'type'):
                msg.goal.goal.type.type = self.MODE_MOVE_ABS

        for attr in ['cmd', 'ctl_cmd']:
            if hasattr(msg.goal, attr):
                cmd_obj = getattr(msg.goal, attr)
                if hasattr(cmd_obj, 'target'):
                    set_target_fields(cmd_obj.target)
                if hasattr(cmd_obj, 'type'):
                    cmd_obj.type.type = self.MODE_MOVE_ABS

        if hasattr(msg.goal, 'target'):
            set_target_fields(msg.goal.target)
        if hasattr(msg.goal, 'type'):
            msg.goal.type.type = self.MODE_MOVE_ABS

        if self.__dry_run:
            rospy.loginfo(
                f"[DRY-RUN] skip publish goal frame={self.__goal_frame} "
                f"pos=({target_x:.2f}, {target_y:.2f}, {target_z:.2f}) yaw={yaw_deg:.1f}deg"
            )
            return

        for _ in range(3):
            self.__goal_publisher.publish(msg)
            rospy.sleep(0.05)

    def __turn_to_left_camera(self):
        """現在位置を維持したまま、機体yawを turn_yaw_deg（既定 -90度）回転させる"""
        pose = None
        for _ in range(10):
            if self.__stop_requested or rospy.is_shutdown():
                return
            pose = self.__get_current_pose()
            if pose is not None:
                break
            rospy.sleep(0.5)

        if pose is None:
            rospy.logwarn("TURN skipped: TF not available")
            return

        target_yaw = pose["yaw"] + self.__turn_yaw_deg
        tag = "DRY-RUN " if self.__dry_run else ""
        self.__status = f"{tag}TURNING yaw:{self.__turn_yaw_deg:.1f}deg -> target_yaw:{target_yaw:.1f}deg"
        rospy.logwarn(self.__status)
        self.__publish_goal_abs(
            pose["x"], pose["y"], pose["z"],
            pose["roll"], pose["pitch"], target_yaw
        )
        self.__wait(self.__turn_wait_sec)

    def __process_stereo_avoidance(self):
        self.__load_params()
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        self.__status = f"STARTED: avoidance running ({mode}, frame={self.__goal_frame})"
        rospy.logwarn(
            f"start avoidance: dry_run={self.__dry_run} frame={self.__goal_frame} "
            f"turn_before_avoid={self.__turn_before_avoid} yaw={self.__turn_yaw_deg} "
            f"safe_dist={self.__safe_dist} avoid_step={self.__avoid_step}"
        )

        self.__enable_ctl_system()
        if self.__turn_before_avoid and not self.__stop_requested:
            self.__turn_to_left_camera()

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
        loop_rate = rospy.Rate(5)

        while not self.__stop_requested and (rospy.Time.now() - start_time < execution_time):
            obs = self.__detector.get_latest_obstacle()
            pose = self.__get_current_pose()

            if obs is None or pose is None:
                self.__status = "Waiting for stereo images / TF..."
                loop_rate.sleep()
                continue

            min_dist = obs["min_dist"]
            avoid_vec_body = obs["avoid_vec_body"]

            if min_dist < self.__safe_dist:
                rot_mat = quaternion_matrix(pose["rot_quat"])[:3, :3]
                avoid_vec_goal = rot_mat @ (avoid_vec_body * self.__avoid_step)

                new_x = pose["x"] + avoid_vec_goal[0]
                new_y = pose["y"] + avoid_vec_goal[1]
                new_z = pose["z"] + avoid_vec_goal[2]

                tag = "DRY-RUN " if self.__dry_run else ""
                self.__status = (
                    f"{tag}AVOIDING! dist:{min_dist:.2f}m -> "
                    f"goal:({new_x:.2f}, {new_y:.2f}, {new_z:.2f})"
                )
                rospy.logwarn(self.__status)

                self.__publish_goal_abs(new_x, new_y, new_z, pose["roll"], pose["pitch"], pose["yaw"])
                self.__wait(3.0)
            else:
                self.__status = f"CLEAR. min_dist:{min_dist:.2f}m vec_body:{np.round(avoid_vec_body, 2)}"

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
        self.__status = self.__idle_status("IDLE(done)")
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
            self.__load_params()
            mode = "DRY-RUN" if self.__dry_run else "LIVE"
            self.__status = f"STARTED: logic id=1 ({mode})"
            rospy.logwarn(self.__status)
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
