#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Int-Ball2 ステレオ視差による側面障害物回避ユーザーノード（ore6：物体ごとの位置を出す版）

流れ:  start(id=1) → -90度旋回（左カメラを正面へ） → ステレオで距離を測り、近ければ「止まる」

■ 3つの使い方（~preset）。rosparam は前の値が残り続けるので、これ1つで切り替えるのが確実です
    turn_only : 実際に旋回だけして終わる          （dry_run=False, 旋回あり, 回避なし）
    observe   : ゴールは送らず、距離と物体の位置をログに出す（dry_run=True,  旋回なし, 回避あり）
    run       : 旋回してから、実際に回避を動かす    （dry_run=False, 旋回あり, 回避あり）
  旋回は絶対角度なので、すでに旋回済みでも、もう一度 run しても同じ向きになります。

■ 回避の考え方（ore4 からの大きな変更）
  ステレオカメラが見ているのは機体の左側(body +Y)だけ。従来の「カメラと反対へ退避」は、
  カメラに見えていない側（ドッキングステーション側）へ動く設計で、衝突しました。
  ore5 では「見えている方向にしか動かない」ことを原則にします。
    hold         : 近づいたらその場で止まる（既定・最も安全）
    toward_clear : 画像内で最も空いている方向（左右上下）へ、空きが十分あるときだけ少し動く
    retreat      : 従来の退避（見えない側へ動く。後方が空いていると分かっている場所でのみ）

パラメータ（~ は /stereo_avoidance_node/ 。start のたびに読み直す）:
  ~preset             (なし)     : まとめ設定。turn_only / observe / run のどれか。指定すると、
                                   dry_run / turn_before_avoid / run_avoidance はこの値が優先される
  ~dry_run            True       : Trueの間は /ctl/command/goal を送らない（ログのみ）
  ~avoid_mode         hold       : hold / toward_clear / retreat
  ~safe_dist          0.45       : 「近すぎる」とみなす距離 [m]（bodyの原点から）
  ~avoid_step         0.2        : 1回の移動量 [m]（toward_clear / retreat）
  ~min_clear          1.0        : toward_clear で、移動先の方向にこれ以上の空きが必要 [m]
  ~min_center_valid   0.5        : 画面中央で距離が測れた割合がこれ未満なら「不明＝危険」として止まる
  ~hold_resend_sec    5.0        : 止まる指令を出し直す間隔 [s]
  ~stall_sec          8.0        : 移動中、これだけ進まなければ「ぶつかった/動けない」とみなして止まる [s]
  ~max_avoid_count    5          : 1回の実行で送る移動ゴールの上限
  ~turn_before_avoid  True       : 開始時に旋回する
  ~turn_yaw_deg       -90.0      : 旋回後の向き [deg]（goal_frame 基準の絶対角度）
  ~turn_wait_sec      30.0       : 旋回完了待ちの最大時間 [s]
  ~turn_tol_deg       8.0        : 旋回完了とみなす角度誤差 [deg]
  ~run_avoidance      True       : Falseなら旋回だけして終わる
  ~run_time_sec       120.0      : 監視を続ける時間 [s]
  ~goal_frame         dock_body  : 現在位置を取る座標系（ゴールの座標値の基準）
  ~goal_header_frame  iss_body   : ゴールメッセージに書くラベル（成功実績のある値）
  ~arrive_tol         0.15       : 到着とみなす距離誤差 [m]
  ~move_timeout       40.0       : 到着待ちの最大時間 [s]
  ~goal_repeat        5          : ゴールの送信回数
  ~scale              0.5        : ステレオ計算の画像縮小率（起動時に読む）
  ~min_depth          0.2        : 障害物として扱う最短の奥行き [m]（カメラから。起動時に読む）。
                                   これより近い物は無視されるので、safe_dist より小さくすること
  ~max_depth          2.5        : 障害物として扱う最長の奥行き [m]（起動時に読む）
  ~detect_obstacles   True       : 物体ごとの位置・大きさを計算して配信する（起動時に読む）

距離の確認用に、/stereo_debug/disparity（色付き距離画像）を配信します。
rqt_image_view で購読したときだけ作るので、普段は負荷になりません。
  赤＝近い / 青＝遠い / 黒＝測れていない / 白枠＝判定に使う領域
  緑の枠＝物体(object) / 紫の枠＝壁のように広い面(wall-like)。枠の文字は「番号 最短距離」

■ 物体の位置（ore6 の追加）
  距離画像を「奥行きがつながった面」ごとに分け、面ごとに3次元の位置と大きさを求めます。
  物体の名前や色は使わないので、白い箱以外の物にも使えます（壁も同じ方法で見つかります）。
  /stereo_debug/obstacles（MarkerArray）を RViz で見ると、箱の位置が3Dで表示されます。
    RViz: Add → By topic → /stereo_debug/obstacles → MarkerArray ／ Fixed Frame は dock_body
  ログにも `obstacles[...]` として、番号・種類・中心位置・大きさ・最短距離を出します。
  ※ カメラに見えるのは手前の面だけなので、center は「見えている面の中心」です。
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
    左右ステレオ画像から視差を計算し、次を求める。
      ・min_dist        : bodyの原点から最も近い障害物までの距離
      ・center_valid    : 画面中央で距離が測れた画素の割合（低いと「不明」）
      ・zones           : 左/右/上/下それぞれの「空き」(m)。測れていない領域は 0
      ・zone_dirs       : 各領域へ向かう方向の単位ベクトル（body座標）
    基線長と、どちらのカメラを基準画像にするかはTFから自動で決める。
    """

    MIN_VALID_PIXELS = 20
    SEG_JUMP_DISP = 2.5      # 隣り合う画素で視差がこれ以上飛ぶ所を「奥行きの境目」とする [画素]
    MIN_OBJ_FRAC = 0.002     # 画面全体に対する、この割合より小さい面は無視する（約320画素）
    MAX_OBSTACLES = 8        # 近い順に、この数まで出す
    WALL_EXTENT = 1.2        # 大きさがこれを超える面は「壁のように広い面」とする [m]
    ZONE_MIN_VALID = 0.5     # 領域内で距離が測れた割合がこれ未満なら、その領域の空きは 0（不明＝塞がっている扱い）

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
        self.world_frame = world_frame            # 物体の位置を出す座標系（ゴールと同じ dock_body）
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

    def _boxes(self, h, w):
        """判定に使う領域（縮小画像の座標）。基準画像の左端 num_disp 列は原理的に測れないので除く"""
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
        """中央の有効率と、左右上下の「空き」を求める"""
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
                zones[name] = 0.0                      # 測れていない領域は「空いている」と見なさない
            else:
                zones[name] = float(np.percentile(depth[rs, cs][vm], 10))
        return center_valid, zones

    def _publish_debug(self, ref_msg, depth, valid_mask, center_valid, zones, min_dist, obstacles=None):
        """色付き距離画像を配信（購読者がいるときだけ）"""
        pub = self.debug_pub
        if pub is None or pub.get_num_connections() == 0:
            return
        span = max(1e-6, self.max_depth - self.min_depth)
        norm = np.clip((depth - self.min_depth) / span, 0.0, 1.0)
        val = ((1.0 - norm) * 255.0).astype(np.uint8)        # 近いほど大きい値 → 赤
        vis = cv2.applyColorMap(val, cv2.COLORMAP_JET)
        vis[~valid_mask] = 0                                  # 測れていない所は黒
        h, w = depth.shape
        for name, (rs, cs) in self._boxes(h, w).items():
            cv2.rectangle(vis, (cs.start, rs.start), (cs.stop - 1, rs.stop - 1), (255, 255, 255), 1)
        for o in (obstacles or []):
            bx, by, bw, bh = o["bbox_px"]
            color = (0, 255, 0) if o["kind"] == "object" else (255, 0, 255)     # 緑=物体 / 紫=壁のように広い面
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
        """距離画像を「奥行きがつながった面」ごとに分け、面ごとの位置・大きさを求める。

        考え方：隣り合う画素で視差が大きく飛ぶ所（＝物体の縁、奥行きの境目）を切れ目にして、
        つながった領域をひとまとまりの面とする。名前や色は見ない。
        """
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

        # 1) 奥行きの境目（視差が隣と大きく違う所。両方とも測れている画素の間だけで判定）
        #    無地の面の内側は視差がばらつくので、先に中央値フィルタで滑らかにして、細かい割れを防ぐ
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

        # 2) 境目で区切ったうえで、つながった領域に分ける（細い橋は 3x3 のオープニングで切る）
        seg = (in_range & ~edge).astype(np.uint8)
        seg = cv2.morphologyEx(seg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(seg, connectivity=4)

        min_area = max(30, int(self.MIN_OBJ_FRAC * h * w))
        u0 = min(self.num_disp, w - 3)           # 左端の num_disp 列は原理的に測れない
        obstacles = []
        for i in range(1, n):
            bx, by, bw, bh, area = [int(v) for v in stats[i]]
            if area < min_area:
                continue
            vs, us = np.nonzero(labels == i)
            step = max(1, len(us) // 3000)       # 点が多すぎるときは間引く
            vs, us = vs[::step], us[::step]
            z = depth[vs, us]
            x_cam = (us - cx_s) * z / fx_s
            y_cam = (vs - cy_s) * z / fy_s
            pts = np.vstack((z, -x_cam, -y_cam)).T                 # cameraX_link (X前,Y左,Z上)
            pts_body = (rot_body @ pts.T).T + np.array(trans_body)
            pts_world = (rot_w @ pts.T).T + np.array(t_w)

            d_body = np.linalg.norm(pts_body, axis=1)
            order = np.argsort(d_body)
            k = order[int(len(order) * 0.05)]                      # 近い側5%の点（外れ値を避ける）
            lo = np.percentile(pts_world, 5, axis=0)
            hi = np.percentile(pts_world, 95, axis=0)
            size = hi - lo

            # 画像の縁に接している数 / 大きさ から、壁のように広い面かを判定
            touches = (int(bx <= u0 + 1) + int(bx + bw >= w - 1) + int(by <= 1) + int(by + bh >= h - 1))
            wall_like = touches >= 2 or float(np.max(size)) > self.WALL_EXTENT

            obstacles.append({
                "kind": "wall-like" if wall_like else "object",
                "nearest": float(d_body[k]),                        # bodyの原点から最も近い点までの距離
                "near_point_world": pts_world[k],                   # その点の位置（world_frame 座標）
                "center_world": np.median(pts_world, axis=0),       # 見えている面の中心（world_frame 座標）
                "center_body": np.median(pts_body, axis=0),         # 同じく body 座標（機体から見た位置）
                "size": size,                                       # 見えている範囲の大きさ（world_frame の軸ごと）
                "depth": float(np.median(z)),                       # カメラからの奥行き
                "area_px": area,
                "bbox_px": (bx, by, bw, bh),
            })

        obstacles.sort(key=lambda o: o["nearest"])
        obstacles = obstacles[:self.MAX_OBSTACLES]
        for idx, o in enumerate(obstacles):
            o["id"] = idx
        return obstacles

    def _publish_markers(self, obstacles):
        """RViz 用に、物体を箱(CUBE)と文字で配信する"""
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
            cube.header.stamp = rospy.Time(0)           # 時刻0 = その時点の最新のTFで表示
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

        # 視差がほとんど取れない（無地の壁など）→「不明」。「障害物なし」とは区別する
        if valid_ratio < self.min_valid_ratio:
            self._store(valid=False, min_dist=None, avoid_vec_body=np.zeros(3), valid_ratio=valid_ratio,
                        center_valid=0.0, zones={k: 0.0 for k in ("left", "right", "up", "down")}, zone_dirs=None,
                        obstacles=[])
            self._publish_debug(ref_msg, np.zeros_like(disparity), valid_mask, 0.0, {}, None)
            self._publish_markers([])
            return

        depth = np.zeros_like(disparity)
        depth[valid_mask] = (fx_s * self.baseline) / disparity[valid_mask]
        center_valid, zones = self._zone_info(depth, valid_mask)

        in_range = valid_mask & (depth >= self.min_depth) & (depth <= self.max_depth)
        v_idx, u_idx = np.where(in_range)

        # 視差は取れているが、範囲内に障害物がない → 障害物なし
        if len(u_idx) < self.MIN_VALID_PIXELS:
            self._store(valid=True, min_dist=float("inf"), avoid_vec_body=np.zeros(3), valid_ratio=valid_ratio,
                        center_valid=center_valid, zones=zones, zone_dirs=None, obstacles=[])
            self._publish_debug(ref_msg, depth, valid_mask, center_valid, zones, float("inf"))
            self._publish_markers([])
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

        # 従来の退避方向：カメラの視線方向の逆（＝カメラに見えない側。retreat モード用）
        avoid_dir_body = -rot_mat[:, 0]
        # 各領域へ向かう方向（画像の左右上下 = cameraX_link の +Y / -Y / +Z / -Z）
        zone_dirs = {
            "left": rot_mat[:, 1], "right": -rot_mat[:, 1],
            "up": rot_mat[:, 2], "down": -rot_mat[:, 2],
        }

        # 物体ごとの位置（world_frame = dock_body 座標）
        obstacles = self._extract_obstacles(depth, disparity, valid_mask, in_range, fx_s, fy_s, cx_s, cy_s,
                                            cam_frame, rot_mat, trans)
        if obstacles:
            summary = "; ".join(
                f"#{o['id']} {o['kind']} near={o['nearest']:.2f}m "
                f"center=({o['center_world'][0]:.2f},{o['center_world'][1]:.2f},{o['center_world'][2]:.2f}) "
                f"size=({o['size'][0]:.2f},{o['size'][1]:.2f},{o['size'][2]:.2f})"
                for o in obstacles[:3])
            rospy.loginfo_throttle(2.0, f"obstacles[{len(obstacles)}] in {self.world_frame}: {summary}")

        rospy.loginfo_throttle(
            2.0,
            f"stereo: valid={valid_ratio:.2f} center={center_valid:.2f} min_dist={min_dist:.2f}m "
            f"free L/R/U/D={zones['left']:.2f}/{zones['right']:.2f}/{zones['up']:.2f}/{zones['down']:.2f}m")
        self._store(valid=True, min_dist=min_dist, avoid_vec_body=avoid_dir_body, valid_ratio=valid_ratio,
                    center_valid=center_valid, zones=zones, zone_dirs=zone_dirs, obstacles=obstacles)
        self._publish_debug(ref_msg, depth, valid_mask, center_valid, zones, min_dist, obstacles)
        self._publish_markers(obstacles)

    def get_latest_obstacle(self):
        with self.lock:
            return self.latest_result


class UserTemplate:

    MAX_MSG_SIZE = 800
    STALE_SEC = 1.0   # これより古いステレオ結果は「不明」として扱う
    PRESETS = {
        'turn_only': dict(dry_run=False, turn_before_avoid=True, run_avoidance=False),
        'observe':   dict(dry_run=True,  turn_before_avoid=False, run_avoidance=True),
        'run':       dict(dry_run=False, turn_before_avoid=True, run_avoidance=True),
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
    # 設定・状態
    # ------------------------------------------------------------------
    def __idle_status(self, prefix="IDLE"):
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        return f"{prefix}: node started ({mode}, frame={self.__goal_frame}) - waiting for /ib2_user/start"

    def __param(self, name, default):
        """~preset が指定されていれば、その値を優先する。なければ個別のパラメータを読む"""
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
        mode = str(rospy.get_param('~avoid_mode', 'hold'))
        if mode not in ('hold', 'toward_clear', 'retreat'):
            rospy.logwarn(f"avoid_mode='{mode}' は不正です。hold にします")
            mode = 'hold'
        self.__avoid_mode = mode
        self.__safe_dist = float(rospy.get_param('~safe_dist', 0.45))
        self.__avoid_step = float(rospy.get_param('~avoid_step', 0.2))
        self.__min_clear = float(rospy.get_param('~min_clear', 1.0))
        self.__min_center_valid = float(rospy.get_param('~min_center_valid', 0.5))
        self.__hold_resend_sec = float(rospy.get_param('~hold_resend_sec', 5.0))
        self.__stall_sec = float(rospy.get_param('~stall_sec', 8.0))
        self.__max_avoid_count = int(rospy.get_param('~max_avoid_count', 5))
        self.__turn_before_avoid = bool(self.__param('turn_before_avoid', True))
        self.__turn_yaw_deg = float(rospy.get_param('~turn_yaw_deg', -90.0))
        self.__turn_wait_sec = float(rospy.get_param('~turn_wait_sec', 30.0))
        self.__turn_tol_deg = float(rospy.get_param('~turn_tol_deg', 8.0))
        self.__run_avoidance = bool(self.__param('run_avoidance', True))
        self.__run_time_sec = float(rospy.get_param('~run_time_sec', 120.0))
        self.__goal_frame = str(rospy.get_param('~goal_frame', 'dock_body'))
        self.__goal_header_frame = str(rospy.get_param('~goal_header_frame', 'iss_body'))
        self.__arrive_tol = float(rospy.get_param('~arrive_tol', 0.15))
        self.__move_timeout = float(rospy.get_param('~move_timeout', 40.0))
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
                f"[DRY-RUN] skip publish goal({tag_prefix}): pos=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw_deg:.1f}deg "
                f"(header={self.__goal_header_frame})")
            return False

        if self.__goal_publisher.get_num_connections() == 0:
            rospy.logwarn("/ctl/command/goal を購読しているノードがありません（制御ノードが動いているか確認）")

        rospy.loginfo(
            f"Sending Goal({tag_prefix}): pos=({x:.2f}, {y:.2f}, {z:.2f}) yaw={yaw_deg:.1f}deg "
            f"(header={self.__goal_header_frame}, x{self.__goal_repeat})")
        for _ in range(self.__goal_repeat):
            self.__goal_publisher.publish(msg)
            rospy.sleep(0.1)
        return True

    def __hold_here(self, pose, reason, force=False):
        """その場で止まる（現在位置・現在の向きを目標にしたゴールを送る）。送りすぎないよう間隔を空ける"""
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

    def __wait_until_reached(self, tx, ty, tz):
        """目標の近く（arrive_tol以内）に着くまで待つ。
        戻り値: 'reached'(到着) / 'timeout' / 'stalled'(進まない=ぶつかった等) / 'stopped'"""
        deadline = rospy.Time.now() + rospy.Duration(self.__move_timeout)
        rate = rospy.Rate(5)
        best_d = None
        last_improve = rospy.Time.now()
        while not self.__stop_requested and not rospy.is_shutdown():
            now = rospy.Time.now()
            cur = self.__get_current_pose()
            if cur is not None:
                d = math.sqrt((tx - cur["x"]) ** 2 + (ty - cur["y"]) ** 2 + (tz - cur["z"]) ** 2)
                self.__status = f"MOVING dist_to_goal={d:.2f}m"
                if d <= self.__arrive_tol:
                    rospy.loginfo(f"Reached goal: {d:.3f}m")
                    return 'reached'
                if best_d is None or d < best_d - 0.02:
                    best_d, last_improve = d, now
                elif (now - last_improve).to_sec() > self.__stall_sec:
                    rospy.logwarn(f"No progress for {self.__stall_sec:.0f}s (dist_to_goal={d:.2f}m): "
                                  f"何かにぶつかった可能性があります。止まります")
                    return 'stalled'
            if now > deadline:
                rospy.logwarn("Move timeout; continuing")
                return 'timeout'
            rate.sleep()
        return 'stopped'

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
        self.__last_hold = None
        mode = "DRY-RUN" if self.__dry_run else "LIVE"
        self.__status = f"STARTED: avoidance running ({mode}, frame={self.__goal_frame})"
        rospy.logwarn(
            f"avoidance start: node={rospy.get_name()} preset={self.__preset or '-'} dry_run={self.__dry_run} "
            f"avoid_mode={self.__avoid_mode} "
            f"pose_frame={self.__goal_frame} header_frame={self.__goal_header_frame} "
            f"turn={self.__turn_before_avoid}({self.__turn_yaw_deg}deg) run_avoidance={self.__run_avoidance} "
            f"safe_dist={self.__safe_dist} avoid_step={self.__avoid_step} max_avoid_count={self.__max_avoid_count}"
        )
        if self.__avoid_mode == 'retreat':
            rospy.logwarn("avoid_mode=retreat: カメラに見えていない側へ動きます。後方が空いていることを確認してください")

        if self.__turn_before_avoid and not self.__stop_requested:
            self.__turn_to_left_camera()

        if self.__stop_requested:
            return
        if not self.__run_avoidance:
            if self.__turn_before_avoid:
                self.__status = "TURN ONLY: finished (run_avoidance=false)"
            else:
                self.__status = ("NOTHING TO DO: turn_before_avoid=false かつ run_avoidance=false です。"
                                 "rosparam の値が前回のまま残っていないか確認してください")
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

    def __try_move_away(self, obs, pose):
        """見えている方向へ少し動く。動かした(dry-runのログ含む)ならTrue、動かさないならFalse（→止まる）"""
        if self.__avoid_count >= self.__max_avoid_count:
            return False

        if self.__avoid_mode == 'toward_clear':
            zones, dirs = obs["zones"], obs["zone_dirs"]
            if dirs is None:
                return False
            best = max(zones, key=zones.get)
            if zones[best] < self.__min_clear:
                rospy.logwarn_throttle(
                    3.0, f"空いている方向がありません（最大 {best}={zones[best]:.2f}m < {self.__min_clear:.2f}m）→止まります")
                return False
            vec_body = np.asarray(dirs[best])
            label = f"toward {best} (free {zones[best]:.2f}m)"
        elif self.__avoid_mode == 'retreat':
            vec_body = np.asarray(obs["avoid_vec_body"])
            label = "retreat (BLIND SIDE)"
        else:
            return False

        rot_mat = quaternion_matrix(pose["rot_quat"])[:3, :3]
        vec = rot_mat @ (vec_body * self.__avoid_step)
        new_x, new_y, new_z = pose["x"] + vec[0], pose["y"] + vec[1], pose["z"] + vec[2]

        tag = "DRY-RUN " if self.__dry_run else ""
        self.__status = (f"{tag}MOVE {label}: dist={obs['min_dist']:.2f}m -> "
                         f"goal:({new_x:.2f}, {new_y:.2f}, {new_z:.2f})")
        rospy.logwarn(self.__status)

        sent = self.__publish_goal_quat(new_x, new_y, new_z, pose["rot_quat"], tag_prefix="avoid")
        if not sent:
            self.__wait(3.0)
            return True
        self.__avoid_count += 1
        result = self.__wait_until_reached(new_x, new_y, new_z)
        if result == 'stalled':
            # ぶつかった等で進まない：その場で止まり、これ以上は動かさない
            cur = self.__get_current_pose()
            if cur is not None:
                self.__hold_here(cur, "stalled while moving", force=True)
            self.__avoid_count = self.__max_avoid_count
        else:
            self.__wait(2.0)   # 距離の測り直しを待つ
        return True

    def __avoidance_loop(self):
        start_time = rospy.Time.now()
        run_time = rospy.Duration(self.__run_time_sec)
        loop_rate = rospy.Rate(5)

        while (not self.__stop_requested and not rospy.is_shutdown()
               and rospy.Time.now() - start_time < run_time):
            # dry_run だけは実行中も読み直す（rosparam set で切り替えられる）
            self.__dry_run = bool(self.__param('dry_run', True))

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
            cv = obs["center_valid"]
            too_close = min_dist < self.__safe_dist
            center_unknown = cv < self.__min_center_valid

            if not too_close and not center_unknown:
                self.__status = f"CLEAR. min_dist:{min_dist:.2f}m center_valid:{cv:.2f}"
                self.__last_hold = None          # 次に危険になったら、すぐ止まれるようにする
                loop_rate.sleep()
                continue

            reason = (f"too close {min_dist:.2f}m < {self.__safe_dist:.2f}m" if too_close
                      else f"center unknown (valid={cv:.2f} < {self.__min_center_valid:.2f})")
            obstacles = obs.get("obstacles") or []
            if obstacles:
                o = obstacles[0]
                p = o["near_point_world"]
                reason += (f" | nearest {o['kind']} #{o['id']} at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) "
                           f"in {self.__goal_frame}")

            # 近いだけなら（中央の測定は信頼できる）、設定に応じて見えている方向へ動く。それ以外は止まる
            if too_close and not center_unknown and self.__avoid_mode != 'hold':
                if self.__try_move_away(obs, pose):
                    loop_rate.sleep()
                    continue
            self.__hold_here(pose, reason)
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
            rospy.loginfo("interrupted by ROS shutdown")      # Ctrl+C は異常ではない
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
