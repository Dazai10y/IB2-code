#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
＝＝combination改＝＝
tfを利用して目的地に到着したら次の命令を出すコード。

座標への移動・円軌道は一定時間を設定して次の命令を出していたのですが
tfを使うことでよりスムーズに移動するようにしました。

☆ついでに座標への移動・円軌道を両方搭載しました。
　ステップを増やしたり減らしたりすることで決められた座標への移動をすることができます。

斜め移動をする時に、tfがきちんと反応するかどうかは確認していません。動かなかった場合はL135[NEAR_THRESHOLD]の値を変更してください。
tf実装完了。
"""

import math
import rospy
import tf
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler, euler_from_quaternion
from ib2_msgs.msg import CtlCommandActionGoal

def mission_start():
    rospy.init_node('iss_circle_mission_with_tf', anonymous=True)

    pub = rospy.Publisher('/ctl/command/goal', CtlCommandActionGoal, queue_size=10)
    rospy.sleep(2.0)

    rospy.loginfo("Enabling Int-Ball2 Control / Navigation System...")

    services_to_try = ['/ctl/ctl_on', '/ctl/nav_on', '/ctl/on']
    service_success = False

    for srv_name in services_to_try:
        try:
            rospy.wait_for_service(srv_name, timeout=1.0)
            ctl_on_srv = rospy.ServiceProxy(srv_name, Trigger)
            resp = ctl_on_srv()
            rospy.loginfo(f"Successfully called {srv_name}: {resp.message}")
            service_success = True
            break
        except (rospy.ROSException, rospy.ServiceException):
            continue

    if not service_success:
        rospy.logwarn("Could not call CTL ON service directly. Proceeding anyway, but ensure GSE is in CTL/NAV mode.")

    rospy.sleep(1.0)
    rospy.loginfo("=========== Navigation Start ===================")

    MODE_MOVE_ABS = 40

    # TFリスナーの初期化
    tf_listener = tf.TransformListener()
    rospy.sleep(1.0)

    def get_current_pose():
        try:
            tf_listener.waitForTransform("dock_body", "body", rospy.Time(0), rospy.Duration(1.0))
            trans, rot = tf_listener.lookupTransform("dock_body", "body", rospy.Time(0))
            
            x, y, z = trans[0], trans[1], trans[2]
            rpy = euler_from_quaternion(rot)
            roll = math.degrees(rpy[0])
            pitch = math.degrees(rpy[1])
            yaw = math.degrees(rpy[2])
            
            return {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}
        except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
            rospy.logwarn_throttle(5.0, f"Failed to get TF transform: {e}")
            return None

    # --- ゴールを送信し、到着を監視する関数 (send_goal) ---
    def send_goal(target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg, tolerance=0.1, timeout=60.0):
        if rospy.is_shutdown():
            return

        q = quaternion_from_euler(
            math.radians(roll_deg),
            math.radians(pitch_deg),
            math.radians(yaw_deg)
        )

        msg = CtlCommandActionGoal()
        now = rospy.Time.now()

        msg.header.stamp = now
        msg.header.frame_id = "iss_body"
        msg.goal_id.stamp = now
        msg.goal_id.id = f"wp_{now.to_nsec()}"

        def set_target_fields(target_obj):
            target_obj.header.stamp = now
            target_obj.header.frame_id = "iss_body"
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
                msg.goal.goal.type.type = MODE_MOVE_ABS

        for attr in ['cmd', 'ctl_cmd']:
            if hasattr(msg.goal, attr):
                cmd_obj = getattr(msg.goal, attr)
                if hasattr(cmd_obj, 'target'):
                    set_target_fields(cmd_obj.target)
                if hasattr(cmd_obj, 'type'):
                    cmd_obj.type.type = MODE_MOVE_ABS

        if hasattr(msg.goal, 'target'):
            set_target_fields(msg.goal.target)
        if hasattr(msg.goal, 'type'):
            msg.goal.type.type = MODE_MOVE_ABS

        rospy.loginfo(f"Sending Goal: x={target_x:.3f}, y={target_y:.3f}, z={target_z:.3f}, yaw={yaw_deg}deg")

        for _ in range(5):
            pub.publish(msg)
            rospy.sleep(0.1)

        # --- 状態監視・到着判定ループ ---
        start_time = rospy.Time.now()
        rate = rospy.Rate(10)  # 10Hz（0.1秒ごと）にチェック
        
        near_count = 0
        NEAR_THRESHOLD = 0.2   #目標座標の20cm以内に近づいたら到着と見なす。

        while not rospy.is_shutdown():
            current_pose = get_current_pose()
            
            if current_pose is not None:
                dist_to_target = math.sqrt(
                    (target_x - current_pose["x"]) ** 2 +
                    (target_y - current_pose["y"]) ** 2 +
                    (target_z - current_pose["z"]) ** 2
                )

                if dist_to_target <= tolerance:
                    rospy.loginfo(f"Reached target! Distance to goal: {dist_to_target:.3f}m")
                    rospy.sleep(2.0) 
                    break

                if dist_to_target <= NEAR_THRESHOLD:
                    near_count += 1
                    if near_count >= 20:
                        rospy.loginfo(f"Close enough to target (dist: {dist_to_target:.3f}m). Forcing next.")
                        rospy.sleep(2.0)
                        break
                else:
                    near_count = 0  # 離れていたらリセット

            # タイムアウト判定（安全装置：デフォルト60秒）
            if (rospy.Time.now() - start_time).to_sec() > timeout:
                rospy.logwarn("Navigation timeout! Forcing next goal.")
                break

            rate.sleep()

    # --- 円軌道（円弧・半円）を描く関数 (move_circle) ---
    def move_circle(center_x, center_z, radius, start_angle_deg, end_angle_deg, step_deg=45.0, tolerance=0.1, timeout=60.0):
        rospy.loginfo(f"[Trajectory] Circle Arc: radius={radius}, {start_angle_deg}deg -> {end_angle_deg}deg")
        angle = start_angle_deg
        direction = 1 if end_angle_deg >= start_angle_deg else -1
        
        while (direction * angle) <= (direction * end_angle_deg):
            if rospy.is_shutdown():
                break
            rad = math.radians(angle)
            x = center_x + radius * math.cos(rad)
            z = center_z + radius * math.sin(rad)
            y = 0.0
            
            # send_goal 内でTFによる到着判定を行い、到着してから次の角度へ進む
            send_goal(target_x=x, target_y=y, target_z=z, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, tolerance=tolerance, timeout=timeout)
            angle += direction * step_deg

    # =============================================================
    # ミッションのステップ実行部分
    # =============================================================

    # 【ステップ1】最初の目標位置へ移動
    rospy.loginfo("[Step 1] Move to initial position")
    send_goal(target_x=0.2, target_y=0.0, target_z=-0.7, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)

    # 【ステップ2】上半分を描く円軌道移動
    rospy.loginfo("[Step 2] First Half-Circle")
    move_circle(center_x=0.7, center_z=-0.7, radius=0.5, start_angle_deg=180.0, end_angle_deg=0.0, step_deg=45.0, tolerance=0.1)

    # 【ステップ3】下半分を描く円軌道移動
    rospy.loginfo("[Step 3] Second Half-Circle")
    move_circle(center_x=1.7, center_z=-0.7, radius=0.5, start_angle_deg=180.0, end_angle_deg=360.0, step_deg=45.0, tolerance=0.1)

    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
