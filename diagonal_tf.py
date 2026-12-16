#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
＝＝uturn改＝＝
tfを利用し、次の命令を自動で送信するコード。

uturnでは次の命令を送信するのに時間を設定する必要がありました。
そのため、tfを利用し目的地への到着を確認したら次の命令を送るように設定しました。

☆斜め移動でも問題なくtfで目的地への到着を確認し次の命令を送ることができます。
　到着後すぐに次の命令を送るのではなく、機体を回転させる際は十分な時間を取ります。

tf実装完了。
"""

import math
import rospy
import tf
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler, euler_from_quaternion
from ib2_msgs.msg import CtlCommandActionGoal

def mission_start():
    rospy.init_node('iss_full_lap_mission', anonymous=True)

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

    # 直前の目標姿勢（roll, pitch, yaw）を記録（初期値は全て0.0）
    prev_rpy = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0}

    # TFリスナーの初期化
    tf_listener = tf.TransformListener()
    rospy.sleep(1.0) # TFのバッファが溜まるのを少し待つ

    def get_current_pose():
        """TFから現在の位置と姿勢（ロール・ピッチ・ヨー）を取得する関数"""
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

    def send_goal(target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg, tolerance=0.15, timeout=60.0):
        nonlocal prev_rpy
        if rospy.is_shutdown():
            return

        # 前回から roll / pitch / yaw に変更があるか判定（初期基準は 0.0, 0.0, 0.0）
        rpy_changed = (
            not math.isclose(roll_deg, prev_rpy["roll"], abs_tol=1e-6) or
            not math.isclose(pitch_deg, prev_rpy["pitch"], abs_tol=1e-6) or
            not math.isclose(yaw_deg, prev_rpy["yaw"], abs_tol=1e-6)
        )
        wait_time = 15.0 if rpy_changed else 5.0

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

        rospy.loginfo(f"Sending Goal: x={target_x}, y={target_y}, z={target_z}, yaw={yaw_deg}deg (wait={wait_time}s)")

        for _ in range(5):
            pub.publish(msg)
            rospy.sleep(0.1)

        # --- 状態監視・到着判定ループ ---
        start_time = rospy.Time.now()
        rate = rospy.Rate(10)  # 10Hz（0.1秒ごと）にチェック

        while not rospy.is_shutdown():
            current_pose = get_current_pose()
            
            if current_pose is not None:
                dist_to_target = math.sqrt(
                    (target_x - current_pose["x"]) ** 2 +
                    (target_y - current_pose["y"]) ** 2 +
                    (target_z - current_pose["z"]) ** 2
                )

                # 目標地点の許容誤差（tolerance: 0.15m = 15cm以内）に入ったら到着とみなす
                if dist_to_target <= tolerance:
                    rospy.loginfo(f"Reached target! Distance to goal: {dist_to_target:.3f}m. Waiting {wait_time}s...")
                    rospy.sleep(wait_time)
                    break

            # タイムアウト判定（安全装置：デフォルト60秒）
            if (rospy.Time.now() - start_time).to_sec() > timeout:
                rospy.logwarn("Navigation timeout! Forcing next goal.")
                break

            rate.sleep()

        # 今回の姿勢を次回比較用に保存
        prev_rpy = {"roll": roll_deg, "pitch": pitch_deg, "yaw": yaw_deg}

    # 以下の数値を変更させることで、好きな位置へ移動させることが可能。
    # 必ず移動後に体の向きを回転する。ので、始めに向きを変えたい場合は数値を初期位置にし、degを変更してください
    
    # 斜め移動の例 (x=1.5, y=-0.2, z=-0.7) ➔ 180度回転
    rospy.loginfo("[Step 1] Move to target")
    send_goal(target_x=1.5, target_y=-0.2, target_z=-0.7, roll_deg=0.0, pitch_deg=0.0, yaw_deg=180.0)

    # 元の位置付近へ戻る例 ➔ 0度へ回転
    rospy.loginfo("[Step 2] Rotate to yaw=0 deg")
    send_goal(target_x=0.1, target_y=0.0, target_z=0.0, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0)

    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
