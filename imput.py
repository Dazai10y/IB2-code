#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
imputを使ってみたかっただけのコード。
特に意味はなし。

"""

import math
import rospy
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler
from ib2_msgs.msg import CtlCommandActionGoal

def mission_start():
    rospy.init_node('iss_full_lap_mission_with_input', anonymous=True)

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

    # --- ユーザーからの入力受付 (input()) ---
    print("\n" + "="*40)
    print(" Int-Ball2 Uターンミッション 設定画面 ")
    print("="*40)
    try:
        # ユーザーに任意のUターン位置（x座標）を入力してもらう
        turn_x_input = input("Uターンを行う目標のX座標を入力してください (デフォルト: 1.5): ")
        TURN_X = float(turn_x_input) if turn_x_input.strip() != "" else 1.5

        # Uターン後に戻ってくる元の位置（x座標）
        return_x_input = input("Uターン後に戻る位置のX座標を入力してください (デフォルト: 0.05): ")
        RETURN_X = float(return_x_input) if return_x_input.strip() != "" else 0.05

        # 待機時間（秒）
        dur_input = input("各移動の動作完了待ち時間(秒)を入力してください (デフォルト: 15.0)※移動終了までかかる時間: ")
        DURATION = float(dur_input) if dur_input.strip() != "" else 15.0
    except ValueError:
        print("無効な入力が検知されたため、デフォルト値を使用します。")
        TURN_X = 1.5
        RETURN_X = 0.05
        DURATION = 15.0

    rospy.loginfo(f"設定完了: Uターン位置 X={TURN_X}, 戻り位置 X={RETURN_X}, 待機時間={DURATION}秒")
    rospy.loginfo("=========== Navigation Start ===================")

    MODE_MOVE_ABS = 40

    def send_goal(target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg, duration=5.0):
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

        rospy.loginfo(f"Sending Goal: x={target_x}, y={target_y}, z={target_z}, yaw={yaw_deg}deg")

        for _ in range(5):
            pub.publish(msg)
            rospy.sleep(0.1)

        rospy.sleep(duration)

    # --- ステップ1: 指定された任意の点（TURN_X）まで移動して180度反転（Uターン） ---
    rospy.loginfo(f"[Step 1] Move to specified U-turn point x={TURN_X} and rotate 180 deg")
    send_goal(target_x=TURN_X, target_y=0.0, target_z=0.0, roll_deg=0.0, pitch_deg=0.0, yaw_deg=180.0, duration=DURATION)

    # --- ステップ2: 元の位置（RETURN_X）まで戻りながら、再び向きを0度に戻す ---
    rospy.loginfo(f"[Step 2] Return to x={RETURN_X} and rotate back to yaw=0 deg")
    send_goal(target_x=RETURN_X, target_y=0.0, target_z=0.0, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, duration=DURATION)

    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
