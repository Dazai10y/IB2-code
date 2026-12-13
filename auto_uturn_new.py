#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
＝＝uturn改＝＝
設定しなくても（自動で）機体の向きを変更するコード。

uturnでは機体の向きをいちいち変更しなければなりませんでした。
そのため、機体の向きを目的地から割り出し自動で機体の向きを変更するように設定しなおしたコードです。

☆斜め移動でも機体の向きを目的地に向けて変更することができます。

tf未実装。
"""

import math
import rospy
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler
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

    current_x = 0.0
    current_y = 0.0
    current_z = 0.0

    def publish_command(target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg, duration):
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

        for _ in range(5):
            pub.publish(msg)
            rospy.sleep(0.1)

        rospy.sleep(duration)

    def send_goal(target_x, target_y, target_z, rotate_duration=5.0, move_duration=10.0):
        nonlocal current_x, current_y, current_z
        
        dx = target_x - current_x
        dy = target_y - current_y
        dz = target_z - current_z
        
        d_xy = math.sqrt(dx**2 + dy**2)
        
        if d_xy > 1e-3 or abs(dz) > 1e-3:
            yaw_rad = math.atan2(dy, dx)
            yaw_deg = -math.degrees(yaw_rad)
            
            pitch_rad = math.atan2(dz, d_xy)
            pitch_deg = math.degrees(pitch_rad)
        else:
            yaw_deg = 0.0
            pitch_deg = 0.0

        roll_deg = 0.0

        # フェーズ1：【その場で向きを変える】（ロール・ピッチ・ヨーを反映させて回転）
        rospy.loginfo(f"[Phase 1: Rotate] Turning to face target -> yaw: {yaw_deg:.1f}deg, pitch: {pitch_deg:.1f}deg")
        publish_command(
            target_x=current_x, 
            target_y=current_y, 
            target_z=current_z, 
            roll_deg=roll_deg, 
            pitch_deg=pitch_deg, 
            yaw_deg=yaw_deg, 
            duration=rotate_duration
        )

        # フェーズ2：【移動する】（向きを維持したまま、目標位置へ移動）
        rospy.loginfo(f"[Phase 2: Move] Moving to x={target_x}, y={target_y}, z={target_z}")
        publish_command(
            target_x=target_x, 
            target_y=target_y, 
            target_z=target_z, 
            roll_deg=roll_deg, 
            pitch_deg=pitch_deg, 
            yaw_deg=yaw_deg, 
            duration=move_duration
        )

        # 現在地を更新
        current_x = target_x
        current_y = target_y
        current_z = target_z

    # ==========================================================================
    # ミッション設定（初期位置・各ステップの経路をここでまとめて変更可能です。）
    # ==========================================================================

    # 機体の初期位置（向き計算のため正しい値を入力してください。入力しなくても動きはするはずです…未実施。）
    current_x = 0.1
    current_y = 0.0
    current_z = 0.0

    # ステップ１：x=1.5, z=-0.7 へ移動（斜め下に降りる動きに合わせてピッチ角も自動で下を向く）
    rospy.loginfo("[Step 1] Move to x=1.5, z=-0.7")
    send_goal(target_x=1.5, target_y=0.0, target_z=-0.7, rotate_duration=12.0, move_duration=12.0)

    # ステップ２：x=0.05, z=0.0 へ移動（元の位置へ戻る動きに合わせて自動で向きが変わる）
    rospy.loginfo("[Step 2] Move to x=0.05, z=0.0")
    send_goal(target_x=0.05, target_y=0.0, target_z=0.0, rotate_duration=3.0, move_duration=12.0)

    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
