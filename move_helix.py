#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
螺旋を描く軌道のコード。

☆螺旋軌道の上に一定間隔で点を打ち、点と点の間を移動することで波を表現している軌道。
　一番下から円の中心位置、半径、スタート/ゴール地点、周期など値を変更できます。

tf未実装。
"""

import math
import rospy
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler
from ib2_msgs.msg import CtlCommandActionGoal

def mission_start():
    rospy.init_node('iss_helical_mission', anonymous=True)
    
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

    def send_goal(target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg, duration=0.2):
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

        pub.publish(msg)
        rospy.sleep(duration)

    # --- yz平面の円軌道 + x方向の螺旋（ヘリカル）移動を行う関数 ---
    def move_helix_yz(center_y, center_z, radius, x_start, x_end, start_angle_deg, end_angle_deg, step_deg=5.0, duration_per_step=8.0):
        rospy.loginfo(f"[Trajectory] Helix on YZ plane: radius={radius}, x from {x_start} to {x_end}")
        angle = start_angle_deg
        direction = 1 if end_angle_deg >= start_angle_deg else -1
        total_angle_span = end_angle_deg - start_angle_deg
        
        while (direction * angle) <= (direction * end_angle_deg):
            if rospy.is_shutdown():
                break
            
            # 角度の進み具合に応じたx座標の線形補間（螺旋の進行）
            if total_angle_span == 0:
                fraction = 0.0
            else:
                fraction = (angle - start_angle_deg) / total_angle_span
            
            x = x_start + fraction * (x_end - x_start)
            
            rad = math.radians(angle)
            # yz平面上の円軌道 (yにcos, zにsinを割り当て)
            y = center_y + radius * math.cos(rad)
            z = center_z + radius * math.sin(rad)
            
            send_goal(x, y, z, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, duration=duration_per_step)
            angle += direction * step_deg
            
    # --- 実際のミッション実行手順 ---
    #以下の値を必要に応じて変更してください。

    # yz平面に半径0.5mの円を描きながら、x方向を 0.3m から 2.5m まで螺旋状に移動する（3周半分＝900度）
    rospy.loginfo("[Step 1] Helical Motion on YZ Plane")
    move_helix_yz(
        #ここで円の中心位置を決めてる
        center_y=0.0, 
        center_z=-0.75,
        #半径
        radius=0.5,
        #移動する距離
        x_start=0.3, 
        x_end=2.5,
        #何週するか
        start_angle_deg=0.0, 
        end_angle_deg=900.0,
        #何度ごとに点を打つのか
        step_deg=45.0,
        
        duration_per_step=10.0 ,
    )
    
    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
