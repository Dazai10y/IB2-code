#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
x-y平面に円軌道を描く軌道のコード。

☆円軌道の上に一定間隔で点を打ち、点と点の間を移動することで波を表現している軌道。
　円の中心点、半径、スタート/ゴール位置をそれぞれ変更することが可能です。
　x-yをx-zに直すこともできます。（その場合yとzを全て入れ替える等）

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
    # 角度ごとに移動する先の点を決めて移動する。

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

    # --- 円軌道を描く関数 ---
    def move_circle(center_x, center_y, radius, start_angle_deg, end_angle_deg, step_deg=5.0, duration_per_step=8.0):
        rospy.loginfo(f"[Trajectory] Circle: radius={radius}")
        angle = start_angle_deg
        direction = 1 if end_angle_deg >= start_angle_deg else -1
        
        while (direction * angle) <= (direction * end_angle_deg):
            if rospy.is_shutdown():
                break
            rad = math.radians(angle)
            x = center_x + radius * math.cos(rad)
            y = center_y + radius * math.sin(rad)
            z = 0.0
            
            send_goal(x, y, z, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, duration=duration_per_step)
            angle += direction * step_deg
            
    # --- 実際のミッション実行手順 ---

    #以下の値を必要に応じて変更してください。    

    rospy.loginfo("[Step 1] Circular Motion")
    #(中心 x=1.0, y=0.0, 半径=0.5m,スタート角度,ゴール角度,点を打つ角度（sinと同じように少しづつ点を打っている）)
    move_circle(center_x=1.0, center_y=0.0, radius=0.5, start_angle_deg=0.0, end_angle_deg=360.0, step_deg=45.0, duration_per_step=12.0)
    
    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
