#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
初期位置へ戻ってくるコード。

☆どこに移動しても必ず最後は初期位置へ戻ります。
　一番下から移動先を変更してください。
　円軌道や軌道軌道と組み合わせて使っても面白そうです（未実装）。

tfの実験も兼ねて、Int-Ball2がドッキングステーションに戻る用に制作しました。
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

    # --- 初期位置の取得 (TFリスナーを使用) ---
    rospy.loginfo("Fetching initial position...")
    tf_listener = tf.TransformListener()
    
    init_x, init_y, init_z = 0.0, 0.0, 0.0
    init_roll, init_pitch, init_yaw = 0.0, 0.0, 0.0
    
    try:
        tf_listener.waitForTransform("dock_body", "body", rospy.Time(0), rospy.Duration(4.0))
        trans, rot = tf_listener.lookupTransform("dock_body", "body", rospy.Time(0))
        init_x, init_y, init_z = trans[0], trans[1], trans[2]
        
        rpy = euler_from_quaternion(rot)
        init_roll = math.degrees(rpy[0])
        init_pitch = math.degrees(rpy[1])
        init_yaw = math.degrees(rpy[2])
        
        rospy.loginfo(f"Initial Position Recorded: x={init_x:.3f}, y={init_y:.3f}, z={init_z:.3f}, yaw={init_yaw:.1f}deg")
    except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
        rospy.logwarn(f"Could not get initial transform from TF ({e}). Falling back to default (0,0,0).")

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

    # 「ステップ１」x=1.5 まで移動 ➔ 180度回転
    rospy.loginfo("[Step 1] Move to x=1.5")
    send_goal(target_x=1.5, target_y=0.0, target_z=0.0, roll_deg=0.0, pitch_deg=0.0, yaw_deg=180.0, duration=15.0)

    # 「ステップ３」記録しておいた初期位置へ戻る
    rospy.loginfo("[Step 3] Returning to initial position...")
    send_goal(target_x=init_x, target_y=init_y, target_z=init_z, roll_deg=init_roll, pitch_deg=init_pitch, yaw_deg=init_yaw, duration=15.0)

    rospy.loginfo("=========== Navigation Finish ===================")

if __name__ == '__main__':
    try:
        mission_start()
    except rospy.ROSInterruptException:
        pass
