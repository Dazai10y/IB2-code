#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy
import tf
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler, euler_from_quaternion
from ib2_msgs.msg import CtlCommandActionGoal


def normalize_angle_deg(angle_deg):
    """角度を [-180, 180) deg に正規化する"""
    return (angle_deg + 180.0) % 360.0 - 180.0


def turn_in_place_minus_90():
    rospy.init_node('iss_turn_minus_90_with_tf', anonymous=True)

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
    rospy.loginfo("=========== Turn -90 deg (TF) Start ===================")

    MODE_MOVE_ABS = 40
    TURN_DELTA_YAW_DEG = -90.0

    tf_listener = tf.TransformListener()
    rospy.sleep(1.0)

    def get_current_pose():
        """TF (dock_body -> body) から現在の位置と姿勢 [deg] を取得する"""
        try:
            tf_listener.waitForTransform("dock_body", "body", rospy.Time(0), rospy.Duration(1.0))
            trans, rot = tf_listener.lookupTransform("dock_body", "body", rospy.Time(0))

            x, y, z = trans[0], trans[1], trans[2]
            rpy = euler_from_quaternion(rot)
            return {
                "x": x,
                "y": y,
                "z": z,
                "roll": math.degrees(rpy[0]),
                "pitch": math.degrees(rpy[1]),
                "yaw": math.degrees(rpy[2]),
            }
        except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
            rospy.logwarn_throttle(5.0, f"Failed to get TF transform: {e}")
            return None

    # 初期位置・姿勢を取得
    init_pose = None
    wait_start = rospy.Time.now()
    while not rospy.is_shutdown() and init_pose is None:
        init_pose = get_current_pose()
        if (rospy.Time.now() - wait_start).to_sec() > 15.0:
            rospy.logerr("Timed out waiting for initial TF (dock_body -> body).")
            return
        rospy.sleep(0.2)

    target_x = init_pose["x"]
    target_y = init_pose["y"]
    target_z = init_pose["z"]
    target_roll = init_pose["roll"]
    target_pitch = init_pose["pitch"]
    target_yaw = normalize_angle_deg(init_pose["yaw"] + TURN_DELTA_YAW_DEG)

    rospy.loginfo(
        f"Initial Pose: x={target_x:.3f}, y={target_y:.3f}, z={target_z:.3f}, "
        f"roll={target_roll:.1f}, pitch={target_pitch:.1f}, yaw={init_pose['yaw']:.1f}deg"
    )
    rospy.loginfo(f"Target Yaw: {target_yaw:.1f}deg (delta={TURN_DELTA_YAW_DEG:.1f}deg)")

    q = quaternion_from_euler(
        math.radians(target_roll),
        math.radians(target_pitch),
        math.radians(target_yaw),
    )

    msg = CtlCommandActionGoal()
    now = rospy.Time.now()

    msg.header.stamp = now
    msg.header.frame_id = "iss_body"
    msg.goal_id.stamp = now
    msg.goal_id.id = f"turn_m90_{now.to_nsec()}"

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

    # --- 到着監視（位置＋ヨー角） ---
    start_time = rospy.Time.now()
    rate = rospy.Rate(10)
    timeout = 60.0
    pos_tolerance = 0.1
    yaw_tolerance_deg = 5.0
    stable_count = 0

    while not rospy.is_shutdown():
        cur = get_current_pose()
        if cur is not None:
            dist = math.sqrt(
                (target_x - cur["x"]) ** 2 +
                (target_y - cur["y"]) ** 2 +
                (target_z - cur["z"]) ** 2
            )
            yaw_err = abs(normalize_angle_deg(target_yaw - cur["yaw"]))

            if dist <= pos_tolerance and yaw_err <= yaw_tolerance_deg:
                stable_count += 1
                if stable_count >= 10:  # 約1.0秒安定したら完了
                    rospy.loginfo(
                        f"Reached target yaw! dist={dist:.3f}m, yaw={cur['yaw']:.1f}deg (err={yaw_err:.1f}deg)"
                    )
                    break
            else:
                stable_count = 0

        if (rospy.Time.now() - start_time).to_sec() > timeout:
            rospy.logwarn("Rotation timeout! Finishing wait.")
            break

        rate.sleep()

    rospy.loginfo("=========== Turn -90 deg (TF) Finish ===================")


if __name__ == '__main__':
    try:
        turn_in_place_minus_90()
    except rospy.ROSInterruptException:
        pass
