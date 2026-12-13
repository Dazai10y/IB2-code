#!/usr/bin/env python3

# -*- coding: utf-8 -*-

"""
x-y平面にsin関数を描く軌道のコード。

☆sin波軌道の上に一定間隔で点を打ち、点と点の間を移動することで波を表現している軌道。
　一番下からスタート/ゴール地点、振幅など好みに合わせて変更できます。
　sinをcosにする、x-yからx-zにする、など変更のしがいがあります。

途中で開発をやめたコードなので色々中途半端です。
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



    def send_goal(target_x, target_y, target_z, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0, duration=8.0):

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



    # --- 1. サイン波軌道を描く関数（向き固定版） ---

    def move_sine_wave(start_x, end_x, step_dx, amplitude, frequency, duration_per_step=1.2):

        rospy.loginfo(f"[Trajectory] Sine Wave (Fixed Orientation): x from {start_x} to {end_x}")

        x = start_x

        while x <= end_x:

            if rospy.is_shutdown():

                break

            

            # y = A * sin(f * x)

            y = amplitude * math.sin(frequency * x)

            z = 0.0

            

            # 向き（Roll, Pitch, Yaw）はすべて 0.0deg に固定
            
            #下の２行で、顔の向きを進行方向に向けることができるようになるはず（まだ試してない。）
            #ある１点での接線を計算することでIB2の顔の向きを決めている。
            #↓
            #dy_dx = amplitude * frequency * math.cos(frequency * x)
            #yaw_deg = math.degrees(math.atan2(dy_dx, 1.0))

            rospy.loginfo(f"Sending WP -> x: {x:.2f}, y: {y:.2f}, yaw: 0.0")

            

            send_goal(

                target_x=x, 

                target_y=y, 

                target_z=z, 

                roll_deg=0.0, 

                pitch_deg=0.0, 

                yaw_deg=0.0, 

                duration=duration_per_step

            )

            x += step_dx



    # --- 実際のミッション実行手順 ---

    rospy.loginfo("[Step 1] Sine Wave Motion (Fixed Orientation)")




    move_sine_wave(
    #ここの値をお好みに合わせて変更してください。

        start_x=0.1, end_x=3.0, 
        #スタートからゴールまで移動
        step_dx=0.3, 
        #サイン波に打つ点の距離。
        #サイン波軌道の上に一定間隔で点を打ち、点と点の間を移動することで波を表現しているの通り、点の距離も変えれます。
        amplitude=0.2, 
        #揺れの高さ（振幅）  
        frequency=3.0, 
        #揺れる回数

        duration_per_step=8.0
        #命令を送信するのにかかる秒数（あまりここは変更しなくて大丈夫です。気が向いたらtfを利用したものに直します。）
    )



    rospy.loginfo("=========== Navigation Finish ===================")



if __name__ == '__main__':

    try:

        mission_start()

    except rospy.ROSInterruptException:

        pass

