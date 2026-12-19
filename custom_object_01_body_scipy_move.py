python3 -c '
#このコードはscipyを利用しています。

import numpy as np
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState
from scipy.spatial.transform import Rotation

rospy.init_node("move_custom_object", anonymous=True)
rospy.wait_for_service("/gazebo/set_model_state")
set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

p_ba = np.array([10.936, -3.386, 4.121])
r_ba = Rotation.from_quat([-0.707, 0.707, 0.0, 0.0])
x_ac = np.array([1.5, 0.0, 0.0])
#移動させたい座標を入力↑

x, y, z = [float(v) for v in np.round(p_ba + r_ba.apply(x_ac), 3)]
print("target:", [x, y, z])

msg = ModelState()
msg.model_name = "custom_object_01"  #custom_object_01＝箱のこと。
msg.pose.position.x = x
msg.pose.position.y = y
msg.pose.position.z = z
msg.pose.orientation.w = 1.0
msg.reference_frame = ""

res = set_state(msg)
print("success:", res.success, "message:", res.status_message)
'
