python3 -c '
# Int-Ball2の位置を変更するコードです。定期的な変更ならsim_yamlを変更する方が楽です

import numpy as np
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState
from scipy.spatial.transform import Rotation

rospy.init_node("set_model_pos_keep_ori", anonymous=True)
rospy.wait_for_service("/gazebo/get_model_state")
rospy.wait_for_service("/gazebo/set_model_state")

get_model_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
set_model_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

model_name = "ib2"  # 実際のモデル名に変更

cur = get_model_state(model_name=model_name, relative_entity_name="world")
if not cur.success:
    raise RuntimeError(f"get_model_state failed: {cur.status_message}")

p_ba = np.array([10.936, -3.386, 4.121])
r_ba = Rotation.from_quat([-0.707, 0.707, 0.0, 0.0])

x_ac = np.array([0.25, 0.0, 0.0])
# 変換したい座標を入力↑

x, y, z = [float(v) for v in np.round(p_ba + r_ba.apply(x_ac), 3)]
print(np.round([x, y, z], 3))

state = ModelState()
state.model_name = model_name
state.pose.position.x = x
state.pose.position.y = y
state.pose.position.z = z
state.pose.orientation = cur.pose.orientation  # 現在の向きを維持
state.twist.linear.x = 0.0
state.twist.linear.y = 0.0
state.twist.linear.z = 0.0
state.twist.angular.x = 0.0
state.twist.angular.y = 0.0
state.twist.angular.z = 0.0
state.reference_frame = "world"

res = set_model_state(state)
print("success:", res.success, "message:", res.status_message)
'
root@at-space:/home/nvidia# 

