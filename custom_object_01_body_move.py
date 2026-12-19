python3 -c '
#このコードはscipyを使わずnumpyのみで計算しています。

import numpy as np
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState

def quat_rotate(quat_xyzw, vec):
    q = np.asarray(quat_xyzw, dtype=float)
    norm = np.linalg.norm(q)
    if norm == 0.0:
        raise ValueError("Quaternion norm must be non-zero.")
    x, y, z, w = q / norm

    # クォータニオンから 3x3 回転行列を生成
    R = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)
    return R @ np.asarray(vec, dtype=float)

rospy.init_node("move_custom_object", anonymous=True)
rospy.wait_for_service("/gazebo/set_model_state")
set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

p_ba = np.array([10.936, -3.386, 4.121])
q_ba = np.array([-0.707, 0.707, 0.0, 0.0])  # [x, y, z, w]
x_ac = np.array([1.5, 0.0, 0.0])
#移動させたい座標を入力↑

x, y, z = [float(v) for v in np.round(p_ba + quat_rotate(q_ba, x_ac), 3)]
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
