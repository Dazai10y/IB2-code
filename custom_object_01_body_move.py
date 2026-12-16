python3 -c '
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation

p_ba = np.array([10.936, -3.386, 4.121])
r_ba = Rotation.from_quat([-0.707, 0.707, 0.0, 0.0])

x_ac = np.array([2.0, 0.0, -0.7])
#移動させたい座標を入力↑

x, y, z = [float(v) for v in np.round(p_ba + r_ba.apply(x_ac), 3)]
print(np.round([x, y, z], 3))

yaml_arg = (
    "{model_state: {model_name: '\''custom_object_01'\'', "
    f"pose: {{position: {{x: {x}, y: {y}, z: {z}}}, "
    "orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}}, "
    "twist: {linear: {x: 0.0, y: 0.0, z: 0.0}, "
    "angular: {x: 0.0, y: 0.0, z: 0.0}}, "
    "reference_frame: '\'''\''}}"
)
subprocess.run(["rosservice", "call", "/gazebo/set_model_state", yaml_arg], check=True)
'
