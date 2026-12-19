# rqt_image_view についての知見をまとめる
rqt_image_viewとは[ROS のカメラ画像（トピック）を画面に表示するための GUI ビューア]らしいです。





`rostopic list | grep -iE "image|camera|ib2"` トピックス一覧の結果
```
root@at-space:/home/nvidia# rostopic list | grep -iE "image|camera|ib2"
/camera_and_microphone/status
/camera_front/parameter_descriptions
/camera_front/parameter_updates
/camera_left/camera_info
/camera_left/image_raw
/camera_left/image_raw/compressed
/camera_left/image_raw/compressed/parameter_descriptions
/camera_left/image_raw/compressed/parameter_updates
/camera_left/image_raw/compressedDepth
/camera_left/image_raw/compressedDepth/parameter_descriptions
/camera_left/image_raw/compressedDepth/parameter_updates
/camera_left/image_raw/mouse_click
/camera_left/image_raw/theora
/camera_left/image_raw/theora/parameter_descriptions
/camera_left/image_raw/theora/parameter_updates
/camera_left/parameter_descriptions
/camera_left/parameter_updates
/camera_left/status
/camera_main/camera_info
/camera_main/image_raw
/camera_main/image_raw/compressed
/camera_main/image_raw/compressed/parameter_descriptions
/camera_main/image_raw/compressed/parameter_updates
/camera_main/image_raw/compressedDepth
/camera_main/image_raw/compressedDepth/parameter_descriptions
/camera_main/image_raw/compressedDepth/parameter_updates
/camera_main/image_raw/mouse_click
/camera_main/image_raw/theora
/camera_main/image_raw/theora/parameter_descriptions
/camera_main/image_raw/theora/parameter_updates
/camera_main/status
/camera_right/camera_info
/camera_right/image_raw
/camera_right/image_raw/compressed
/camera_right/image_raw/compressed/parameter_descriptions
/camera_right/image_raw/compressed/parameter_updates
/camera_right/image_raw/compressedDepth
/camera_right/image_raw/compressedDepth/parameter_descriptions
/camera_right/image_raw/compressedDepth/parameter_updates
/camera_right/image_raw/mouse_click
/camera_right/image_raw/theora
/camera_right/image_raw/theora/parameter_descriptions
/camera_right/image_raw/theora/parameter_updates
/camera_right/parameter_descriptions
/camera_right/parameter_updates
/camera_right/status
/ib2_route_display/history
/ib2_route_display/history_array
/ib2_route_display/target
/ib2_tracker
/ib2_user/complete
/ib2_user/start
/ib2_user/status
```
