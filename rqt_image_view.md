# rqt_image_view についての知見をまとめる
rqt_image_viewとは[ROS のカメラ画像（トピック）を画面に表示するための GUI ビューア]らしいです。
  
# カメラ関連トピック一覧

| トピック | 中身 | 深度 | 物体認識 |
| :--- | :--- | :--- | :--- |
| `/camera_left/image_raw` | 左カメラの元画像（800×800） | なし | ◎ 使える |
| `…/compressed` | 同じ画像を圧縮したもの（通信量を減らす用） | なし | △ 画質が少し落ちる。デコードが必要 |
| `…/compressedDepth` | 「深度画像」を圧縮する用の枠 | なし（名前に注意） | ✕ |
| `…/theora` | 動画形式で圧縮したもの（遠隔の視聴向け） | なし | ✕ |
| `/camera_main/…` | メインカメラ（1台）。同じ4種類 | なし（1台では距離は測れない） | ◎ 使える |
| `/camera_right/…` | 右カメラ。左と同じ4種類 | なし | ◎ 使える |
| `/stereo_debug/disparity` | 左右から計算した距離を色にした画像 | あり（色で） | △ 確認用 |

---

## その他トピック

| トピック | 中身 |
| :--- | :--- |
| `/camera_*/camera_info` | カメラの焦点距離や画像サイズなど（画素と3次元位置を結ぶのに必須） |
| `/camera_*/parameter_descriptions`、`parameter_updates` | カメラ設定（動的に変えられる項目）の説明と更新 |
| `/camera_*/status`、`/camera_and_microphone/status` | カメラの状態 |
| `…/image_raw/mouse_click` | 画像表示ウィンドウでクリックした位置 |

> ※ ちなみに、深度情報が載っているものはないらしい。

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
