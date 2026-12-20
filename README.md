# 物体認識に向けてだざいちゃんが色々試行錯誤している場所

見たいpyコードと同じところをクリックすると、中身が載っているのでコピペして使ってください！！


# コードまとめ

- `oreAI` : Gemini作成。メモ用！動かしてない！
- 
- `ore` : Claude編集。失敗・要確認
- `ore1` : 開始時startステータスをつけるように。Yaw-90°追加、動かない。失敗。
- `ore2` : Claude＋Gemini　改訂　Yaw-90 動かない。  
　　動かすには別タブから`rostopic pub -1 /ib2_user/start platform_msgs/UserLogic "id: 1"`が必要らしい。
- `ore3` :実際に`rostopic pub -1 /ib2_user/start platform_msgs/UserLogic "id: 1"`を入力した時に出た問題を解決したつもり。  
　　動かない。失敗。  
- `ore4` : Claudeに修正を依頼　**動いた**  
　　本当にカメラは左側しか見えていないみたい。右側カメラは右側がみれていないことがわかった　
- `ore5` : ore4を修正。`rqt_image_view`から深度を検出することにも成功。  
　　**このコードを主軸に利用していきます。**
- `ore6` :　Claude。画像データから物体の位置を座標として取得・壁との判別をつけることに成功。
- `ore7` : Gemini。Gemini移動版。**成功**

<!-- 追記用: - `名前` : メモ -->

# 自分用メモ
`curl -fsSL "https://raw.githubusercontent.com/Dazai10y/IB2-code/object_recognition/ore7.py" -o /home/nvidia/ore7.py && chmod +x /home/nvidia/ore7.py`

https://gemini.google.com/app/2e3bef723c982807?hl=ja

https://claude.ai/chat/1175933f-09a9-3a27-9942-2f45595ffaf9
