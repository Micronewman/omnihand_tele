# 标定解剖关节角重定向遥操作

这个方案直接使用 MediaPipe Hands 的 21 个关键点计算手部几何特征，再映射为
OmniHand O10 的 10 个主动关节。方法参考 `refer/actiontrac.py`，核心是：

- 以三点夹角计算拇指 CMC/MCP/IP 和四指 PIP 的弯曲量；
- 以掌面横轴投影计算拇指外展和四指张合；
- 使用“张开、握拳、拇指外展、拇指内收”四阶段中值标定；
- 对最终关节角使用 EMA 平滑，减少摄像头抖动带来的跳变。

## 安装

```bash
conda create -n EVOL_hand python=3.10 pip -y
conda run -n EVOL_hand python -m pip install -r mediapipe_tele/requirements.txt
conda run -n EVOL_hand python -m pip install \
  /home/simon/EVOL/airbotplay_teleop/sdk/omnihand_linux/omnihand-1.1.8-cp310-cp310-linux_x86_64.whl
```

本方案的依赖安装和运行环境为 `EVOL_hand`。

## 仿真预览

```bash
cd /home/simon/EVOL/omnihand_tele
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u mediapipe_tele/webcam_hand_demo.py
```

默认同时打开摄像头和 MuJoCo O10 仿真窗口，但不连接实体手。按 `q` 或 `Esc` 退出，使用
`--camera 1` 可以选择其他摄像头，使用 `--smoothing 0.15` 可以降低平滑延迟。使用
`--no-robot-viewer` 可以关闭 MuJoCo 仿真窗口。

默认摄像头分辨率为 `640x480`，窗口会按实际画面自动适配；需要更高分辨率时可传入
`--width` 和 `--height`。

启动参数 `--hand-side right` 或 `--hand-side left` 用于选择要跟踪和控制的手，默认是右手。
左右手使用不同的 O10 关节符号、MuJoCo 模型和标定文件。`--swap-hands` 仅在摄像头左右
标签与实际画面相反时使用。

这条命令中，`cd` 进入项目目录，`PYTHONPATH=.` 允许程序导入本项目代码，
`conda run -n EVOL_hand` 表示使用 `EVOL_hand` 环境；未添加 `--send-usb` 时，运行模式为
摄像头和仿真预览。启动后终端应显示“摄像头已打开”。
如果窗口没有画面，可以先检查 `ls -l /dev/video*`，再依次尝试 `--camera 1`、
`--camera 2` 等编号。

## 标定

首次使用或更换摄像头位置后建议重新标定。运行程序后按 `c`，按照窗口提示依次完成：

1. 张开手掌；
2. 握紧拳头；
3. 四指张开，拇指向外达到最大位置；
4. 四指张开，拇指向掌心达到最大位置。

每个姿势摆好后按一次 `Enter`，程序会自动采集 45 帧并使用中值。标定结果保存到
`mediapipe_tele/hand_calibration_right.json` 或 `mediapipe_tele/hand_calibration_left.json`。
左右手需要分别标定；重新按 `c` 即可生成对应手型的新文件。

## 控制实体 O10

```bash
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
python -u mediapipe_tele/webcam_hand_demo.py \
  --send-usb --hand-side right
```

控制左手时改为 `--hand-side left`。USB 初始化成功后，程序会自动查询并显示
`product_type`、`product_model`、`dof`、序列号和固件版本，并且只允许
`product_type=OMNIHAND_2025` 且 `dof=10` 的 OmniHand O10 进入控制流程；不符合时会直接停止。

USB 模式优先通过稳定的 `/dev/serial/by-id` 自动识别设备，不依赖设备名是 `ttyACM0` 还是
`ttyACM1`。如果系统没有 `by-id` 目录且只连接了一个串口，也会自动回退到该串口；如果
同时连接了机械臂和实体手，请使用稳定序列号或显式串口路径。多个匹配设备时可以指定序列号：

```bash
--usb-serial 207239935245
```

也可以使用 `--usb-port /dev/ttyACM1` 显式指定串口。指定 `--send-usb` 后，检测到手部
会计算并显示关节角，但必须按 `s` 才开始发送实体手，再按一次 `s` 可暂停发送。使用
`--swap-hands` 可以对调 MediaPipe 识别到的左右手标签。
