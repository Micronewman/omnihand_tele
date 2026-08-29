# SLSQP 约束重定向遥操作

这是从 SomeHand 0.3.0 提取的独立 OmniHand O10 遥操作方案。它使用 MediaPipe Tasks
跟踪 21 个手部关键点，然后对每一帧使用 SciPy SLSQP 求解 MuJoCo 运动学约束问题。

左右手仿真均直接使用本项目 `vendor/omnihand_description-omnihandT2_1/assets/MJCF`
中的官方 OmniHand 模型；SomeHand 只提供重定向求解代码，不提供运行时手模型。

与 `mediapipe_tele` 不同，本方案不会直接把少量关键点角度转换成 O10 关节角度，而是在
MJCF 关节限制下，最小化机器人与人手的手指方向和指尖距离误差，然后进行时间和输出平滑。

## 方法流程

```text
摄像头
  -> MediaPipe Tasks 世界坐标关键点和左右手识别
  -> 手掌坐标系归一化和时间滤波
  -> 手指方向向量及指尖距离目标
  -> MuJoCo 雅可比矩阵和 SciPy SLSQP 约束优化
  -> 16 个 MJCF qpos（包含 6 个 mimic 关节）
  -> 10 个 O10 执行器角度
  -> 可选的 OmniHand USB 输出
```

运行时代码提取自 SomeHand 修订版本
`c4525805a82d1d6991bbed3ef74923f5d86d23b6`。详见 `THIRD_PARTY.md` 和
`third_party_licenses/SOMEHAND_APACHE_2.0.txt`。

## 环境

本方案的依赖安装和运行环境为 `EVOL_hand`。

```bash
cd /home/simon/EVOL/omnihand_tele
conda run -n EVOL_hand python -m pip install \
  -r slsqp_retargeting_tele/requirements.txt
conda run -n EVOL_hand python -m pip install \
  /home/simon/EVOL/airbotplay_teleop/sdk/omnihand_linux/omnihand-1.1.8-cp310-cp310-linux_x86_64.whl
```

## 仿真预览

预览模式打开摄像头和 MuJoCo 机械手查看器，实体手初始化由 `--send-usb` 参数控制：

```bash
conda run --no-capture-output -n EVOL_hand \
  python -u slsqp_retargeting_tele/webcam_hand_demo.py
```

仿真窗口默认打开，使用 `--no-robot-viewer` 可以只保留摄像头窗口。如果 MediaPipe 把
操作者的右手识别为左手，请添加 `--swap-hands`。

使用 `--hand-side right` 或 `--hand-side left` 选择目标手，默认是右手。该参数会同时选择
MediaPipe 目标手、SLSQP 配置、MuJoCo 模型以及 USB 的 `HandType`。

## 控制实体 O10

```bash
conda run --no-capture-output -n EVOL_hand \
python -u slsqp_retargeting_tele/webcam_hand_demo.py \
  --send-usb --hand-side right
```

控制左手时改为 `--hand-side left`。USB 初始化成功后，程序会自动查询并显示
`product_type`、`product_model`、`dof`、序列号和固件版本，并且只允许
`product_type=OMNIHAND_2025` 且 `dof=10` 的 OmniHand O10 进入控制流程；不符合时会直接停止。

USB 设备优先通过 `/dev/serial/by-id` 自动解析，不受 `ttyACM0` 或 `ttyACM1` 设备编号影响。
如果系统没有 `by-id` 目录且只连接了一个串口，也会自动回退到该串口。存在多个设备时，
请传入实体手的稳定序列号，例如 `--usb-serial 207239935245`，或显式指定 `--usb-port`。

指定 `--send-usb` 后，检测到目标手会计算并显示原始 SomeHand 重定向结果，但必须按 `s`
才开始发送实体手，再按一次 `s` 可暂停发送。USB 适配器没有目标裁剪、反馈轮询或退出姿态
指令。窗口状态会显示已经发送的 USB 控制帧数量。按 `q` 或 `Esc` 退出。
