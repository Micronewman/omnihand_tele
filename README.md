# OmniHand O10 摄像头手部遥操作

本项目提供两套独立的摄像头手部重定向方案，用 MediaPipe 识别人手，再控制
OmniHand O10 的 10 个主动关节。两个方案的依赖安装和运行环境为 `EVOL_hand` Conda 环境。

## 目录

```text
mediapipe_tele/          标定解剖关节角方案，延迟低，便于调试
slsqp_retargeting_tele/  SLSQP 约束优化方案，几何一致性更好
vendor/                  OmniHand 官方模型、SDK 和其他第三方资料
README.md                本文件，快速使用说明
TECHNICAL.md             重定向原理和二次开发说明
```

更详细的算法说明见 [TECHNICAL.md](TECHNICAL.md)。

## 环境安装

```bash
cd /home/simon/EVOL/omnihand_tele

conda create -n EVOL_hand python=3.10 pip -y
conda run -n EVOL_hand python -m pip install \
  -r mediapipe_tele/requirements.txt
conda run -n EVOL_hand python -m pip install \
  -r slsqp_retargeting_tele/requirements.txt
conda run -n EVOL_hand python -m pip install \
  /home/simon/EVOL/airbotplay_teleop/sdk/omnihand_linux/omnihand-1.1.8-cp310-cp310-linux_x86_64.whl
```

如果环境已经存在，只需执行缺少的安装命令。检查依赖：

```bash
conda run --no-capture-output -n EVOL_hand python -m pip check
```

## MediaPipe 方案

### 仿真预览

```bash
cd /home/simon/EVOL/omnihand_tele
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u mediapipe_tele/webcam_hand_demo.py \
  --hand-side right
```

默认打开摄像头窗口和官方 OmniHand O10 MuJoCo 模型，不连接实体手。
关闭 MuJoCo 窗口：

```bash
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u mediapipe_tele/webcam_hand_demo.py \
  --hand-side right --no-robot-viewer
```

### 标定

运行后按 `c` 开始标定，依次完成：张开手掌、握拳、四指张开且拇指最大外展、
四指张开且拇指最大内收。每个姿势摆好后按 `Enter`，程序采集 45 帧并取中值。

标定文件按手型分开保存：

```text
mediapipe_tele/hand_calibration_right.json
mediapipe_tele/hand_calibration_left.json
```

左右手应分别标定。也可以用 `--calibration /path/to/file.json` 指定其他文件。

### 控制实体手

```bash
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u mediapipe_tele/webcam_hand_demo.py \
  --send-usb --hand-side right
```

左手将 `right` 改为 `left`。USB 串口默认自动解析，不依赖 `ttyACM0` 或 `ttyACM1`：

```bash
# 多个串口时按稳定序列号筛选
--usb-serial 207239935245

# 或显式指定设备
--usb-port /dev/ttyACM1
```

USB 初始化后会查询并显示 `product_type`、`product_model`、`dof`、序列号和版本信息。
只有 `product_type=OMNIHAND_2025` 且 `dof=10` 才会继续控制，确保连接的是 O10。
实体手默认暂停，在摄像头窗口按 `s` 开始或暂停控制，按 `q` 或 `Esc` 退出。

## SLSQP 方案

### 仿真预览

```bash
cd /home/simon/EVOL/omnihand_tele
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u slsqp_retargeting_tele/webcam_hand_demo.py \
  --hand-side right
```

左手预览：

```bash
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u slsqp_retargeting_tele/webcam_hand_demo.py \
  --hand-side left
```

关闭 MuJoCo：

```bash
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u slsqp_retargeting_tele/webcam_hand_demo.py \
  --hand-side right --no-robot-viewer
```

该方案的左右手 MuJoCo 模型均直接来自：

```text
vendor/omnihand_description-omnihandT2_1/assets/MJCF/
```

### 控制实体手

```bash
PYTHONPATH=. conda run --no-capture-output -n EVOL_hand \
  python -u slsqp_retargeting_tele/webcam_hand_demo.py \
  --send-usb --hand-side right
```

同样按 `s` 才开始发送，按 `q` 或 `Esc` 退出。USB 参数
`--usb-port`、`--usb-serial`、`--baudrate` 和 `--hand-id` 的含义与 MediaPipe 方案相同。

## 参数速查

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--hand-side {left,right}` | `right` | 选择跟踪和控制的手，同时选择左右手模型和 SDK `HandType` |
| `--camera N` | `0` | OpenCV 摄像头编号 |
| `--width` / `--height` | `640` / `480` | 摄像头采集分辨率 |
| `--robot-viewer` / `--no-robot-viewer` | 打开 | 是否显示 MuJoCo 仿真窗口 |
| `--send-usb` | 关闭 | 初始化并连接实体手 |
| `--usb-port PATH` | `auto` | 显式串口路径，或自动识别 |
| `--usb-serial SERIAL` | 无 | 多个串口时按 `/dev/serial/by-id` 名称筛选 |
| `--baudrate` | `460800` | USB 串口波特率 |
| `--hand-id` | `1` | O10 设备 ID |
| `--swap-hands` | 关闭 | 摄像头左右手标签反向时启用 |

MediaPipe 方案额外支持：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--calibration PATH` | 按手型自动选择 | 标定文件路径 |
| `--smoothing` | `0.25` | EMA 平滑系数，越大响应越快、抖动也越明显 |
| `--max-hands` | `1` | MediaPipe 最大检测手数 |

## 常用排查命令

```bash
# 查看摄像头设备
ls -l /dev/video*

# 查看 USB 总线设备
lsusb

# 查看稳定串口名称
ls -la /dev/serial/by-id
ls -l /dev/ttyACM* /dev/ttyUSB*

# 检查入口和参数是否可用
PYTHONPATH=. conda run -n EVOL_hand \
  python mediapipe_tele/webcam_hand_demo.py --help
PYTHONPATH=. conda run -n EVOL_hand \
  python slsqp_retargeting_tele/webcam_hand_demo.py --help
```

如果 `/dev/serial/by-id` 不存在且同时连接了多个串口，自动识别无法安全判断目标设备，
此时使用 `--usb-port` 指定路径。`lsusb` 用于确认 USB 总线是否枚举到设备，控制数据
通过 OmniHand SDK 的串口接口发送。
