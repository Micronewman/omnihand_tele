"""MediaPipe 摄像头遥操作：标定解剖关节角重定向到 OmniHand O10。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

from o10_mapper import FEATURES, O10Mapper, extract_features


USB_BY_ID_DIR = Path("/dev/serial/by-id")


def _validate_o10(output) -> None:
    """读取设备身份并确认连接的是 OmniHand O10。"""
    from omnihand import ProductType

    product_type = output.get_product_type()
    vendor = output.get_vendor_info()
    try:
        product_type_value = int(product_type)
    except (TypeError, ValueError):
        product_type_value = -1
    try:
        product_type_name = ProductType(product_type_value).name
    except (TypeError, ValueError):
        product_type_name = str(product_type)
    product_model = str(getattr(vendor, "product_model", "未知"))
    dof = int(getattr(vendor, "dof", -1))
    serial = str(getattr(vendor, "product_seq_num", "未知"))
    hardware = str(getattr(vendor, "hardware_version", "未知"))
    software = str(getattr(vendor, "software_version", "未知"))
    print(
        f"设备信息：product_type={product_type_name}，product_model={product_model}，"
        f"dof={dof}，序列号={serial}，固件={software}，硬件={hardware}",
        flush=True,
    )
    if product_type_value != int(ProductType.OMNIHAND_2025) or dof != 10:
        raise RuntimeError(
            "连接的设备不是 OmniHand O10："
            f"product_type={product_type_name}，product_model={product_model}，dof={dof}"
        )


def _resolve_usb_port(port: str, serial: str | None = None) -> str:
    """通过稳定的 by-id 标识解析 O10 USB 设备。"""
    if port != "auto":
        return str(Path(port).expanduser())
    candidates = sorted(path for path in USB_BY_ID_DIR.glob("usb-*") if path.exists())
    if serial:
        candidates = [path for path in candidates if serial in path.name]
    # 优先使用包含 STM32/OmniHand/CDC 标识的 by-id 链接，避免挑到机械臂适配器。
    preferred = [path for path in candidates if any(token in path.name.lower()
                for token in ("stm", "omni", "cdc", "virtual_comport"))]
    if len(preferred) == 1:
        return str(preferred[0])
    if len(candidates) == 1:
        return str(candidates[0])

    # 某些系统未启用 udev 的 by-id 链接，只有一个串口时仍可自动识别。
    fallback = sorted(Path("/dev").glob("ttyACM*")) + sorted(Path("/dev").glob("ttyUSB*"))
    if len(fallback) == 1 and not candidates:
        return str(fallback[0])
    visible = preferred or candidates or fallback
    if not visible:
        detail = f"，序列号为 {serial}" if serial else ""
        raise RuntimeError(
            f"找不到 OmniHand USB 设备{detail}。请确认 USB 线已连接，并检查 ls -l /dev/ttyACM* /dev/ttyUSB*"
        )
    devices = "\n  ".join(str(path) for path in visible)
    raise RuntimeError(f"找到多个可能的 USB 串口，请使用 --usb-serial 或 --usb-port 选择：\n  {devices}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediaPipe 标定解剖关节角重定向到 OmniHand O10")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV 摄像头编号，默认为 0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-hands", type=int, default=1)
    parser.add_argument(
        "--robot-viewer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否打开 MuJoCo 仿真窗口（默认打开，可用 --no-robot-viewer 关闭）",
    )
    parser.add_argument("--calibration", default=None, help="标定文件路径")
    parser.add_argument("--smoothing", type=float, default=0.25, help="EMA 平滑系数，默认为 0.25")
    parser.add_argument("--send-usb", action="store_true", help="通过 USB 控制实体 O10")
    parser.add_argument("--usb-port", default="auto", help="串口路径，或 auto（默认按 USB 标识自动识别）")
    parser.add_argument("--usb-serial", default=None, help="多个设备时用于选择实体手的 USB 序列号")
    parser.add_argument("--baudrate", type=int, default=460800)
    parser.add_argument("--hand-id", type=int, default=1)
    parser.add_argument(
        "--hand-side", choices=("left", "right"), default="right",
        help="控制/跟踪左手或右手，默认为 right",
    )
    parser.add_argument("--swap-hands", action="store_true", help="左右手标签取反")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        import cv2
        import mediapipe as mp
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        print("缺少依赖，请在 EVOL_hand 中安装 requirements.txt", file=sys.stderr)
        print(exc, file=sys.stderr)
        return 2

    demo_dir = Path(__file__).resolve().parent
    if args.calibration:
        profile_path = Path(args.calibration).expanduser()
        save_profile_path = profile_path
    else:
        profile_path = demo_dir / f"hand_calibration_{args.hand_side}.json"
        save_profile_path = profile_path
    mapper = O10Mapper(str(profile_path), smoothing=args.smoothing, hand_side=args.hand_side)
    if profile_path.exists() and not mapper.profile_loaded:
        print(f"标定文件不是本方案格式，将使用默认量程：{profile_path}", flush=True)
    elif mapper.profile_loaded:
        print(f"已加载标定文件：{profile_path}", flush=True)

    output = None
    control_enabled = False
    if args.send_usb:
        from omnihand import HandType, OmniHand2025

        usb_port = _resolve_usb_port(args.usb_port, args.usb_serial)
        output = OmniHand2025.create_hand_by_usb(
            hand_type=HandType.LEFT if args.hand_side == "left" else HandType.RIGHT,
            hand_device_id=args.hand_id,
            uart_port=usb_port,
            baudrate=args.baudrate,
        )
        if not output.init():
            raise RuntimeError("OmniHand USB 初始化失败")
        _validate_o10(output)
        print(f"O10 USB 输出已启用：{usb_port}", flush=True)
    else:
        print("仅预览模式：不会控制实体手；控制实体手时请添加 --send-usb", flush=True)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        print(f"无法打开摄像头 {args.camera}", file=sys.stderr)
        if output:
            close = getattr(output, "close", None)
            if close:
                close()
        return 1
    print(f"摄像头 {args.camera} 已打开，开始读取画面", flush=True)

    viewer = None
    sim_hand_model = None
    sim_actuator_indices = None
    if args.robot_viewer:
        project_root = demo_dir.parent
        slsqp_root = project_root / "slsqp_retargeting_tele"
        sys.path.insert(0, str(slsqp_root / "vendor"))
        from somehand.infrastructure.hand_model import HandModel
        from somehand.runtime.viewer_async import AsyncRobotHandVisualizer

        model_path = project_root / "vendor" / "omnihand_description-omnihandT2_1" / "assets" / "MJCF" / f"omnihand_{args.hand_side}.xml"
        sim_hand_model = HandModel(str(model_path))
        sim_actuator_indices = sim_hand_model.get_actuator_qpos_indices()
        viewer = AsyncRobotHandVisualizer(
            str(model_path),
            window_title="OmniHand O10 MuJoCo",
        )

    hands_api = mp.solutions.hands
    drawing = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    window_name = "OmniHand Teleop"
    # 按摄像头实际帧尺寸显示，避免 Qt 将窗口放大后产生大面积留白。
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    try:
        ui_font = ImageFont.truetype(font_path, 25)
        small_font = ImageFont.truetype(font_path, 20)
    except OSError:
        ui_font = small_font = ImageFont.load_default()

    stage_names = ("张开手掌", "握拳", "拇指最大外展（四指张开）", "拇指最大内收（四指张开）")
    calibrating = False
    collecting = False
    stage = 0
    samples: list[dict[str, float]] = []
    poses: dict[int, dict[str, float]] = {}
    last_print = 0.0

    def draw_ui(frame, line1: str, line2: str) -> None:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        draw.text((16, 8), line1, font=ui_font, fill=(40, 220, 80), stroke_width=1, stroke_fill=(0, 0, 0))
        draw.text((16, 40), line2, font=small_font, fill=(40, 220, 80), stroke_width=1, stroke_fill=(0, 0, 0))
        frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    def finish_calibration() -> None:
        nonlocal calibrating, collecting, mapper
        opened, closed = poses[0], poses[1]
        thumb_out, thumb_in = poses[2]["thumb_swing"], poses[3]["thumb_swing"]
        mapper.set_calibration(opened, closed, thumb_in, thumb_out)
        mapper.save(str(save_profile_path))
        calibrating = collecting = False
        print(f"标定完成，已保存：{save_profile_path}", flush=True)

    try:
        with hands_api.Hands(
            static_image_mode=False,
            max_num_hands=max(1, args.max_hands),
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.60,
        ) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("摄像头读取失败", file=sys.stderr)
                    break
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                text = "未检测到手"
                if calibrating:
                    text = f"标定：{stage_names[stage]} | {'采集中' if collecting else '按 Enter 采集'}"

                if result.multi_hand_landmarks:
                    hand_landmarks = None
                    handedness = args.hand_side.title()
                    for index, candidate in enumerate(result.multi_hand_landmarks):
                        candidate_side = "Right"
                        if result.multi_handedness and index < len(result.multi_handedness):
                            candidate_side = result.multi_handedness[index].classification[0].label
                        if args.swap_hands:
                            candidate_side = "Left" if candidate_side == "Right" else "Right"
                        if candidate_side.lower() == args.hand_side:
                            hand_landmarks = candidate
                            handedness = candidate_side
                            break
                    if hand_landmarks is not None:
                        points = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                        try:
                            features = extract_features(points, handedness)
                            if calibrating and collecting:
                                samples.append(features)
                                if len(samples) >= 45:
                                    poses[stage] = {name: median(item[name] for item in samples) for name in FEATURES}
                                    print(f"标定阶段 {stage + 1}/4 完成", flush=True)
                                    samples.clear()
                                    collecting = False
                                    if stage == 3:
                                        finish_calibration()
                                    else:
                                        stage += 1
                            angles = mapper.map(points, handedness)
                            if viewer is not None:
                                sim_qpos = sim_hand_model.get_qpos()
                                sim_qpos[sim_actuator_indices] = np.asarray(angles, dtype=float)
                                sim_hand_model.apply_mimic_constraints(sim_qpos)
                                viewer.update(sim_qpos)
                            if output and control_enabled:
                                output.set_all_active_joint_angles([float(value) for value in angles])
                            now = time.monotonic()
                            if now - last_print > 0.5:
                                print("O10 弧度：", " ".join(f"{value:+.3f}" for value in angles), flush=True)
                                last_print = now
                            text = f"跟踪中（{handedness}）"
                        except ValueError:
                            text = "跟踪中（手部几何无效）"
                        drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            hands_api.HAND_CONNECTIONS,
                            landmark_drawing_spec=styles.get_default_hand_landmarks_style(),
                            connection_drawing_spec=styles.get_default_hand_connections_style(),
                        )

                if calibrating:
                    text = f"标定 {stage + 1}/4：{stage_names[stage]} | {'采集中' if collecting else '按 Enter 开始'}"
                elif output:
                    text = f"{text} | 实体手{'控制中' if control_enabled else '已暂停'}"
                else:
                    text = f"{text} | 仅预览"
                controls = "c：开始标定  Enter：采集  s：开始/暂停实体手  q/Esc：退出"
                draw_ui(frame, f"MediaPipe 手部骨架 | {text}", controls)
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("c") and not calibrating:
                    calibrating, stage, collecting = True, 0, False
                    poses.clear()
                    samples.clear()
                    print(f"开始标定：{stage_names[0]}，摆好姿势后按 Enter", flush=True)
                elif key in (10, 13) and calibrating and not collecting:
                    collecting = True
                    samples.clear()
                    print(f"采集 {stage_names[stage]}（45 帧）...", flush=True)
                elif key == ord("s") and output and not calibrating:
                    control_enabled = not control_enabled
                    print("实体手控制已开始" if control_enabled else "实体手控制已暂停", flush=True)
                elif key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if viewer is not None:
            viewer.close()
        if output:
            close = getattr(output, "close", None)
            if close:
                close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
