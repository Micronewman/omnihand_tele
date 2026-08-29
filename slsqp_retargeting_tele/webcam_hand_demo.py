"""Webcam teleoperation using SomeHand's SLSQP constraint retargeting."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))

from somehand.application import RetargetingEngine  # noqa: E402
from somehand.domain import HandFrame  # noqa: E402
from somehand.hand_detector import HandDetector  # noqa: E402
from somehand.runtime.viewer_async import AsyncRobotHandVisualizer  # noqa: E402


LANDMARKER_PATH = ROOT / "assets" / "models" / "hand_landmarker.task"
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MediaPipe Tasks + MuJoCo/SLSQP 重定向到 OmniHand O10"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--swap-hands", action="store_true", help="对调 MediaPipe 左右手标签")
    parser.add_argument(
        "--robot-viewer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="显示重定向后的 MuJoCo 手模型（默认打开）",
    )
    parser.add_argument("--send-usb", action="store_true", help="连接并控制实体 O10")
    parser.add_argument("--usb-port", default="auto", help="串口路径，或 auto（默认自动识别）")
    parser.add_argument("--usb-serial", default=None, help="多个设备时用于选择 USB 序列号")
    parser.add_argument("--baudrate", type=int, default=460800)
    parser.add_argument("--hand-id", type=int, default=1)
    parser.add_argument(
        "--hand-side", choices=("left", "right"), default="right",
        help="控制/跟踪左手或右手，默认为 right",
    )
    return parser


def _resolve_usb_port(port: str, serial: str | None = None) -> str:
    if port != "auto":
        return str(Path(port).expanduser())

    candidates = sorted(path for path in USB_BY_ID_DIR.glob("usb-*") if path.exists())
    if serial:
        candidates = [path for path in candidates if serial in path.name]
    preferred = [path for path in candidates if any(token in path.name.lower()
                for token in ("stm", "omni", "cdc", "virtual_comport"))]
    if len(preferred) == 1:
        return str(preferred[0])
    if len(candidates) == 1:
        return str(candidates[0])
    fallback = sorted(Path("/dev").glob("ttyACM*")) + sorted(Path("/dev").glob("ttyUSB*"))
    if len(fallback) == 1 and not candidates:
        return str(fallback[0])
    visible = preferred or candidates or fallback
    if not visible:
        detail = f"，序列号为 {serial}" if serial else ""
        raise RuntimeError(f"找不到 OmniHand USB 设备{detail}，请检查 USB 连接和 /dev/ttyACM* /dev/ttyUSB*")
    devices = "\n  ".join(str(path) for path in visible)
    raise RuntimeError(f"找到多个可能的 USB 串口，请使用 --usb-serial 或 --usb-port 选择：\n  {devices}")


def _draw_status(frame: np.ndarray, status: str, angles: np.ndarray | None,
                 ui_font, small_font) -> None:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    draw.text((16, 8), status, font=ui_font, fill=(40, 220, 80), stroke_width=1, stroke_fill=(0, 0, 0))
    draw.text((16, 40), "s：开始/暂停实体手  q/Esc：退出", font=small_font,
              fill=(40, 220, 80), stroke_width=1, stroke_fill=(0, 0, 0))
    if angles is not None:
        values = " ".join(f"{value:+.2f}" for value in angles)
        draw.text((16, 72), values, font=small_font, fill=(60, 210, 240),
                  stroke_width=1, stroke_fill=(0, 0, 0))
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main() -> int:
    args = _parser().parse_args()
    config_path = ROOT / "configs" / "retargeting" / args.hand_side / f"omnihand_{args.hand_side}.yaml"
    engine = RetargetingEngine.from_config_path(str(config_path), input_type="webcam")
    actuator_indices = engine.hand_model.get_actuator_qpos_indices()
    detector = HandDetector(
        model_path=str(LANDMARKER_PATH),
        # 入口只控制一个显式选择的手，单手模式可减少 MediaPipe 推理开销。
        num_hands=1,
        target_hand=args.hand_side,
        swap_handedness=args.swap_hands,
    )

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        detector.close()
        print(f"Cannot open camera index {args.camera}", file=sys.stderr)
        return 1
    window_name = "OmniHand Teleop"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    try:
        ui_font = ImageFont.truetype(font_path, 25)
        small_font = ImageFont.truetype(font_path, 20)
    except OSError:
        ui_font = small_font = ImageFont.load_default()

    viewer = None
    output = None
    output_initialized = False
    control_enabled = False
    last_print = 0.0
    sent_frames = 0
    try:
        if args.robot_viewer:
            viewer = AsyncRobotHandVisualizer(
                engine.hand_model.mjcf_path,
                window_title="OmniHand O10 MuJoCo",
            )

        if args.send_usb:
            from omnihand import HandType, OmniHand2025

            usb_port = _resolve_usb_port(args.usb_port, args.usb_serial)
            output = OmniHand2025.create_hand_by_usb(
                hand_type=HandType.LEFT if args.hand_side == "left" else HandType.RIGHT,
                hand_device_id=args.hand_id,
                uart_port=usb_port,
                baudrate=args.baudrate,
            )
            output.set_request_interval(0)
            if not output.init():
                raise RuntimeError("OmniHand USB init failed")
            _validate_o10(output)
            output_initialized = True
            print(f"O10 connected on {usb_port}", flush=True)
            print("实体手已连接，按 s 开始或暂停控制", flush=True)
        else:
            print("仅预览模式：不会控制实体手；控制实体手时请添加 --send-usb", flush=True)

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed", file=sys.stderr)
                break

            detections = detector.detect_all(frame)
            detection = next((item for item in detections if item.hand_side == args.hand_side), None)
            angles = None
            tracking = detection is not None
            if detection is not None:
                result = engine.process(
                    HandFrame(
                        landmarks_3d=detection.landmarks_3d,
                        landmarks_2d=detection.landmarks_2d,
                        hand_side=detection.hand_side,
                    )
                )
                angles = np.asarray(result.qpos[actuator_indices], dtype=np.float64)
                frame = detector.draw_landmarks(frame, detection)
                if viewer is not None:
                    viewer.update(result.qpos)
                if output_initialized and control_enabled:
                    output.set_all_active_joint_angles([float(value) for value in angles])
                    sent_frames += 1

                now = time.monotonic()
                if now - last_print >= 0.5:
                    print("O10 rad:", " ".join(f"{value:+.3f}" for value in angles), flush=True)
                    last_print = now
            if output_initialized:
                mode = f"实体手{'控制中' if control_enabled else '已暂停'} 已发送={sent_frames}"
            else:
                mode = "仅预览"
            side_label = "左手" if args.hand_side == "left" else "右手"
            status = f"SLSQP 重定向 | {'跟踪' + side_label if tracking else '未检测到' + side_label} | {mode}"
            display_frame = cv2.flip(frame, 1)
            _draw_status(display_frame, status, angles, ui_font, small_font)
            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and output_initialized:
                control_enabled = not control_enabled
                print("实体手控制已开始" if control_enabled else "实体手控制已暂停", flush=True)
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
        if viewer is not None:
            viewer.close()
        if output is not None:
            close = getattr(output, "close", None)
            if close:
                close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
