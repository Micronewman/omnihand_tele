"""标定解剖关节角重定向：MediaPipe 21 点到 OmniHand O10。"""

from __future__ import annotations

from math import acos, pi
import json
from pathlib import Path

import numpy as np


FEATURES = (
    "thumb_cmc_flexion", "thumb_mcp_flexion", "thumb_ip_flexion",
    "index_flexion", "middle_flexion", "ring_flexion", "pinky_flexion",
    "index_spread", "middle_spread", "ring_spread", "pinky_spread",
    "thumb_swing",
)

JOINTS = (
    "thumb_roll", "thumb_abad", "thumb_mcp", "index_abad", "index_pip",
    "middle_pip", "ring_abad", "ring_pip", "pinky_abad", "pinky_pip",
)
LIMITS_DEG_RIGHT = (
    (-2.0, 64.0), (-94.0, 3.0), (0.0, 48.0), (-9.0, 0.0), (0.0, 85.0),
    (0.0, 85.0), (0.0, 10.0), (0.0, 85.0), (0.0, 11.0), (0.0, 85.0),
)
LIMITS_DEG_LEFT = (
    (-64.0, 2.0), (-3.0, 94.0), (-48.0, 0.0), (0.0, 9.0), (0.0, 85.0),
    (0.0, 85.0), (-10.0, 0.0), (0.0, 85.0), (-11.0, 0.0), (0.0, 85.0),
)
LIMITS_DEG_BY_SIDE = {"left": LIMITS_DEG_LEFT, "right": LIMITS_DEG_RIGHT}

_FINGER_MCP = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
_BEND_FEATURES = (
    "thumb_cmc_flexion", "thumb_mcp_flexion", "thumb_ip_flexion",
    "index_flexion", "middle_flexion", "ring_flexion", "pinky_flexion",
)
_SPREAD_FEATURES = ("index_spread", "middle_spread", "ring_spread", "pinky_spread")


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """返回关节弯曲角：伸直约 0，完全弯曲时增大。"""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-8 or nv < 1e-8:
        raise ValueError("landmark segment is too short")
    cosine = float(np.dot(u, v) / (nu * nv))
    return pi - acos(float(np.clip(cosine, -1.0, 1.0)))


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        raise ValueError("palm frame is degenerate")
    return vector / norm


def extract_features(landmarks, handedness: str = "Right") -> dict[str, float]:
    """提取 actiontrac 风格的标定特征。"""
    points = np.asarray(landmarks, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("expected 21 finite landmarks")

    points = points - points[0]
    palm_width = np.linalg.norm(points[17] - points[5])
    if palm_width < 1e-8:
        raise ValueError("palm width is too small")

    # 掌面横轴与掌心方向构成稳定的二维坐标系。
    across = _unit(points[17] - points[5])
    palm_forward = _unit(np.mean(points[[5, 9, 13, 17]], axis=0))
    across = _unit(across - np.dot(across, palm_forward) * palm_forward)

    out = {
        # 使用拇指 MCP 附近的投影，避免指尖弯曲把外展混入弯曲。
        "thumb_swing": float(np.dot(points[2], across) / palm_width),
        "thumb_cmc_flexion": _angle(points[0], points[1], points[2]),
        "thumb_mcp_flexion": _angle(points[1], points[2], points[3]),
        "thumb_ip_flexion": _angle(points[2], points[3], points[4]),
    }
    if handedness.lower() == "left":
        out["thumb_swing"] *= -1.0

    palm_center = np.mean(points[[5, 9, 13, 17]], axis=0)
    for name, mcp in _FINGER_MCP.items():
        pip, dip = mcp + 1, mcp + 2
        # 以 PIP 处三点角作为主弯曲特征。
        out[f"{name}_flexion"] = _angle(points[mcp], points[pip], points[dip])
        out[f"{name}_spread"] = float(
            np.dot(points[mcp] - palm_center, across) / palm_width
        )
    return out


def _default_calibration() -> tuple[dict[str, float], dict[str, float], float, float]:
    """没有标定文件时提供可运行的近似量程；精确控制应重新标定。"""
    opened = {name: 0.0 for name in FEATURES}
    closed = {name: 1.35 for name in FEATURES}
    for name, value in {
        "index_spread": -0.10, "middle_spread": -0.035,
        "ring_spread": 0.035, "pinky_spread": 0.09,
    }.items():
        opened[name] = value
        closed[name] = 0.0
    opened["thumb_swing"], closed["thumb_swing"] = 0.12, -0.12
    return opened, closed, -0.12, 0.12


class O10Mapper:
    """将几何特征映射到 O10 十个主动关节，并进行 EMA 平滑。"""

    def __init__(self, profile: str | None = None, smoothing: float = 0.25,
                 hand_side: str = "right"):
        hand_side = hand_side.strip().lower()
        if hand_side not in LIMITS_DEG_BY_SIDE:
            raise ValueError("hand_side 必须是 left 或 right")
        self.hand_side = hand_side
        self.limits_deg = LIMITS_DEG_BY_SIDE[hand_side]
        self.alpha = float(np.clip(smoothing, 0.0, 1.0))
        self.last: np.ndarray | None = None
        self.profile_loaded = False
        self.open, self.closed, self.thumb_in, self.thumb_out = _default_calibration()
        if profile:
            self.profile_loaded = self.load(profile)

    @staticmethod
    def _valid_range(opened: dict[str, float], closed: dict[str, float]) -> bool:
        for name in FEATURES:
            if name == "thumb_swing":
                continue
            if name not in opened or name not in closed:
                return False
            if not np.isfinite([opened[name], closed[name]]).all():
                return False
        return True

    @staticmethod
    def _complete_ranges(opened: dict[str, float], closed: dict[str, float]) -> None:
        default_open, default_closed, _, _ = _default_calibration()
        for name in _BEND_FEATURES + _SPREAD_FEATURES:
            if abs(float(closed[name]) - float(opened[name])) <= 1e-4:
                opened[name] = default_open[name]
                closed[name] = default_closed[name]

    @property
    def calibrated(self) -> bool:
        return self._valid_range(self.open, self.closed) and abs(self.thumb_out - self.thumb_in) > 1e-4

    def load(self, profile: str) -> bool:
        """加载本方案的 profile；旧版 profile 会被忽略而不会误用。"""
        try:
            data = json.loads(Path(profile).read_text(encoding="utf-8"))
            if data.get("schema_version") != 2 or data.get("method") != "calibrated_anatomical_angle":
                return False
            profile_side = data.get("side")
            if profile_side is not None and str(profile_side).lower() != self.hand_side:
                return False
            opened = {k: float(v) for k, v in data["open"].items()}
            closed = {k: float(v) for k, v in data["fist"].items()}
            thumb_in, thumb_out = float(data["thumb_in"]), float(data["thumb_out"])
            if not self._valid_range(opened, closed) or abs(thumb_out - thumb_in) <= 1e-4:
                return False
            self._complete_ranges(opened, closed)
            self.open, self.closed = opened, closed
            self.thumb_in, self.thumb_out = thumb_in, thumb_out
            return True
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return False

    def save(self, profile: str) -> None:
        data = {
            "schema_version": 2,
            "method": "calibrated_anatomical_angle",
            "side": self.hand_side,
            "open": self.open,
            "fist": self.closed,
            "thumb_in": self.thumb_in,
            "thumb_out": self.thumb_out,
        }
        Path(profile).write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")

    def set_calibration(self, opened: dict[str, float], closed: dict[str, float],
                        thumb_in: float, thumb_out: float) -> None:
        if not self._valid_range(opened, closed) or abs(thumb_out - thumb_in) <= 1e-4:
            raise ValueError("标定量程无效")
        opened, closed = dict(opened), dict(closed)
        self._complete_ranges(opened, closed)
        self.open, self.closed = opened, closed
        self.thumb_in, self.thumb_out = float(thumb_in), float(thumb_out)
        self.last = None

    @staticmethod
    def _ratio(value: float, start: float, end: float) -> float:
        if abs(end - start) <= 1e-6:
            return 0.0
        return float(np.clip((value - start) / (end - start), 0.0, 1.0))

    def map(self, landmarks, handedness: str = "Right") -> list[float]:
        features = extract_features(landmarks, handedness)
        bend = {
            name: self._ratio(features[name], self.open[name], self.closed[name])
            for name in ("thumb_cmc_flexion", "thumb_mcp_flexion", "thumb_ip_flexion",
                         "index_flexion", "middle_flexion", "ring_flexion", "pinky_flexion")
        }
        spread = {
            name: self._ratio(features[name], self.closed[name], self.open[name])
            for name in ("index_spread", "middle_spread", "ring_spread", "pinky_spread")
        }
        thumb_swing = self._ratio(features["thumb_swing"], self.thumb_in, self.thumb_out)
        normalized = [
            bend["thumb_cmc_flexion"], thumb_swing,
            0.5 * (bend["thumb_mcp_flexion"] + bend["thumb_ip_flexion"]),
            spread["index_spread"], bend["index_flexion"], bend["middle_flexion"],
            spread["ring_spread"], bend["ring_flexion"], spread["pinky_spread"],
            bend["pinky_flexion"],
        ]
        # 左手官方 O10 MJCF 是右手的镜像：拇指三个主动关节的
        # “张开/内收”语义方向与数值最小到最大的方向相反。
        # 只改变归一化方向，保留官方量程数值本身，左右手标定仍可共用同一算法。
        if self.hand_side == "left":
            normalized[0] = 1.0 - normalized[0]
            normalized[1] = 1.0 - normalized[1]
            normalized[2] = 1.0 - normalized[2]
        values = np.asarray([
            (lo + value * (hi - lo)) * pi / 180.0
            for value, (lo, hi) in zip(normalized, self.limits_deg)
        ], dtype=float)
        if self.last is not None:
            values = (1.0 - self.alpha) * self.last + self.alpha * values
        self.last = values
        return values.tolist()
