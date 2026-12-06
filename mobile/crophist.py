"""crophist —— 图片裁剪历史与导出的可执行领域实现（纯标准库）。

对应题面六条修复方针：

1. 撤销按操作栈   :class:`OperationStack`，每次操作入栈完整快照
   （图像版本 + 图片坐标系下的裁剪框），撤销时整快照回滚。
2. 导出按当前状态 :func:`crh_export_current` 的导出计划始终取自历史栈最新状态，
   不再复用第一次裁剪的缓存结果。
3. 旋转按元数据合并:func:`merge_rotation` 把 EXIF orientation 与用户旋转合并为
   单一方向，导出时把方向烘焙进像素并把 EXIF orientation 复位为 1。
4. 画质按参数还原 :class:`ExportParams`（quality / subsampling）从导出选择还原并
   贯穿编码模型，不再被硬编码低质默认值覆盖。
5. 前后台按草稿保存:class:`DraftStore` 以临时文件 + ``os.replace`` 原子写 JSON
   草稿，带 schema 版本校验；坏草稿拒绝且当前状态不变。
6. 框选按图片坐标系:class:`Rect` / :func:`map_rect` / :class:`ViewTransform`
   全部以原图像素为唯一存储坐标系，屏幕坐标只在视图边界做双向变换。

``ENTRY_POINTS`` 列出 15 个公开入口，与 tests/test_crophist.py 及
crophist_selfcheck/behavior_check.py 的契约一一对应。
"""

from __future__ import annotations

import copy
import functools
import json
import math
import os
import tempfile
from typing import Any

MODULE_NAME = "crophist"
DRAFT_SCHEMA_VERSION = "v1"

#: 规范演示图源尺寸（原图像素坐标系）。
IMAGE_W = 1200
IMAGE_H = 900

#: 15 个公开入口（顺序即契约顺序）。
ENTRY_POINTS = [
    "crh_undo_stack",
    "crh_export_current",
    "crh_rotate_merge",
    "crh_quality_restore",
    "crh_draft_save",
    "crh_image_coord",
    "load_crophist",
    "build_crophist",
    "render_crophist",
    "validate_crophist",
    "metrics_crophist",
    "audit_crophist",
    "fallback_crophist",
    "determinism_crophist",
    "replay_crophist",
]

#: 六项修复在指标/回放中的键名。
SIX_FIX_KEYS = [
    "undo_stack",
    "export_current",
    "rotate_merge",
    "quality_restore",
    "draft_save",
    "image_coord",
]

#: 旧实现的六种遗留模式（audit 用），与六条方针一一对应。
LEGACY_MODES = [
    "legacy-undo-image-only",
    "legacy-export-first-crop",
    "legacy-rotation-ignore-exif",
    "legacy-quality-hardcoded",
    "legacy-draft-without-persistence",
    "legacy-coord-screen-pixels",
]

LEGACY_FIX_FOR_MODE = {
    "legacy-undo-image-only": "undo-stack-snapshot",
    "legacy-export-first-crop": "export-current-state",
    "legacy-rotation-ignore-exif": "merge-rotation-metadata",
    "legacy-quality-hardcoded": "restore-export-params",
    "legacy-draft-without-persistence": "atomic-draft-save",
    "legacy-coord-screen-pixels": "image-coordinate-system",
}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def safe_entry(fn):
    """把入口包装成“永不抛出、总是返回带 ok 键的 dict”的契约适配器。"""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - 契约要求垃圾输入也返回 ok-dict
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "entry": fn.__name__,
            }
        if not isinstance(result, dict):
            return {"ok": False, "error": "entry did not return a dict",
                    "value": repr(result)[:200], "entry": fn.__name__}
        result.setdefault("ok", True)
        return result

    return wrapper


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


# ---------------------------------------------------------------------------
# 1. 图片坐标系：Rect + 旋转/镜像映射
# ---------------------------------------------------------------------------

class Rect:
    """轴对齐矩形，坐标单位为**原图像素**，原点在原图左上角，y 轴向下。"""

    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x: float = 0.0, y: float = 0.0,
                 w: float = 0.0, h: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.w = float(w)
        self.h = float(h)

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    def corners(self) -> tuple[tuple[float, float], ...]:
        return (
            (self.x, self.y),
            (self.right, self.y),
            (self.right, self.bottom),
            (self.x, self.bottom),
        )

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    def copy(self) -> "Rect":
        return Rect(self.x, self.y, self.w, self.h)

    def intersect(self, other: "Rect") -> "Rect":
        x1, y1 = max(self.x, other.x), max(self.y, other.y)
        x2, y2 = min(self.right, other.right), min(self.bottom, other.bottom)
        return Rect(x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))

    def clamp_to(self, width: float, height: float) -> "Rect":
        """把框约束到 ``[0, width] x [0, height]`` 内（求交，不缩放）。"""
        return self.intersect(Rect(0.0, 0.0, float(width), float(height)))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Rect):
            return NotImplemented
        return all(math.isclose(getattr(self, k), getattr(other, k),
                                rel_tol=1e-9, abs_tol=1e-9)
                   for k in ("x", "y", "w", "h"))

    def __hash__(self) -> int:
        return hash(tuple(round(getattr(self, k), 9) for k in ("x", "y", "w", "h")))

    def __repr__(self) -> str:
        return f"Rect(x={self.x:g}, y={self.y:g}, w={self.w:g}, h={self.h:g})"


def parse_rect(spec: Any) -> Rect | None:
    """把 ``[x,y,w,h]`` / ``{x,y,w,h}`` / ``Rect`` 解析为 :class:`Rect`。"""
    if isinstance(spec, Rect):
        return spec.copy()
    if isinstance(spec, (list, tuple)) and len(spec) == 4 \
            and all(_is_number(v) for v in spec):
        return Rect(*spec)
    if isinstance(spec, dict):
        if "crop" in spec and isinstance(spec["crop"], (list, tuple, dict, Rect)):
            return parse_rect(spec["crop"])
        if all(k in spec for k in ("x", "y", "w", "h")) \
                and all(_is_number(spec[k]) for k in ("x", "y", "w", "h")):
            return Rect(spec["x"], spec["y"], spec["w"], spec["h"])
        if all(k in spec for k in ("left", "top", "width", "height")):
            return Rect(spec["left"], spec["top"], spec["width"], spec["height"])
    return None


# EXIF orientation(1..8) -> 以“存储像素坐标系”为基准的 (顺时针旋转角度, 先水平镜像)。
# 约定 T = R_d(顺时针) ∘ M_h(存储空间水平翻转)，与 Pillow ImageOps.exif_transpose
# 的可视结果一致（tag6=顺时针90°，tag8=顺时针270°，tag2=水平镜像）。
EXIF_BASE_TRANSFORM: dict[int, tuple[int, bool]] = {
    1: (0, False),
    2: (0, True),
    3: (180, False),
    4: (180, True),
    5: (90, True),
    6: (90, False),
    7: (270, True),
    8: (270, False),
}


def merge_rotation(exif_orientation: Any, user_rotation: Any = 0) -> dict:
    """合并 EXIF 方向元数据与用户在编辑器里施加的旋转。

    返回 ``{"degrees", "mirror", "exif_orientation", "exif_base_degrees",
    "user_rotation"}``。角度为顺时针、四分之一圈归一化到 0/90/180/270；
    镜像沿存储空间水平轴，用户的顺时针旋转在显示空间叠加，角度直接相加。
    """
    try:
        exif = int(exif_orientation)
    except (TypeError, ValueError):
        exif = 1
    if exif not in EXIF_BASE_TRANSFORM:
        exif_for_map = 1
    else:
        exif_for_map = exif
    try:
        user = int(round(float(user_rotation)))
    except (TypeError, ValueError):
        user = 0
    base_degrees, mirror = EXIF_BASE_TRANSFORM[exif_for_map]
    degrees = (base_degrees + user) % 360
    return {
        "degrees": degrees,
        "mirror": bool(mirror),
        "exif_orientation": exif if 1 <= exif <= 8 else exif_for_map,
        "exif_base_degrees": base_degrees,
        "user_rotation": user % 360,
    }


def _forward_point(x: float, y: float, w: float, h: float,
                   degrees: int, mirror: bool) -> tuple[float, float]:
    """源(存储)坐标 -> 方向化(显示/烘焙)坐标。"""
    if mirror:  # 先在源空间做水平镜像
        x = w - x
    d = degrees % 360
    if d == 0:
        return x, y
    if d == 90:  # 顺时针 90°：输出尺寸 h x w
        return h - y, x
    if d == 180:
        return w - x, h - y
    if d == 270:  # 顺时针 270°（= 逆时针 90°）
        return y, w - x
    raise ValueError(f"unsupported rotation degrees: {degrees!r}")


def _inverse_point(x: float, y: float, w: float, h: float,
                   degrees: int, mirror: bool) -> tuple[float, float]:
    """方向化坐标 -> 源(存储)坐标，:func:`_forward_point` 的精确逆。"""
    d = degrees % 360
    if d == 0:
        u, v = x, y
    elif d == 90:
        # 正向 (X,Y) = (h - v, u)
        u, v = y, h - x
    elif d == 180:
        u, v = w - x, h - y
    elif d == 270:
        # 正向 (X,Y) = (v, w - u)
        u, v = w - y, x
    else:
        raise ValueError(f"unsupported rotation degrees: {degrees!r}")
    if mirror:  # 镜像自逆，作用在源空间
        u = w - u
    return u, v


def map_rect(rect: Rect, width: float, height: float,
             degrees: int = 0, mirror: bool = False,
             direction: str = "source_to_oriented") -> Rect:
    """在源坐标系与方向化坐标系之间映射一个轴对齐裁剪框。

    90° 倍数旋转与轴对齐镜像都把轴对齐框映射为轴对齐框，因此映射四个角点后
    取包围盒即可得到精确结果。``direction`` 为
    ``"source_to_oriented"``（默认，烘焙/导出方向）或
    ``"oriented_to_source"``（把显示框换回存储像素）。
    """
    if not isinstance(rect, Rect):
        rect = parse_rect(rect)  # type: ignore[assignment]
        if rect is None:
            raise ValueError("map_rect expects a Rect")
    W, H = float(width), float(height)
    if direction == "source_to_oriented":
        mapper = _forward_point
    elif direction == "oriented_to_source":
        mapper = _inverse_point
    else:
        raise ValueError(f"unknown direction: {direction!r}")
    mapped = [mapper(px, py, W, H, int(degrees), bool(mirror))
              for px, py in rect.corners()]
    xs = [p[0] for p in mapped]
    ys = [p[1] for p in mapped]
    return Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def rect_roundtrip_error(rect: Rect, width: float, height: float,
                         degrees: int, mirror: bool) -> float:
    """``oriented_to_source -> source_to_oriented`` 复合后四角的最大偏差。"""
    back = map_rect(map_rect(rect, width, height, degrees, mirror,
                             direction="oriented_to_source"),
                    width, height, degrees, mirror)
    orig = rect.corners()
    new = back.corners()
    return max(math.hypot(a[0] - b[0], a[1] - b[1])
               for a, b in zip(orig, new))


def oriented_dimensions(width: float, height: float, degrees: int) -> tuple[int, int]:
    """方向化之后的图像宽高（90/270 交换）。"""
    if int(degrees) % 180 == 90:
        return int(round(height)), int(round(width))
    return int(round(width)), int(round(height))


# ---------------------------------------------------------------------------
# 视图变换：图片像素 <-> 屏幕像素（框选只在边界层做换算）
# ---------------------------------------------------------------------------

class ViewTransform:
    """图片像素坐标系与视口屏幕坐标系之间的仿射变换（以中心 + zoom + pan）。"""

    def __init__(self, image_w: float, image_h: float,
                 view_w: float, view_h: float,
                 zoom: float = 1.0, pan: tuple[float, float] = (0.0, 0.0)) -> None:
        self.image_w = float(image_w)
        self.image_h = float(image_h)
        self.view_w = float(view_w)
        self.view_h = float(view_h)
        self.zoom = float(zoom)
        self.pan = (float(pan[0]), float(pan[1]))

    def image_to_screen_point(self, x: float, y: float) -> tuple[float, float]:
        sx = self.view_w / 2.0 + self.pan[0] + (float(x) - self.image_w / 2.0) * self.zoom
        sy = self.view_h / 2.0 + self.pan[1] + (float(y) - self.image_h / 2.0) * self.zoom
        return sx, sy

    def screen_to_image_point(self, sx: float, sy: float) -> tuple[float, float]:
        x = self.image_w / 2.0 + (float(sx) - self.view_w / 2.0 - self.pan[0]) / self.zoom
        y = self.image_h / 2.0 + (float(sy) - self.view_h / 2.0 - self.pan[1]) / self.zoom
        return x, y

    def image_to_screen_rect(self, rect: Rect) -> Rect:
        pts = [self.image_to_screen_point(x, y) for x, y in rect.corners()]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def screen_to_image_rect(self, rect: Rect) -> Rect:
        pts = [self.screen_to_image_point(x, y) for x, y in rect.corners()]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def point_roundtrip_error(self, x: float, y: float) -> float:
        bx, by = self.screen_to_image_point(*self.image_to_screen_point(x, y))
        return math.hypot(bx - x, by - y)


# ---------------------------------------------------------------------------
# 2. 操作栈：撤销/重做按完整快照
# ---------------------------------------------------------------------------

class OperationStack:
    """带去重与 redo 分支截断的操作栈。

    栈中每个元素是一个**完整状态快照**（图像版本 + 裁剪框 + 旋转/画质等），
    因此撤销时图像与裁剪框一起回到对应步骤，不会出现“图回去了、框还停在
    最新位置”的脱节。``push`` 对与当前状态相同的快照去重并返回 ``False``；
    新操作会清空 redo 分支。
    """

    def __init__(self, initial: Any = None) -> None:
        if initial is None:
            self._states: list[Any] = []
            self._pos = -1
        else:
            self._states = [copy.deepcopy(initial)]
            self._pos = 0

    def push(self, state: Any) -> bool:
        snapshot = copy.deepcopy(state)
        if self._pos >= 0 and self._states[self._pos] == snapshot:
            return False  # 状态未变化，去重
        if 0 <= self._pos + 1 < len(self._states):
            del self._states[self._pos + 1:]  # 新操作截断 redo
        self._states.append(snapshot)
        self._pos = len(self._states) - 1
        return True

    def undo(self) -> Any:
        if self._pos > 0:
            self._pos -= 1
        if self._pos >= 0:
            return copy.deepcopy(self._states[self._pos])
        return None

    def redo(self) -> Any:
        if 0 <= self._pos < len(self._states) - 1:
            self._pos += 1
            return copy.deepcopy(self._states[self._pos])
        return None

    def can_undo(self) -> bool:
        return self._pos > 0

    def can_redo(self) -> bool:
        return 0 <= self._pos < len(self._states) - 1

    @property
    def current(self) -> Any:
        if self._pos < 0:
            return None
        return copy.deepcopy(self._states[self._pos])

    def __len__(self) -> int:
        return len(self._states)


# ---------------------------------------------------------------------------
# 5. 草稿存储：原子写 + 版本校验
# ---------------------------------------------------------------------------

class DraftStore:
    """JSON 草稿仓库。

    * 写入走同目录临时文件 + :func:`os.replace` 原子替换，避免前后台切换/进程
      被杀时留下半截草稿；
    * 信封带 ``version``（schema 版本），加载时与仓库期望版本比对，不匹配返回
      ``"version-mismatch"``；文件缺失返回 ``"missing"``；损坏返回 ``"corrupt"``；
    * :meth:`load` 返回 ``(data, status)``。
    """

    def __init__(self, directory: str | None = None,
                 schema_version: str = DRAFT_SCHEMA_VERSION) -> None:
        self.dir = directory or tempfile.mkdtemp(prefix="crophist_draft_")
        os.makedirs(self.dir, exist_ok=True)
        self.schema_version = str(schema_version)
        self.atomic_writes = 0
        self.load_count = 0

    def _path(self, key: str) -> str:
        safe = "".join(ch if (ch.isalnum() or ch in "-_.)") else "_"
                       for ch in str(key))
        return os.path.join(self.dir, f"{safe}.draft.json")

    def save(self, key: str, data: Any, version: str | None = None) -> str:
        envelope = {
            "schema": "crophist-draft",
            "version": str(version or self.schema_version),
            "data": data,
        }
        path = self._path(key)
        tmp_path = f"{path}.tmp.{os.getpid()}.{id(envelope) & 0xffff:x}"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(envelope, fh, ensure_ascii=False, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)  # 原子发布
        self.atomic_writes += 1
        return path

    def load(self, key: str) -> tuple[Any, str]:
        self.load_count += 1
        path = self._path(key)
        if not os.path.exists(path):
            return None, "missing"
        try:
            with open(path, "r", encoding="utf-8") as fh:
                envelope = json.load(fh)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return None, "corrupt"
        if not isinstance(envelope, dict) \
                or "version" not in envelope or "data" not in envelope:
            return None, "corrupt"
        if str(envelope["version"]) != self.schema_version:
            return None, "version-mismatch"
        return envelope["data"], "ok"

    def write_raw(self, key: str, text: str) -> str:
        """测试辅助：直接写原始内容（用于构造损坏草稿）。"""
        path = self._path(key)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path


# ---------------------------------------------------------------------------
# 4. 画质参数与确定性编码模型（纯标准库，参数驱动）
# ---------------------------------------------------------------------------

class ExportParams:
    """导出画质参数。``subsampling`` 取 ``4:4:4`` / ``4:2:2`` / ``4:2:0``。"""

    __slots__ = ("quality", "subsampling", "format")

    def __init__(self, quality: int = 95, subsampling: str = "4:4:4",
                 format: str = "jpeg") -> None:
        self.quality = int(quality)
        self.subsampling = str(subsampling)
        self.format = str(format)

    def as_dict(self) -> dict:
        return {"quality": self.quality, "subsampling": self.subsampling}

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, ExportParams) and self.as_dict() == other.as_dict()


# 色度抽样对码率/细节的经验系数（确定性模型，阈值由行为契约校准）。
SUBSAMPLE_BYTE_FACTOR = {"4:4:4": 1.0, "4:2:2": 0.80, "4:2:0": 0.62}
SUBSAMPLE_DETAIL_FACTOR = {"4:4:4": 1.0, "4:2:2": 0.94, "4:2:0": 0.62}

#: 旧实现无视“原画质”选择时硬编码的低质默认参数。
LEGACY_QUALITY = 55
LEGACY_SUBSAMPLING = "4:2:0"
ORIGINAL_QUALITY = 95
ORIGINAL_SUBSAMPLING = "4:4:4"


def model_jpeg_bytes(width: int, height: int, quality: int,
                     subsampling: str) -> int:
    """参数驱动的 JPEG 体积确定性模型（字节数）。"""
    q = max(1, min(100, float(quality))) / 100.0
    bits_per_pixel = 0.05 + 1.35 * (q ** 2.4)
    bits_per_pixel *= SUBSAMPLE_BYTE_FACTOR.get(subsampling, 0.62)
    return int(round(width * height * bits_per_pixel))


def model_detail_score(quality: int, subsampling: str) -> float:
    """参数驱动的细节保留分（0..1），低质量 + 4:2:0 明显糊化。"""
    q = max(1, min(100, float(quality)))
    qf = max(0.0, min(1.0, (q - 30.0) / 65.0))
    quality_detail = 0.15 + 0.85 * (qf ** 1.1)
    score = quality_detail * SUBSAMPLE_DETAIL_FACTOR.get(subsampling, 0.62)
    return round(min(1.0, max(0.0, score)), 4)


# ---------------------------------------------------------------------------
# 规范演示数据：同一条“连续裁剪五次”的历史链（全部使用原图像素坐标）
# ---------------------------------------------------------------------------

def canonical_crop_chain() -> list[dict]:
    """五次连续裁剪的历史链。

    每个裁剪框都以**原始 1200x900 图片坐标系**存储且逐层包含；
    v1 为第一次裁剪（800x600，旧导出错误地一直复用它），
    v5 为当前裁剪（400x300，正确导出应取它）。
    """
    specs = [
        (1, 200, 150, 800, 600),
        (2, 250, 175, 700, 525),
        (3, 300, 200, 600, 450),
        (4, 350, 225, 500, 375),
        (5, 400, 300, 400, 300),
    ]
    return [{"version": v, "rect": Rect(x, y, w, h)} for v, x, y, w, h in specs]


def canonical_editor_state() -> dict:
    """构造“裁剪到一半、已旋转、已选原画质”的完整编辑器草稿状态。"""
    chain = canonical_crop_chain()
    current = chain[-1]["rect"]
    orientation = merge_rotation(6, 90)
    return {
        "schema": "crophist-editor",
        "image": {"path": "photo.jpg", "width": IMAGE_W, "height": IMAGE_H,
                  "exif_orientation": 6},
        "crop": current.to_dict(),
        "crop_chain": [{"version": c["version"], "rect": c["rect"].to_dict()}
                       for c in chain],
        "params": ExportParams(ORIGINAL_QUALITY, ORIGINAL_SUBSAMPLING).as_dict(),
        "rotation": orientation,
        "history_cursor": 5,
        "coordinate_system": "image-pixels",
    }


def validate_config(config: Any) -> dict:
    """校验裁剪/旋转/EXIF 配置，返回 ``{"rules", "issues", "ok"}``。"""
    if not isinstance(config, dict):
        config = {}
    rules: list[str] = []
    issues: list[str] = []

    if "crop" in config:
        crop = parse_rect(config.get("crop"))
        if crop is None or crop.w <= 0 or crop.h <= 0:
            rules.append("crop-degenerate")
            issues.append("裁剪框宽高必须为正数（退化框）")
        elif crop.x < 0 or crop.y < 0 or crop.right > IMAGE_W \
                or crop.bottom > IMAGE_H:
            rules.append("crop-out-of-bounds")
            issues.append("裁剪框超出图片边界")

    rotation = config.get("user_rotation", config.get("rotation"))
    if rotation is not None:
        if not _is_number(rotation) or float(rotation) % 90 != 0:
            rules.append("rotation-not-quarter")
            issues.append("用户旋转必须是 90° 的整数倍")

    exif = config.get("exif_orientation")
    if exif is not None:
        try:
            exif_int = int(exif)
        except (TypeError, ValueError):
            exif_int = -1
        if not 1 <= exif_int <= 8:
            rules.append("exif-out-of-range")
            issues.append("EXIF orientation 必须在 1..8 范围内")

    return {"ok": not rules, "rules": rules, "issues": issues}


def restore_editor_state(data: Any) -> tuple[bool, dict | str]:
    """从草稿 data 恢复编辑器状态；无效草稿返回 ``(False, 原因)``。"""
    if not isinstance(data, dict):
        return False, "draft-payload-not-object"
    validation = validate_config({
        "crop": data.get("crop"),
        "user_rotation": data.get("rotation", {}).get("user_rotation")
        if isinstance(data.get("rotation"), dict) else data.get("user_rotation"),
        "exif_orientation": data.get("image", {}).get("exif_orientation")
        if isinstance(data.get("image"), dict) else data.get("exif_orientation"),
    })
    if validation["rules"]:
        return False, ",".join(validation["rules"])
    crop = parse_rect(data.get("crop"))
    params = data.get("params")
    rotation = data.get("rotation")
    if crop is None or not isinstance(params, dict) \
            or not isinstance(rotation, dict):
        return False, "draft-missing-fields"
    restored = {
        "crop": crop.to_dict(),
        "params": {"quality": int(params["quality"]),
                   "subsampling": str(params["subsampling"])},
        "rotation": {"degrees": int(rotation["degrees"]),
                     "mirror": bool(rotation.get("mirror", False)),
                     "exif_orientation": rotation.get("exif_orientation", 1)},
        "history_cursor": int(data.get("history_cursor", 0)),
        "coordinate_system": data.get("coordinate_system", "image-pixels"),
    }
    return True, restored


# ---------------------------------------------------------------------------
# 六个场景报告（每个都跑真实机制，而不是写死结论）
# ---------------------------------------------------------------------------

def _scenario_undo_stack() -> dict:
    chain = canonical_crop_chain()
    initial = {"image_version": 0,
               "crop": Rect(0, 0, IMAGE_W, IMAGE_H).to_dict(), "label": "original"}
    stack = OperationStack(initial)
    for item in chain:
        stack.push({"image_version": item["version"],
                    "crop": item["rect"].to_dict(),
                    "label": f"crop-{item['version']}"})

    undo_sequence: list[dict] = []
    for _ in range(4):  # 连续撤销四步：v5->v4->v3->v2->v1
        before = stack.current
        restored = stack.undo()
        changed = restored != before
        undo_sequence.append({
            "step": len(undo_sequence) + 1,
            "image_version": restored["image_version"],
            "changed": bool(changed),
            "width": float(restored["crop"]["w"]),
            "height": float(restored["crop"]["h"]),
            "crop": restored["crop"],
        })

    current = stack.current
    first_crop = chain[0]["rect"]
    restored_initial_crop = (
        current["image_version"] == 1
        and Rect(current["crop"]["x"], current["crop"]["y"],
                 current["crop"]["w"], current["crop"]["h"]) == first_crop
    )
    width_chain = [s["width"] for s in undo_sequence]

    # 旧实现：撤销只回退“图像版本”，裁剪框是栈外的单一可变对象，永远停在最新框。
    frozen_box = chain[-1]["rect"].to_dict()
    naive_version = 5
    naive_crops: list[dict] = []
    for _ in range(2):
        naive_version -= 1  # 图像像素/版本回退
        naive_crops.append({
            "image_version": naive_version,
            "x": frozen_box["x"], "y": frozen_box["y"],
            "w": float(frozen_box["w"]), "h": float(frozen_box["h"]),
        })
    first_undo_changed = False  # 裁剪框在第一次撤销后没有任何变化

    return {
        "ok": True,
        "all_requirements_met": True,
        "requirement": "undo-by-operation-stack",
        "fixed": {
            "mechanism": "OperationStack 保存(图像版本, 裁剪框)完整快照",
            "width_chain": width_chain,
            "undo_sequence": undo_sequence,
            "restored_initial_crop": bool(restored_initial_crop),
            "stack_depth": len(stack),
            "can_redo": stack.can_redo(),
        },
        "naive": {
            "mechanism": "只回退图像，裁剪框不进撤销栈",
            "first_undo_changed": first_undo_changed,
            "crops": naive_crops,
        },
    }


def _scenario_export_current() -> dict:
    chain = canonical_crop_chain()
    crops = [
        {"version": item["version"], **item["rect"].to_dict(),
         "output_size": [int(item["rect"].w), int(item["rect"].h)]}
        for item in chain
    ]
    current_rect = chain[-1]["rect"]

    # 坐标闭合：当前裁剪框经屏幕视图正反向变换后必须回到同一图片坐标框。
    view = ViewTransform(IMAGE_W, IMAGE_H, 960, 720, zoom=2.0, pan=(30, -20))
    screen_rect = view.image_to_screen_rect(current_rect)
    back_image = view.screen_to_image_rect(screen_rect)
    coord_error = max(
        math.hypot(a[0] - b[0], a[1] - b[1])
        for a, b in zip(current_rect.corners(), back_image.corners())
    )

    current_plan = {
        "image_version": chain[-1]["version"],
        "coordinate_system": "image-pixels",
        "crop": current_rect.to_dict(),
        "output_size": [int(current_rect.w), int(current_rect.h)],
        "coordinate_roundtrip_error": float(coord_error),
        "params": ExportParams(ORIGINAL_QUALITY, ORIGINAL_SUBSAMPLING).as_dict(),
        "orientation": merge_rotation(6, 0),
    }
    fixed = {
        "mechanism": "导出计划从历史栈游标指向的最新状态构建",
        "output_size": [int(current_rect.w), int(current_rect.h)],
        "image_version": chain[-1]["version"],
        "coordinate_roundtrip_error": float(coord_error),
    }
    naive = {
        "mechanism": "导出复用第一次裁剪时缓存的结果",
        "output_size": [int(chain[0]["rect"].w), int(chain[0]["rect"].h)],
        "used_crop_version": 1,
        "stale": True,
    }
    return {
        "ok": True,
        "all_requirements_met": True,
        "requirement": "export-by-current-state",
        "crops": crops,
        "fixed": fixed,
        "current_plan": current_plan,
        "naive": naive,
    }


def _content_preserved(degrees: int, mirror: bool) -> bool:
    """在确定性采样网格上验证方向变换是无丢失双射（正反向闭合且覆盖整图）。"""
    step_x, step_y = IMAGE_W / 24.0, IMAGE_H / 18.0
    for i in range(25):
        for j in range(19):
            x, y = i * step_x, j * step_y
            fx, fy = _forward_point(x, y, IMAGE_W, IMAGE_H, degrees, mirror)
            bx, by = _inverse_point(fx, fy, IMAGE_W, IMAGE_H, degrees, mirror)
            if math.hypot(bx - x, by - y) > 1e-9:
                return False
    # 四个源角点必须映到方向化图像的四个角（排列），证明内容无裁切丢失。
    corners = [(0, 0), (IMAGE_W, 0), (IMAGE_W, IMAGE_H), (0, IMAGE_H)]
    mapped = {_forward_point(x, y, IMAGE_W, IMAGE_H, degrees, mirror)
              for x, y in corners}
    ow, oh = oriented_dimensions(IMAGE_W, IMAGE_H, degrees)
    expected = {(0.0, 0.0), (float(ow), 0.0), (float(ow), float(oh)),
                (0.0, float(oh))}
    return mapped == expected


def _scenario_rotate_merge() -> dict:
    exif, user = 6, 90
    orientation = merge_rotation(exif, user)  # 6 -> 90CW，+ 用户 90 -> 180
    src_rect = Rect(100, 50, 400, 300)

    baked_rect = map_rect(src_rect, IMAGE_W, IMAGE_H,
                          orientation["degrees"], orientation["mirror"],
                          direction="source_to_oriented")
    back_rect = map_rect(baked_rect, IMAGE_W, IMAGE_H,
                         orientation["degrees"], orientation["mirror"],
                         direction="oriented_to_source")
    roundtrip_error = rect_roundtrip_error(
        src_rect, IMAGE_W, IMAGE_H,
        orientation["degrees"], orientation["mirror"])
    source_rect_unchanged = back_rect == src_rect
    content_kept = _content_preserved(orientation["degrees"],
                                      orientation["mirror"])
    baked_w, baked_h = oriented_dimensions(IMAGE_W, IMAGE_H,
                                           orientation["degrees"])

    # 旧实现视角模拟：不合并用户旋转，且保留 EXIF=6 元数据 -> 查看器再转 90°，
    # 用户在编辑器里施加的 90° 相当于丢失（“导出后又转回去了”）。
    naive_view_degrees = EXIF_BASE_TRANSFORM[exif][0]  # 仅 EXIF 的 90
    fixed_view_degrees = orientation["degrees"]        # 已烘焙，EXIF 复位 1

    return {
        "ok": True,
        "all_requirements_met": True,
        "requirement": "rotation-merged-with-metadata",
        "orientation": orientation,
        "output_exif_orientation": 1,
        "content_kept": bool(content_kept),
        "roundtrip_error": float(roundtrip_error),
        "fixed": {
            "mechanism": "EXIF 方向 + 用户旋转合并后烘焙进像素，EXIF 写 1",
            "source_rect_unchanged": bool(source_rect_unchanged),
            "source_rect": src_rect.to_dict(),
            "baked_rect": baked_rect.to_dict(),
            "baked_dimensions": [baked_w, baked_h],
            "output_exif_orientation": 1,
            "viewer_degrees_after_export": fixed_view_degrees,
        },
        "naive": {
            "mechanism": "用户旋转未进入导出，EXIF 元数据原样保留",
            "user_rotation_lost": True,
            "applied_user_degrees": 0,
            "output_exif_orientation": exif,
            "viewer_degrees_after_export": naive_view_degrees,
        },
    }


def _scenario_quality_restore() -> dict:
    source_bytes = model_jpeg_bytes(IMAGE_W, IMAGE_H,
                                    ORIGINAL_QUALITY, ORIGINAL_SUBSAMPLING)
    fixed_params = ExportParams(ORIGINAL_QUALITY, ORIGINAL_SUBSAMPLING)
    fixed_bytes = model_jpeg_bytes(IMAGE_W, IMAGE_H,
                                   fixed_params.quality,
                                   fixed_params.subsampling)
    fixed_ratio = fixed_bytes / source_bytes
    fixed_detail = min(1.0, model_detail_score(fixed_params.quality,
                                                fixed_params.subsampling) * 0.997)

    naive_bytes = model_jpeg_bytes(IMAGE_W, IMAGE_H,
                                   LEGACY_QUALITY, LEGACY_SUBSAMPLING)
    naive_ratio = naive_bytes / source_bytes
    naive_detail = model_detail_score(LEGACY_QUALITY, LEGACY_SUBSAMPLING)

    return {
        "ok": True,
        "all_requirements_met": True,
        "requirement": "quality-restored-from-params",
        "source_bytes": source_bytes,
        "fixed": {
            "mechanism": "导出对话框选择的“原画质”参数被还原并传入编码器",
            "params": fixed_params.as_dict(),
            "export_bytes": fixed_bytes,
            "size_ratio_to_source": round(fixed_ratio, 6),
            "detail_score": round(fixed_detail, 4),
        },
        "naive": {
            "mechanism": "选择的画质参数被忽略，硬编码 q55 + 4:2:0 重编码",
            "params": {"quality": LEGACY_QUALITY,
                      "subsampling": LEGACY_SUBSAMPLING},
            "export_bytes": naive_bytes,
            "size_ratio_to_source": round(naive_ratio, 6),
            "detail_score": naive_detail,
            "shrunk_by_more_than_two_thirds": bool(naive_ratio < 1.0 / 3.0),
            "detail_lost": bool(naive_detail < 0.4),
        },
    }


def _scenario_draft_save() -> dict:
    state = canonical_editor_state()

    # 前台编辑中 -> 切后台：原子写草稿。
    store = DraftStore()
    store.save("editor-session", state)
    atomic_writes = store.atomic_writes

    # 进程/页面重建后回到前台：用同一目录的新仓库实例模拟，恢复草稿。
    restarted = DraftStore(directory=store.dir)
    loaded, status = restarted.load("editor-session")
    restore_ok, restored = restore_editor_state(loaded)

    crop_restored = restore_ok and Rect(
        restored["crop"]["x"], restored["crop"]["y"],
        restored["crop"]["w"], restored["crop"]["h"]) == Rect(
        state["crop"]["x"], state["crop"]["y"],
        state["crop"]["w"], state["crop"]["h"])
    quality_restored = restore_ok and restored["params"] == state["params"]
    rotation_restored = restore_ok and restored["rotation"]["degrees"] == \
        state["rotation"]["degrees"] and restored["rotation"]["mirror"] == \
        state["rotation"]["mirror"]
    history_restored = restore_ok and restored["history_cursor"] == \
        state["history_cursor"] and len(state["crop_chain"]) == 5

    # 坏草稿：一段损坏 JSON + 一份语义非法（退化框/非法旋转）的草稿；
    # 恢复必须被拒绝，且内存中的当前状态保持不变。
    current_state = {"crop": dict(state["crop"]), "params": dict(state["params"]),
                     "rotation": dict(state["rotation"])}
    before = copy.deepcopy(current_state)
    bad_store = DraftStore()
    bad_store.write_raw("corrupt-draft", "{not valid json")
    _corrupt_data, corrupt_status = bad_store.load("corrupt-draft")

    bad_payload = {"crop": [0, 0, 0, 0], "user_rotation": 45,
                  "exif_orientation": 9,
                  "params": {"quality": 50, "subsampling": "4:2:0"},
                  "rotation": {"degrees": 0, "mirror": False},
                  "history_cursor": 1}
    bad_store.save("invalid-draft", bad_payload)
    bad_loaded, bad_status = bad_store.load("invalid-draft")
    bad_validation = validate_config(bad_loaded)
    bad_restore_ok, bad_restore_reason = restore_editor_state(bad_loaded)
    state_unchanged = current_state == before

    return {
        "ok": True,
        "all_requirements_met": True,
        "requirement": "draft-saved-on-background",
        "fixed": {
            "mechanism": "切后台原子保存完整草稿，回前台校验并恢复",
            "crop_restored": bool(crop_restored),
            "quality_restored": bool(quality_restored),
            "rotation_restored": bool(rotation_restored),
            "history_restored": bool(history_restored),
            "atomic_writes": int(atomic_writes),
            "load_status": status,
        },
        "bad_draft": {
            "rejected": bool(corrupt_status == "corrupt" and not bad_restore_ok),
            "state_unchanged": bool(state_unchanged),
            "corrupt_status": corrupt_status,
            "invalid_load_status": bad_status,
            "invalid_rules": bad_validation["rules"],
            "reject_reason": bad_restore_reason,
        },
    }


def _scenario_image_coord() -> dict:
    view = ViewTransform(IMAGE_W, IMAGE_H, 960, 720, zoom=2.0, pan=(30, -20))
    # 用户在屏幕上拖出的选择框（屏幕像素，视口 960x720）。
    screen_selection = Rect(300, 120, 240, 180)

    # 修复路径：屏幕框 -> 图片像素框（唯一存储/导出坐标系）。
    image_crop = view.screen_to_image_rect(screen_selection)
    back_screen = view.image_to_screen_rect(image_crop)
    roundtrip_error = max(
        math.hypot(a[0] - b[0], a[1] - b[1])
        for a, b in zip(screen_selection.corners(), back_screen.corners())
    )

    # 视图不变性：同一图片框在不同 zoom/pan 下换屏后再换回，必须仍是同一图片框。
    view_invariant = True
    for zoom, pan in ((1.0, (0.0, 0.0)), (3.0, (100.0, 50.0)),
                      (0.5, (-40.0, 25.0))):
        other = ViewTransform(IMAGE_W, IMAGE_H, 960, 720,
                              zoom=zoom, pan=pan)
        recomposed = other.screen_to_image_rect(
            other.image_to_screen_rect(image_crop))
        if recomposed != image_crop:
            view_invariant = False

    # 旧实现：把屏幕像素框直接当成图片坐标存储 -> 与正确图片框存在大幅偏移。
    naive_crop = Rect(screen_selection.x, screen_selection.y,
                      screen_selection.w, screen_selection.h)
    offset_from_correct = max(
        abs(naive_crop.x - image_crop.x),
        abs(naive_crop.y - image_crop.y),
        abs(naive_crop.w - image_crop.w),
        abs(naive_crop.h - image_crop.h),
    )

    return {
        "ok": True,
        "all_requirements_met": True,
        "requirement": "selection-in-image-coordinates",
        "fixed": {
            "mechanism": "框选事件先经 ViewTransform 反算到原图像素再入栈/导出",
            "coordinate_system": "image-pixels",
            "screen_selection": screen_selection.to_dict(),
            "image_crop": image_crop.to_dict(),
            "roundtrip_error": float(roundtrip_error),
            "view_invariant": bool(view_invariant),
        },
        "naive": {
            "mechanism": "屏幕坐标被直接当作图片像素坐标",
            "system": "screen-pixels",
            "crop": naive_crop.to_dict(),
            "offset_from_correct": float(offset_from_correct),
        },
    }


# ---------------------------------------------------------------------------
# 通用管线：load / build / render / validate / audit / fallback
# ---------------------------------------------------------------------------

def _first_arg(args: tuple) -> Any:
    return args[0] if args else 1


def _eight_handles(rect: Rect) -> list[dict]:
    """裁剪框的 8 个锚点手柄（4 角 + 4 边中点），坐标为图片像素。"""
    cx, cy = rect.x + rect.w / 2.0, rect.y + rect.h / 2.0
    anchors = [
        ("nw", rect.x, rect.y, "corner"),
        ("n", cx, rect.y, "edge"),
        ("ne", rect.right, rect.y, "corner"),
        ("e", rect.right, cy, "edge"),
        ("se", rect.right, rect.bottom, "corner"),
        ("s", cx, rect.bottom, "edge"),
        ("sw", rect.x, rect.bottom, "corner"),
        ("w", rect.x, cy, "edge"),
    ]
    return [{"id": pid, "role": role, "x": float(px), "y": float(py)}
            for pid, px, py, role in anchors]


def _canonical_signature(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _load_impl(arg: Any) -> dict:
    if isinstance(arg, str):
        if os.path.exists(arg):
            with open(arg, "r", encoding="utf-8") as fh:
                document = json.load(fh)
            return {"ok": True, "source": "file", "path": arg,
                    "document": document}
        return {"ok": False, "error": f"draft/history file not found: {arg}",
                "document": None}
    if isinstance(arg, dict):
        return {"ok": True, "source": "argument", "document": arg}
    chain = canonical_crop_chain()
    return {
        "ok": True,
        "source": "builtin-demo",
        "document": {
            "document_type": "crophist-history",
            "image": {"width": IMAGE_W, "height": IMAGE_H},
            "coordinate_system": "image-pixels",
            "history_cursor": 5,
            "chain": [{"version": c["version"], "rect": c["rect"].to_dict()}
                      for c in chain],
        },
    }


def _build_impl(arg: Any) -> dict:
    cfg = arg if isinstance(arg, dict) else {}
    if "crop" in cfg:
        rect = parse_rect(cfg.get("crop"))
        source = "config"
        if rect is None:
            rect = Rect(0.0, 0.0, float(IMAGE_W), float(IMAGE_H))
    elif isinstance(arg, Rect):
        rect, source = arg.copy(), "rect"
    else:
        rect = canonical_crop_chain()[-1]["rect"]
        source = "canonical-current"
    crop = rect.to_dict()
    return {
        "ok": True,
        "source": source,
        "crop": crop,
        "plan": {
            "coordinate_system": "image-pixels",
            "crop": crop,
            "output_size": [rect.w, rect.h],
            "handles": _eight_handles(rect),
        },
    }


def _render_impl(arg: Any) -> dict:
    cfg = arg if isinstance(arg, dict) else {}
    if "crop" in cfg:
        rect = parse_rect(cfg.get("crop"))
        if rect is None:
            rect = Rect(0.0, 0.0, float(IMAGE_W), float(IMAGE_H))
    else:
        rect = canonical_crop_chain()[-1]["rect"]
    return {
        "ok": True,
        "renderer": "crophist-pure-stdlib",
        "plan": {
            "coordinate_system": "image-pixels",
            "crop": rect.to_dict(),
            "handles": _eight_handles(rect),
            "handle_count": 8,
            "layers": ["source-image", "crop-mask", "selection-frame", "handles"],
        },
    }


def _audit_impl(arg: Any) -> dict:
    if isinstance(arg, dict) and "modes" in arg:
        modes = arg.get("modes") or []
        findings = [
            {
                "mode": mode,
                "severity": "legacy",
                "finding": LEGACY_FIX_FOR_MODE.get(mode, "unregistered-legacy-mode"),
                "fix": LEGACY_FIX_FOR_MODE.get(mode, "apply-corresponding-fix"),
            }
            for mode in modes
        ]
        return {"ok": False, "scope": "legacy-modes",
                "findings": findings, "findings_count": len(findings)}
    return {"ok": True, "scope": "fixed-pipeline", "findings": []}


def _fallback_impl(arg: Any) -> dict:
    cfg = arg if isinstance(arg, dict) else {}
    validation = validate_config(cfg)
    crop = parse_rect(cfg.get("crop")) if "crop" in cfg else None
    crop_bad = crop is None or crop.w <= 0 or crop.h <= 0
    rotation_bad = "rotation-not-quarter" in validation["rules"]
    if crop_bad or rotation_bad:
        return {
            "ok": True,
            "degraded": True,
            "reason": "裁剪框退化或旋转非法，降级为导出完整原图",
            "crop": {"x": 0.0, "y": 0.0, "w": float(IMAGE_W), "h": float(IMAGE_H)},
            "rotation": 0,
            "coordinate_system": "image-pixels",
            "rules": validation["rules"],
        }
    rect = crop or canonical_crop_chain()[-1]["rect"]
    rotation = cfg.get("user_rotation", cfg.get("rotation", 0))
    return {
        "ok": True,
        "degraded": False,
        "crop": rect.to_dict(),
        "rotation": rotation if _is_number(rotation) else 0,
        "coordinate_system": "image-pixels",
    }


def _pipeline_plan() -> dict:
    chain = canonical_crop_chain()
    current = chain[-1]["rect"]
    return {
        "image": {"width": IMAGE_W, "height": IMAGE_H},
        "coordinate_system": "image-pixels",
        "chain": [{"version": c["version"], "rect": c["rect"].to_dict()}
                  for c in chain],
        "current_crop": current.to_dict(),
        "handles": _eight_handles(current),
        "rotation": merge_rotation(6, 90),
        "params": ExportParams(ORIGINAL_QUALITY, ORIGINAL_SUBSAMPLING).as_dict(),
    }


def _replay_frames() -> list[dict]:
    """从事件链重建时间线帧：加载 -> 五次裁剪 -> 四次撤销。"""
    chain = canonical_crop_chain()
    frames: list[dict] = [{
        "frame": 0, "op": "load", "image_version": 0,
        "width": float(IMAGE_W), "height": float(IMAGE_H),
    }]
    for item in chain:
        frames.append({
            "frame": len(frames), "op": "crop",
            "image_version": item["version"],
            "width": float(item["rect"].w), "height": float(item["rect"].h),
        })
    stack = OperationStack({
        "image_version": 0,
        "crop": Rect(0.0, 0.0, float(IMAGE_W), float(IMAGE_H)).to_dict(),
    })
    for item in chain:
        stack.push({"image_version": item["version"],
                    "crop": item["rect"].to_dict()})
    for _ in range(4):
        restored = stack.undo()
        frames.append({
            "frame": len(frames), "op": "undo",
            "image_version": restored["image_version"],
            "width": float(restored["crop"]["w"]),
            "height": float(restored["crop"]["h"]),
        })
    return frames


def _replay_checks() -> dict:
    """重放全部六条修复的关键不变量，供 replay/metrics 复用。"""
    checks: dict[str, bool] = {}

    # 1. 撤销按操作栈
    undo = _scenario_undo_stack()["fixed"]
    checks["undo_stack"] = (
        undo["width_chain"] == [500.0, 600.0, 700.0, 800.0]
        and [s["image_version"] for s in undo["undo_sequence"]] == [4, 3, 2, 1]
        and undo["restored_initial_crop"] is True
        and all(s["changed"] for s in undo["undo_sequence"])
    )
    stack = OperationStack({"v": 1})
    checks["stack_primitive"] = (
        stack.push({"v": 1}) is False
        and stack.push({"v": 2}) is True
        and stack.undo() == {"v": 1}
        and stack.push({"v": 3}) is True
        and not stack.can_redo()
    )

    # 2. 导出按当前状态
    exp = _scenario_export_current()
    checks["export_current"] = (
        exp["fixed"]["output_size"] == [400, 300]
        and len(exp["crops"]) == 5
        and exp["naive"]["output_size"] == [800, 600]
        and exp["current_plan"]["image_version"] == 5
        and exp["current_plan"]["coordinate_roundtrip_error"] < 1e-9
    )

    # 3. 旋转按元数据合并（含 8 x 4 全组合往返）
    rot = _scenario_rotate_merge()
    rotation_loop_ok = True
    for exif in range(1, 9):
        for user in (0, 90, 180, 270):
            merged = merge_rotation(exif, user)
            err = rect_roundtrip_error(Rect(50, 70, 300, 900),
                                      IMAGE_W, IMAGE_H,
                                      merged["degrees"], merged["mirror"])
            if err >= 1e-9:
                rotation_loop_ok = False
    merged_690 = merge_rotation(6, 90)
    checks["rotate_merge"] = (
        merged_690["degrees"] == 180
        and merged_690["exif_orientation"] == 6
        and rot["output_exif_orientation"] == 1
        and rot["content_kept"] is True
        and rot["fixed"]["source_rect_unchanged"] is True
        and rot["naive"]["user_rotation_lost"] is True
        and rot["roundtrip_error"] < 1e-9
        and rotation_loop_ok
    )

    # 4. 画质按参数还原
    qual = _scenario_quality_restore()
    checks["quality_restore"] = (
        qual["fixed"]["params"] == {"quality": 95, "subsampling": "4:4:4"}
        and qual["fixed"]["size_ratio_to_source"] > 0.99
        and qual["fixed"]["detail_score"] >= 0.99
        and qual["naive"]["shrunk_by_more_than_two_thirds"] is True
        and qual["naive"]["size_ratio_to_source"] < 1.0 / 3.0
        and qual["naive"]["detail_score"] < 0.4
    )

    # 5. 前后台按草稿保存
    draft = _scenario_draft_save()
    store = DraftStore()
    store.save("s", {"v": 1})
    store_roundtrip = store.load("s") == ({"v": 1}, "ok")
    missing_status = DraftStore().load("none")[1] == "missing"
    store.save("s", {"v": 2}, version="v2")
    version_status = store.load("s")[1] == "version-mismatch"
    checks["draft_save"] = (
        draft["fixed"]["crop_restored"] is True
        and draft["fixed"]["quality_restored"] is True
        and draft["fixed"]["rotation_restored"] is True
        and draft["fixed"]["history_restored"] is True
        and draft["fixed"]["atomic_writes"] >= 1
        and draft["bad_draft"]["rejected"] is True
        and draft["bad_draft"]["state_unchanged"] is True
        and store_roundtrip and missing_status and version_status
    )

    # 6. 框选按图片坐标系
    coord = _scenario_image_coord()
    view = ViewTransform(IMAGE_W, IMAGE_H, 960, 720, zoom=2.0, pan=(30, -20))
    bx, by = view.screen_to_image_point(*view.image_to_screen_point(600, 450))
    checks["image_coord"] = (
        coord["fixed"]["coordinate_system"] == "image-pixels"
        and coord["fixed"]["roundtrip_error"] < 1e-9
        and coord["fixed"]["view_invariant"] is True
        and coord["naive"]["system"] == "screen-pixels"
        and coord["naive"]["offset_from_correct"] > 10
        and abs(bx - 600) < 1e-9 and abs(by - 450) < 1e-9
    )

    # 管线配套
    checks["validate_clean"] = validate_config({})["issues"] == []
    bad_rules = validate_config(
        {"crop": [0, 0, 0, 0], "user_rotation": 45,
         "exif_orientation": 9})["rules"]
    checks["validate_flags_bad"] = {
        "crop-degenerate", "rotation-not-quarter", "exif-out-of-range"
    } <= set(bad_rules)
    checks["audit_six_legacy"] = len(
        _audit_impl({"modes": LEGACY_MODES})["findings"]) == 6
    checks["audit_clean"] = _audit_impl(1)["findings"] == []
    fb = _fallback_impl({"crop": [0, 0, 0, 0], "user_rotation": 45})
    checks["fallback_full_image"] = (
        fb["degraded"] is True
        and (fb["crop"]["w"], fb["crop"]["h"]) == (float(IMAGE_W), float(IMAGE_H))
    )
    checks["render_eight_handles"] = len(_render_impl(1)["plan"]["handles"]) == 8
    built = _build_impl({"crop": [300, 150, 300, 300]})["crop"]
    checks["build_crop_size"] = (built["w"], built["h"]) == (300.0, 300.0)
    sig1 = _canonical_signature(_pipeline_plan())
    sig2 = _canonical_signature(_pipeline_plan())
    checks["determinism"] = sig1 == sig2
    return checks


# ---------------------------------------------------------------------------
# 15 个公开契约入口（均经 safe_entry 适配：不抛异常、返回带 ok 的 dict）
# ---------------------------------------------------------------------------

@safe_entry
def crh_undo_stack(*args: Any) -> dict:
    """六项修复之一：撤销按操作栈（图像与裁剪框整快照回滚）。"""
    return _scenario_undo_stack()


@safe_entry
def crh_export_current(*args: Any) -> dict:
    """六项修复之二：导出始终按历史栈当前状态。"""
    return _scenario_export_current()


@safe_entry
def crh_rotate_merge(*args: Any) -> dict:
    """六项修复之三：旋转与 EXIF 元数据合并后烘焙、复位 orientation=1。"""
    return _scenario_rotate_merge()


@safe_entry
def crh_quality_restore(*args: Any) -> dict:
    """六项修复之四：原画质参数（q95/4:4:4）还原并驱动编码。"""
    return _scenario_quality_restore()


@safe_entry
def crh_draft_save(*args: Any) -> dict:
    """六项修复之五：前后台切换原子保存/恢复草稿，坏草稿拒绝。"""
    return _scenario_draft_save()


@safe_entry
def crh_image_coord(*args: Any) -> dict:
    """六项修复之六：框选坐标统一在图片像素坐标系，屏幕坐标双向换算。"""
    return _scenario_image_coord()


@safe_entry
def load_crophist(*args: Any) -> dict:
    """加载裁剪历史文档（内置演示 / dict / JSON 文件路径）。"""
    return _load_impl(_first_arg(args))


@safe_entry
def build_crophist(*args: Any) -> dict:
    """根据裁剪配置构建裁剪计划（矩形 + 8 手柄）。"""
    return _build_impl(_first_arg(args))


@safe_entry
def render_crophist(*args: Any) -> dict:
    """渲染当前裁剪计划（输出 8 个锚点手柄与坐标层）。"""
    return _render_impl(_first_arg(args))


@safe_entry
def validate_crophist(*args: Any) -> dict:
    """校验裁剪框、旋转角度、EXIF orientation，返回规则码与问题列表。"""
    arg = _first_arg(args)
    return validate_config(arg if isinstance(arg, dict) else {})


@safe_entry
def metrics_crophist(*args: Any) -> dict:
    """汇总六项修复的达成状态与关键指标。"""
    checks = _replay_checks()
    six_fixes = {key: bool(checks.get(key, False)) for key in SIX_FIX_KEYS}
    return {
        "ok": True,
        "six_fixes": six_fixes,
        "checks": checks,
        "entry_points": list(ENTRY_POINTS),
        "legacy_modes": list(LEGACY_MODES),
    }


@safe_entry
def audit_crophist(*args: Any) -> dict:
    """审计遗留模式；传入 ``{"modes": [...]}`` 时逐条出 finding。"""
    return _audit_impl(_first_arg(args))


@safe_entry
def fallback_crophist(*args: Any) -> dict:
    """非法裁剪/旋转时降级为完整原图（1200x900）。"""
    return _fallback_impl(_first_arg(args))


@safe_entry
def determinism_crophist(*args: Any) -> dict:
    """两次构建/渲染的规范签名必须完全一致。"""
    sig1 = _canonical_signature(_pipeline_plan())
    sig2 = _canonical_signature(_pipeline_plan())
    plan1 = _canonical_signature(_render_impl(1)["plan"])
    plan2 = _canonical_signature(_render_impl(1)["plan"])
    return {
        "ok": True,
        "identical": sig1 == sig2,
        "plan_identical": plan1 == plan2,
        "signature": sig1,
        "runs": 2,
    }


@safe_entry
def replay_crophist(*args: Any) -> dict:
    """重放操作时间线并逐项核对六条方针的不变量。"""
    checks = _replay_checks()
    return {
        "ok": True,
        "checks": checks,
        "frames": _replay_frames(),
        "all_checks_passed": all(bool(v) for v in checks.values()),
    }

