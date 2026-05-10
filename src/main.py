import os
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import supervisely as sly


GENERATOR_VERSION = "simple_v2"
OVERLAY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "damage_overlays"))
OVERLAY_CATEGORIES = ("scratches", "scuffs", "glass_cracks", "lamp_broken", "dents")
MAX_RESULT_RETRIES = 12

GLASS_PARTS = {"windshield", "front-window", "back-window"}
LAMP_PARTS = {"headlight", "tail-light", "fog-light", "reflector", "side-marker"}
WHEEL_PARTS = {"wheel", "wheel-rim", "wheel-cap", "wheel-bolts", "valve"}
TRIM_PART_KEYWORDS = ("molding", "grille", "liner", "wiper", "badge", "emblem", "license-plate")


def _parse_seed(seed_value: Optional[str]) -> Optional[int]:
    if seed_value is None:
        return None
    text = str(seed_value).strip()
    if text == "":
        return None
    return int(text)


def _polygon_points(label: sly.Label) -> List[Tuple[float, float]]:
    geom = label.geometry
    if hasattr(geom, "exterior"):
        points = geom.exterior
    elif hasattr(geom, "points"):
        points = geom.points
    else:
        raise ValueError("Unsupported geometry for damage synthesis")
    return [(float(p.col), float(p.row)) for p in points]


def _mask_from_polygon(points: Sequence[Tuple[float, float]], size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array([[int(round(x)), int(round(y))] for x, y in points], dtype=np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 255)
    return mask


def _polygon_bbox(points: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _polygon_center(points: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    min_x, min_y, max_x, max_y = _polygon_bbox(points)
    return (min_x + max_x) / 2.0, (min_y + max_y) / 2.0


def _scale_polygon(
    points: Sequence[Tuple[float, float]],
    scale: float,
    size: Tuple[int, int],
) -> List[Tuple[float, float]]:
    cx, cy = _polygon_center(points)
    width, height = size
    scaled: List[Tuple[float, float]] = []
    for x, y in points:
        nx = cx + (x - cx) * scale
        ny = cy + (y - cy) * scale
        nx = max(0.0, min(float(width - 1), nx))
        ny = max(0.0, min(float(height - 1), ny))
        scaled.append((nx, ny))
    return scaled


def _mask_area(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask > 0))


def _mask_intersects(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.any((a > 0) & (b > 0)))


def _union_masks(masks: Sequence[np.ndarray], size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    union = np.zeros((height, width), dtype=np.uint8)
    for mask in masks:
        union = np.maximum(union, mask)
    return union


def _label_mask(label: sly.Label, size: Tuple[int, int]) -> np.ndarray:
    return _mask_from_polygon(_polygon_points(label), size)


def _part_kind(label: sly.Label) -> str:
    name = label.obj_class.name.lower()
    if name in GLASS_PARTS or "window" in name or "windshield" in name:
        return "glass"
    if name in LAMP_PARTS or "light" in name or "reflector" in name:
        return "lamp"
    if name in WHEEL_PARTS or "wheel" in name:
        return "wheel"
    if any(keyword in name for keyword in TRIM_PART_KEYWORDS):
        return "trim"
    return "body"


def _masks_for_kinds(
    labels: Sequence[sly.Label],
    label_masks: Dict[int, np.ndarray],
    size: Tuple[int, int],
    kinds: Sequence[str],
) -> np.ndarray:
    selected = [label_masks[id(label)] for label in labels if _part_kind(label) in kinds]
    return _union_masks(selected, size) if selected else _union_masks([], size)


def _smart_damage_targets(
    labels: Sequence[sly.Label],
    label_masks: Dict[int, np.ndarray],
    size: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    all_mask = _union_masks([label_masks[id(label)] for label in labels], size)
    glass_mask = _masks_for_kinds(labels, label_masks, size, ("glass",))
    lamp_mask = _masks_for_kinds(labels, label_masks, size, ("lamp",))
    body_mask = _masks_for_kinds(labels, label_masks, size, ("body", "trim", "wheel"))
    return {"all": all_mask, "glass": glass_mask, "lamp": lamp_mask, "body": body_mask}


def _allowed_overlay_categories(labels: Sequence[sly.Label]) -> List[str]:
    kinds = {_part_kind(label) for label in labels}
    if kinds == {"glass"}:
        return ["glass_cracks", "scratches"]
    if kinds == {"lamp"}:
        return ["lamp_broken", "scratches", "scuffs"]

    categories: List[str] = []
    if kinds & {"body", "trim", "wheel"}:
        categories.extend(["scratches", "scuffs", "dents"])
    if kinds & {"glass", "lamp"}:
        categories.append("scratches")
    return list(dict.fromkeys(categories))


def _neighbor_labels(
    target: sly.Label,
    labels: Sequence[sly.Label],
    label_masks: Dict[int, np.ndarray],
    dilate_px: int = 25,
) -> List[sly.Label]:
    # A part is considered adjacent when a small OpenCV dilation of the target touches it.
    kernel_size = max(3, dilate_px | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    target_mask = label_masks[id(target)]
    dilated = cv2.dilate(target_mask, kernel, iterations=1)
    return [
        label
        for label in labels
        if label is not target and _mask_intersects(dilated, label_masks[id(label)])
    ]


def _select_damage_group(
    labels: Sequence[sly.Label],
    label_masks: Dict[int, np.ndarray],
    rng: random.Random,
    multi_part_probability: float,
    max_damaged_parts_per_event: int,
) -> List[sly.Label]:
    target = rng.choice(labels)
    max_parts = max(1, int(max_damaged_parts_per_event))
    if max_parts == 1 or rng.random() >= multi_part_probability:
        return [target]

    neighbors = _neighbor_labels(target, labels, label_masks)
    if not neighbors:
        return [target]

    rng.shuffle(neighbors)
    take_count = rng.randint(1, min(max_parts - 1, len(neighbors)))
    return [target] + neighbors[:take_count]


def _random_point_in_mask(mask: np.ndarray, rng: random.Random) -> Optional[Tuple[int, int]]:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    idx = rng.randrange(len(xs))
    return int(xs[idx]), int(ys[idx])


def _mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _ratio_limits(intensity: str, min_damage_area_ratio: float, max_damage_area_ratio: float) -> Tuple[float, float]:
    if intensity == "heavy":
        return max(min_damage_area_ratio, 0.05), min(max_damage_area_ratio, 0.35)
    return min_damage_area_ratio, max_damage_area_ratio


def _local_ellipse_mask(
    mask: np.ndarray,
    rng: random.Random,
    intensity: str,
    min_damage_area_ratio: float,
    max_damage_area_ratio: float,
) -> Optional[np.ndarray]:
    if _mask_area(mask) <= 0:
        return None

    bbox = _mask_bbox(mask)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    part_w = max(1, x1 - x0)
    part_h = max(1, y1 - y0)
    scale = {"light": 0.12, "medium": 0.18, "heavy": 0.32}.get(intensity, 0.18)

    for _ in range(24):
        center = _random_point_in_mask(mask, rng)
        if center is None:
            return None
        cx, cy = center
        rx = max(5, int(rng.uniform(0.7, 1.25) * min(part_w, part_h) * scale))
        ry = max(4, int(rx * rng.uniform(0.35, 0.85)))
        angle = rng.uniform(0.0, 180.0)

        local = np.zeros_like(mask, dtype=np.uint8)
        cv2.ellipse(local, (cx, cy), (rx, ry), angle, 0, 360, 255, thickness=-1, lineType=cv2.LINE_AA)
        local = cv2.bitwise_and(local, mask)
        if _passes_damage_mask_quality(local, mask, min_damage_area_ratio, max_damage_area_ratio):
            return local
    return None


def _passes_damage_mask_quality(
    damage_mask: np.ndarray,
    union_mask: np.ndarray,
    min_damage_area_ratio: float,
    max_damage_area_ratio: float,
) -> bool:
    union_area = _mask_area(union_mask)
    damage_area = _mask_area(damage_mask)
    if union_area <= 0 or damage_area <= 0:
        return False

    ratio = damage_area / float(union_area)
    if ratio < min_damage_area_ratio or ratio > max_damage_area_ratio:
        return False

    outside = np.count_nonzero((damage_mask > 0) & (union_mask == 0))
    return outside == 0


def _blend_overlay(image: np.ndarray, overlay: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha_f = np.clip(alpha.astype(np.float32) / 255.0, 0.0, 1.0)[..., None]
    blended = image.astype(np.float32) * (1.0 - alpha_f) + overlay.astype(np.float32) * alpha_f
    return np.clip(blended, 0, 255).astype(np.uint8)


class ScratchRenderer:
    def render(
        self,
        image: np.ndarray,
        target_mask: np.ndarray,
        rng: random.Random,
        intensity: str,
        min_damage_area_ratio: float,
        max_damage_area_ratio: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        local_mask = _local_ellipse_mask(
            target_mask, rng, intensity, min_damage_area_ratio, max_damage_area_ratio
        )
        if local_mask is None:
            return image, np.zeros_like(target_mask)

        alpha = np.zeros_like(target_mask, dtype=np.uint8)
        shadow_alpha = np.zeros_like(target_mask, dtype=np.uint8)
        bbox = _mask_bbox(local_mask)
        if bbox is None:
            return image, np.zeros_like(target_mask)

        x0, y0, x1, y1 = bbox
        w = max(1, x1 - x0)
        h = max(1, y1 - y0)
        if intensity == "heavy":
            scratch_count = rng.randint(5, 10)
            group_count = rng.randint(2, 4)
        else:
            scratch_count = rng.randint(1, 3 if intensity == "light" else 5)
            group_count = 1

        for group_idx in range(group_count):
            # Bezier-like sampled points produce mild curvature without a heavy geometry dependency.
            base_angle = rng.uniform(-0.9, 0.9)
            if intensity == "heavy" and group_idx % 2 == 1:
                base_angle += rng.uniform(0.7, 1.4)
            length_scale = rng.uniform(0.70, 1.15) if intensity == "heavy" else rng.uniform(0.45, 0.90)
            length = length_scale * max(w, h)
            cx = rng.uniform(x0 + w * 0.20, x1 - w * 0.20)
            cy = rng.uniform(y0 + h * 0.20, y1 - h * 0.20)
            parallel_count = rng.randint(2, 5) if intensity == "heavy" else 1

            for scratch_idx in range(max(scratch_count // group_count, 1)):
                offset = (scratch_idx - parallel_count / 2.0) * rng.uniform(2.0, 5.5)
                dx = np.cos(base_angle) * length / 2.0
                dy = np.sin(base_angle) * length / 2.0
                nx = -np.sin(base_angle)
                ny = np.cos(base_angle)
                curve = rng.uniform(-0.24, 0.24) * length
                steps = rng.randint(8, 15)
                pts: List[List[int]] = []
                for step in range(steps):
                    t = step / float(steps - 1)
                    bend = np.sin(t * np.pi) * curve
                    jitter = rng.uniform(-1.3, 1.3)
                    x = cx - dx + 2.0 * dx * t + nx * (bend + jitter + offset)
                    y = cy - dy + 2.0 * dy * t + ny * (bend + jitter + offset)
                    pts.append([int(round(x)), int(round(y))])

                points = np.array(pts, dtype=np.int32)
                width = rng.randint(1, 3 if intensity == "heavy" else (2 if intensity == "light" else 3))
                cv2.polylines(shadow_alpha, [points + np.array([1, 1])], False, 70 if intensity == "heavy" else 55, width + 2, cv2.LINE_AA)
                cv2.polylines(alpha, [points], False, 130 if intensity == "heavy" else 115, width, cv2.LINE_AA)
                if rng.random() < 0.75:
                    cv2.polylines(alpha, [points], False, 170 if intensity == "heavy" else 155, 1, cv2.LINE_AA)

        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.55)
        shadow_alpha = cv2.GaussianBlur(shadow_alpha, (0, 0), 1.2)
        alpha = cv2.bitwise_and(alpha, local_mask)
        shadow_alpha = cv2.bitwise_and(shadow_alpha, local_mask)
        damage_mask = np.where((alpha > 4) | (shadow_alpha > 4), 255, 0).astype(np.uint8)
        if not _passes_damage_mask_quality(damage_mask, target_mask, min_damage_area_ratio, max_damage_area_ratio):
            return image, np.zeros_like(target_mask)

        shadow_overlay = np.full_like(image, (18, 18, 18), dtype=np.uint8)
        working = _blend_overlay(image, shadow_overlay, shadow_alpha)
        highlight_overlay = np.full_like(image, (240, 235, 218), dtype=np.uint8)
        working = _blend_overlay(working, highlight_overlay, alpha)
        return working, damage_mask


class GlassCrackRenderer:
    def render(
        self,
        image: np.ndarray,
        target_mask: np.ndarray,
        rng: random.Random,
        intensity: str,
        min_damage_area_ratio: float,
        max_damage_area_ratio: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        local_mask = _local_ellipse_mask(
            target_mask, rng, intensity, min(min_damage_area_ratio, 0.003), max_damage_area_ratio
        )
        if local_mask is None:
            return image, np.zeros_like(target_mask)

        bbox = _mask_bbox(local_mask)
        if bbox is None:
            return image, np.zeros_like(target_mask)
        x0, y0, x1, y1 = bbox
        w = max(1, x1 - x0)
        h = max(1, y1 - y0)
        center = _random_point_in_mask(local_mask, rng)
        if center is None:
            return image, np.zeros_like(target_mask)
        cx, cy = center

        alpha = np.zeros_like(target_mask, dtype=np.uint8)
        shadow = np.zeros_like(target_mask, dtype=np.uint8)
        branch_count = {"light": 3, "medium": 5, "heavy": 8}.get(intensity, 5)
        max_len = max(w, h) * (0.35 if intensity == "light" else 0.55 if intensity == "medium" else 0.85)

        for branch_idx in range(branch_count):
            angle = rng.uniform(0.0, 2.0 * np.pi)
            length = rng.uniform(max_len * 0.35, max_len)
            steps = rng.randint(4, 8)
            pts: List[List[int]] = []
            for step in range(steps):
                t = step / float(steps - 1)
                jitter = rng.uniform(-0.09, 0.09) * length
                bend = np.sin(t * np.pi) * jitter
                x = cx + np.cos(angle) * length * t + np.cos(angle + np.pi / 2.0) * bend
                y = cy + np.sin(angle) * length * t + np.sin(angle + np.pi / 2.0) * bend
                pts.append([int(round(x)), int(round(y))])
            points = np.array(pts, dtype=np.int32)
            width = 1 if intensity != "heavy" or branch_idx % 3 else 2
            cv2.polylines(shadow, [points + np.array([1, 1])], False, 55, width + 1, cv2.LINE_AA)
            cv2.polylines(alpha, [points], False, 155 if intensity == "heavy" else 130, width, cv2.LINE_AA)

            if intensity in {"medium", "heavy"} and rng.random() < 0.55:
                sub_start = points[rng.randrange(max(1, len(points) // 2))]
                sub_angle = angle + rng.choice([-1, 1]) * rng.uniform(0.45, 1.0)
                sub_len = length * rng.uniform(0.18, 0.35)
                sub_end = np.array(
                    [
                        int(round(sub_start[0] + np.cos(sub_angle) * sub_len)),
                        int(round(sub_start[1] + np.sin(sub_angle) * sub_len)),
                    ],
                    dtype=np.int32,
                )
                cv2.line(alpha, tuple(sub_start), tuple(sub_end), 115, 1, cv2.LINE_AA)
                cv2.line(shadow, tuple(sub_start + np.array([1, 1])), tuple(sub_end + np.array([1, 1])), 35, 2, cv2.LINE_AA)

        alpha = cv2.GaussianBlur(alpha, (0, 0), 0.45)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 0.8)
        alpha = cv2.bitwise_and(alpha, local_mask)
        shadow = cv2.bitwise_and(shadow, local_mask)
        damage_mask = np.where((alpha > 4) | (shadow > 4), 255, 0).astype(np.uint8)
        if not _passes_damage_mask_quality(damage_mask, target_mask, min(min_damage_area_ratio, 0.001), max_damage_area_ratio):
            return image, np.zeros_like(target_mask)

        working = _blend_overlay(image, np.full_like(image, (25, 28, 30), dtype=np.uint8), shadow)
        working = _blend_overlay(working, np.full_like(image, (232, 242, 246), dtype=np.uint8), alpha)
        return working, damage_mask


class DentRenderer:
    def render(
        self,
        image: np.ndarray,
        target_mask: np.ndarray,
        rng: random.Random,
        intensity: str,
        min_damage_area_ratio: float,
        max_damage_area_ratio: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        local_mask = _local_ellipse_mask(
            target_mask, rng, intensity, min_damage_area_ratio, max_damage_area_ratio
        )
        if local_mask is None:
            return image, np.zeros_like(target_mask)

        bbox = _mask_bbox(local_mask)
        if bbox is None:
            return image, np.zeros_like(target_mask)
        x0, y0, x1, y1 = bbox
        w = max(1, x1 - x0)
        h = max(1, y1 - y0)
        shift_x = max(2, int(w * 0.12)) * rng.choice([-1, 1])
        shift_y = max(1, int(h * 0.08)) * rng.choice([-1, 1])

        shadow = np.zeros_like(target_mask, dtype=np.uint8)
        highlight = np.zeros_like(target_mask, dtype=np.uint8)
        angle = rng.uniform(0.0, 180.0)
        center = ((x0 + x1) // 2, (y0 + y1) // 2)
        axes = (max(3, w // 2), max(3, h // 2))
        shadow_alpha = 105 if intensity == "heavy" else 70
        highlight_alpha = 58 if intensity == "heavy" else 48
        cv2.ellipse(shadow, (center[0] + shift_x, center[1] + shift_y), axes, angle, 0, 360, shadow_alpha, -1, cv2.LINE_AA)
        cv2.ellipse(highlight, (center[0] - shift_x, center[1] - shift_y), axes, angle, 0, 360, highlight_alpha, -1, cv2.LINE_AA)
        blur_sigma = max(2.0, min(w, h) * 0.11)
        shadow = cv2.GaussianBlur(shadow, (0, 0), blur_sigma)
        highlight = cv2.GaussianBlur(highlight, (0, 0), blur_sigma)
        shadow = cv2.bitwise_and(shadow, local_mask)
        highlight = cv2.bitwise_and(highlight, local_mask)
        damage_mask = np.where((shadow > 3) | (highlight > 3), 255, 0).astype(np.uint8)
        if not _passes_damage_mask_quality(damage_mask, target_mask, min_damage_area_ratio, max_damage_area_ratio):
            return image, np.zeros_like(target_mask)

        if intensity == "light":
            shadow = (shadow.astype(np.float32) * 0.70).astype(np.uint8)
            highlight = (highlight.astype(np.float32) * 0.70).astype(np.uint8)

        working = _blend_overlay(image, np.full_like(image, (24, 24, 26), dtype=np.uint8), shadow)
        working = _blend_overlay(working, np.full_like(image, (236, 232, 214), dtype=np.uint8), highlight)
        return working, damage_mask


class ScuffRenderer:
    def render(
        self,
        image: np.ndarray,
        target_mask: np.ndarray,
        rng: random.Random,
        intensity: str,
        min_damage_area_ratio: float,
        max_damage_area_ratio: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        local_mask = _local_ellipse_mask(
            target_mask, rng, intensity, min_damage_area_ratio, max_damage_area_ratio
        )
        if local_mask is None:
            return image, np.zeros_like(target_mask)

        noise = np.zeros_like(target_mask, dtype=np.uint8)
        bbox = _mask_bbox(local_mask)
        if bbox is None:
            return image, np.zeros_like(target_mask)
        x0, y0, x1, y1 = bbox
        patch = np.random.default_rng(rng.randrange(2**32)).normal(135, 55, (y1 - y0, x1 - x0))
        patch = np.clip(patch, 0, 255).astype(np.uint8)
        patch = cv2.GaussianBlur(patch, (0, 0), 1.6)
        _, patch = cv2.threshold(patch, 118, 255, cv2.THRESH_BINARY)
        noise[y0:y1, x0:x1] = patch
        scuff_alpha = cv2.bitwise_and(noise, local_mask)
        scuff_alpha = cv2.GaussianBlur(scuff_alpha, (0, 0), 1.2)
        scuff_alpha = (scuff_alpha.astype(np.float32) * (0.34 if intensity == "heavy" else 0.22)).astype(np.uint8)
        damage_mask = np.where(scuff_alpha > 5, 255, 0).astype(np.uint8)
        if not _passes_damage_mask_quality(damage_mask, target_mask, min_damage_area_ratio, max_damage_area_ratio):
            return image, np.zeros_like(target_mask)

        dark_overlay = np.full_like(image, (28, 27, 25), dtype=np.uint8)
        working = _blend_overlay(image, dark_overlay, scuff_alpha)

        scrape_alpha = cv2.erode(scuff_alpha, np.ones((3, 3), dtype=np.uint8), iterations=1)
        scrape_alpha = (scrape_alpha.astype(np.float32) * 0.45).astype(np.uint8)
        scrape_overlay = np.full_like(image, (185, 180, 165), dtype=np.uint8)
        working = _blend_overlay(working, scrape_overlay, scrape_alpha)
        return working, damage_mask


class PngOverlayRenderer:
    def __init__(self, root_dir: Optional[str] = None) -> None:
        self.root_dir = root_dir or OVERLAY_ROOT

    def _overlay_paths(self, categories: Optional[Sequence[str]] = None) -> List[Tuple[str, str]]:
        paths: List[Tuple[str, str]] = []
        selected_categories = categories if categories else OVERLAY_CATEGORIES
        for category in selected_categories:
            folder = os.path.join(self.root_dir, category)
            if not os.path.isdir(folder):
                continue
            for name in os.listdir(folder):
                if name.lower().endswith(".png"):
                    paths.append((category, os.path.join(folder, name)))
        return paths

    def render(
        self,
        image: np.ndarray,
        target_mask: np.ndarray,
        rng: random.Random,
        intensity: str,
        min_damage_area_ratio: float,
        max_damage_area_ratio: float,
        categories: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
        paths = self._overlay_paths(categories)
        if not paths:
            return image, np.zeros_like(target_mask), None

        bbox = _mask_bbox(target_mask)
        if bbox is None:
            return image, np.zeros_like(target_mask), None
        x0, y0, x1, y1 = bbox
        target_w = max(1, x1 - x0)
        target_h = max(1, y1 - y0)

        for _ in range(8):
            category, path = rng.choice(paths)
            rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
                continue

            overlay_rgb = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2RGB)
            overlay_alpha = rgba[..., 3]
            if np.count_nonzero(overlay_alpha > 0) == 0:
                continue

            scale_hi = 0.85 if intensity == "heavy" else 0.45
            scale_lo = 0.28 if intensity == "heavy" else 0.12
            scale = rng.uniform(scale_lo, scale_hi)
            new_w = max(4, int(target_w * scale))
            new_h = max(4, int(new_w * overlay_rgb.shape[0] / max(1, overlay_rgb.shape[1])))
            if new_h > target_h * (1.15 if intensity == "heavy" else 0.75):
                new_h = max(4, int(target_h * (1.15 if intensity == "heavy" else 0.75)))
                new_w = max(4, int(new_h * overlay_rgb.shape[1] / max(1, overlay_rgb.shape[0])))

            overlay_rgb = cv2.resize(overlay_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            overlay_alpha = cv2.resize(overlay_alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
            angle = rng.uniform(-35.0, 35.0)
            center = (new_w / 2.0, new_h / 2.0)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            overlay_rgb = cv2.warpAffine(overlay_rgb, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            overlay_alpha = cv2.warpAffine(overlay_alpha, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            contrast = rng.uniform(0.85, 1.20)
            brightness = rng.uniform(-16.0, 16.0)
            overlay_rgb = np.clip(overlay_rgb.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)

            center_point = _random_point_in_mask(target_mask, rng)
            if center_point is None:
                continue
            cx, cy = center_point
            px0 = max(0, min(image.shape[1] - new_w, cx - new_w // 2))
            py0 = max(0, min(image.shape[0] - new_h, cy - new_h // 2))
            px1 = min(image.shape[1], px0 + new_w)
            py1 = min(image.shape[0], py0 + new_h)
            crop_w = px1 - px0
            crop_h = py1 - py0
            if crop_w <= 0 or crop_h <= 0:
                continue

            full_alpha = np.zeros_like(target_mask, dtype=np.uint8)
            full_rgb = image.copy()
            alpha_crop = overlay_alpha[:crop_h, :crop_w]
            alpha_crop = cv2.GaussianBlur(alpha_crop, (0, 0), 1.0)
            full_alpha[py0:py1, px0:px1] = alpha_crop
            full_alpha = cv2.bitwise_and(full_alpha, target_mask)
            damage_mask = np.where(full_alpha > 4, 255, 0).astype(np.uint8)
            category_min_ratio = min_damage_area_ratio
            if category in {"glass_cracks", "lamp_broken"}:
                category_min_ratio = min(category_min_ratio, 0.0005)
            if not _passes_damage_mask_quality(damage_mask, target_mask, category_min_ratio, max_damage_area_ratio):
                continue

            full_rgb[py0:py1, px0:px1] = overlay_rgb[:crop_h, :crop_w]
            return _blend_overlay(image, full_rgb, full_alpha), damage_mask, category

        return image, np.zeros_like(target_mask), None


def _apply_damage(
    image: np.ndarray,
    target_masks: Dict[str, np.ndarray],
    target_labels: Sequence[sly.Label],
    rng: random.Random,
    enable_scratches: bool,
    enable_dents: bool,
    intensity: str,
    scratch_probability: float,
    dent_probability: float,
    use_png_overlays: bool,
    overlay_probability: float,
    min_damage_area_ratio: float,
    max_damage_area_ratio: float,
) -> Tuple[np.ndarray, List[str]]:
    damage_types: List[str] = []
    if not enable_scratches and not enable_dents:
        return image, damage_types
    mask = target_masks["all"]
    if _mask_area(mask) <= 0:
        return image, damage_types

    part_kinds = {_part_kind(label) for label in target_labels}
    body_mask = target_masks["body"] if _mask_area(target_masks["body"]) > 0 else mask
    glass_mask = target_masks["glass"]
    lamp_mask = target_masks["lamp"]
    scratch_mask = mask
    dent_mask = body_mask if part_kinds & {"body", "trim", "wheel"} else lamp_mask
    scuff_mask = body_mask if part_kinds & {"body", "trim", "wheel"} else lamp_mask
    overlay_categories = _allowed_overlay_categories(target_labels)

    min_ratio, max_ratio = _ratio_limits(intensity, min_damage_area_ratio, max_damage_area_ratio)
    before_mean = float(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).mean())
    working = image.copy()

    do_scratch = enable_scratches and rng.random() < scratch_probability
    do_dent = enable_dents and rng.random() < dent_probability
    do_scuff = intensity == "heavy" and rng.random() < 0.65
    do_overlay = use_png_overlays and rng.random() < overlay_probability
    do_glass_overlay = use_png_overlays and _mask_area(glass_mask) > 0 and rng.random() < overlay_probability
    do_lamp_overlay = use_png_overlays and _mask_area(lamp_mask) > 0 and rng.random() < overlay_probability
    do_glass_crack = "glass" in part_kinds and enable_scratches and (
        rng.random() < (0.45 if intensity == "light" else 0.70 if intensity == "medium" else 0.95)
    )
    if not do_scratch and not do_dent:
        if enable_scratches and (not enable_dents or rng.random() < 0.5):
            do_scratch = True
        elif enable_dents:
            do_dent = True

    if do_glass_overlay:
        working, damage_mask, overlay_name = PngOverlayRenderer().render(
            working, glass_mask, rng, intensity, min_ratio, max_ratio, ["glass_cracks"]
        )
        if overlay_name and _mask_area(damage_mask) > 0:
            damage_types.append(overlay_name)

    if do_lamp_overlay:
        working, damage_mask, overlay_name = PngOverlayRenderer().render(
            working, lamp_mask, rng, intensity, min_ratio, max_ratio, ["lamp_broken"]
        )
        if overlay_name and _mask_area(damage_mask) > 0:
            damage_types.append(overlay_name)

    if do_overlay:
        overlay_mask = mask
        general_categories = [cat for cat in overlay_categories if cat not in {"glass_cracks", "lamp_broken"}]
        if not general_categories:
            general_categories = ["scratches"]
        if overlay_categories and set(overlay_categories).issubset({"glass_cracks", "scratches"}):
            overlay_mask = glass_mask if _mask_area(glass_mask) > 0 else mask
        elif overlay_categories and "lamp_broken" in overlay_categories and not (part_kinds & {"body", "trim", "wheel"}):
            overlay_mask = lamp_mask if _mask_area(lamp_mask) > 0 else mask
        working, damage_mask, overlay_name = PngOverlayRenderer().render(
            working, overlay_mask, rng, intensity, min_ratio, max_ratio, general_categories
        )
        if overlay_name and _mask_area(damage_mask) > 0:
            damage_types.append(overlay_name)

    if do_dent and _mask_area(dent_mask) > 0:
        working, damage_mask = DentRenderer().render(working, dent_mask, rng, intensity, min_ratio, max_ratio)
        if _mask_area(damage_mask) > 0:
            damage_types.append("dent")
    if do_glass_crack and _mask_area(glass_mask) > 0:
        working, damage_mask = GlassCrackRenderer().render(working, glass_mask, rng, intensity, min_ratio, max_ratio)
        if _mask_area(damage_mask) > 0:
            damage_types.append("glass_crack")
    if do_scuff and _mask_area(scuff_mask) > 0:
        working, damage_mask = ScuffRenderer().render(working, scuff_mask, rng, intensity, min_ratio, max_ratio)
        if _mask_area(damage_mask) > 0:
            damage_types.append("scuff")
    if do_scratch:
        working, damage_mask = ScratchRenderer().render(working, scratch_mask, rng, intensity, min_ratio, max_ratio)
        if _mask_area(damage_mask) > 0:
            damage_types.append("scratch")

    after_mean = float(cv2.cvtColor(working, cv2.COLOR_RGB2GRAY).mean())
    if before_mean - after_mean > 4.0:
        return image, []

    working[mask == 0] = image[mask == 0]
    return working, damage_types


def _select_labels(
    labels: Sequence[sly.Label],
    damage_count: int,
    prefer_adjacent: bool,
    rng: random.Random,
) -> List[sly.Label]:
    if len(labels) <= damage_count:
        return list(labels)

    picked = [rng.choice(labels)]
    if damage_count == 1:
        return picked

    if prefer_adjacent:
        target_points = _polygon_points(picked[0])
        target_center = _polygon_center(target_points)
        remaining = [lbl for lbl in labels if lbl not in picked]
        remaining.sort(key=lambda lbl: _distance_sq(target_center, _polygon_center(_polygon_points(lbl))))
        picked.extend(remaining[: damage_count - 1])
        return picked

    remaining = [lbl for lbl in labels if lbl not in picked]
    picked.extend(rng.sample(remaining, k=damage_count - 1))
    return picked


def _distance_sq(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def _ensure_damage_tag_metas(api: sly.Api, project_id: int, project_meta: sly.ProjectMeta) -> sly.ProjectMeta:
    required = [
        sly.TagMeta("synthetic_damage", sly.TagValueType.NONE, applicable_to=sly.TagApplicableTo.IMAGES_ONLY),
        sly.TagMeta("damage_types", sly.TagValueType.ANY_STRING, applicable_to=sly.TagApplicableTo.IMAGES_ONLY),
        sly.TagMeta("generator_version", sly.TagValueType.ANY_STRING, applicable_to=sly.TagApplicableTo.IMAGES_ONLY),
    ]
    updated_meta = project_meta
    changed = False
    for tag_meta in required:
        if updated_meta.get_tag_meta(tag_meta.name) is None:
            updated_meta = updated_meta.add_tag_meta(tag_meta)
            changed = True
    if changed:
        api.project.update_meta(project_id, updated_meta.to_json())
        updated_meta = sly.ProjectMeta.from_json(api.project.get_meta(project_id))
    return updated_meta


def _damage_img_tags(project_meta: sly.ProjectMeta, damage_types: Sequence[str]) -> sly.TagCollection:
    tags = sly.TagCollection()
    synthetic_meta = project_meta.get_tag_meta("synthetic_damage")
    types_meta = project_meta.get_tag_meta("damage_types")
    version_meta = project_meta.get_tag_meta("generator_version")
    if synthetic_meta is not None:
        tags = tags.add(sly.Tag(synthetic_meta))
    if types_meta is not None:
        tags = tags.add(sly.Tag(types_meta, "/".join(sorted(set(damage_types)))))
    if version_meta is not None:
        tags = tags.add(sly.Tag(version_meta, GENERATOR_VERSION))
    return tags


def _merge_img_tags(base_tags: sly.TagCollection, extra_tags: sly.TagCollection) -> sly.TagCollection:
    merged = base_tags.clone()
    for tag in extra_tags:
        if merged.has_key(tag.key()):
            merged = merged.remove_items([tag.key()])
        merged = merged.add(tag)
    return merged


def run_damage_synthesis(
    source_dataset_id: int,
    target_dataset_id: int,
    n_results: int,
    damage_count_min: int,
    damage_count_max: int,
    allow_mask_compress: bool,
    allow_mask_unchanged: bool,
    prefer_adjacent: bool,
    allowed_classes: Optional[Sequence[str]] = None,
    enable_scratches: bool = True,
    enable_dents: bool = True,
    damage_intensity: str = "medium",
    scratch_probability: float = 0.75,
    dent_probability: float = 0.45,
    multi_part_probability: float = 0.30,
    max_damaged_parts_per_event: int = 3,
    use_png_overlays: bool = False,
    overlay_probability: float = 0.25,
    heavy_damage_probability: float = 0.0,
    min_damage_area_ratio: float = 0.002,
    max_damage_area_ratio: float = 0.35,
    image_id_filter: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    max_images: Optional[int] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    api = sly.Api.from_env()
    source_dataset = api.dataset.get_info_by_id(source_dataset_id)
    if source_dataset is None:
        raise ValueError(f"Source dataset not found: {source_dataset_id}")
    target_dataset = api.dataset.get_info_by_id(target_dataset_id)
    if target_dataset is None:
        raise ValueError(f"Target dataset not found: {target_dataset_id}")
    if source_dataset.project_id != target_dataset.project_id:
        raise ValueError("Source and target datasets must belong to the same project")

    project_meta = sly.ProjectMeta.from_json(api.project.get_meta(source_dataset.project_id))
    project_meta = _ensure_damage_tag_metas(api, source_dataset.project_id, project_meta)
    images = api.image.get_list(source_dataset_id)
    if image_id_filter:
        allowed_ids = {int(img_id) for img_id in image_id_filter}
        images = [info for info in images if info.id in allowed_ids]
    if max_images is not None and max_images > 0:
        images = images[: max_images]

    if damage_count_min < 1 or damage_count_max < 1:
        raise ValueError("Damage count range must be >= 1")
    if damage_count_min > damage_count_max:
        raise ValueError("Damage count min must be <= max")
    if not allow_mask_compress and not allow_mask_unchanged:
        raise ValueError("At least one mask mode must be enabled")
    if not enable_scratches and not enable_dents:
        raise ValueError("At least one damage type must be enabled")
    if damage_intensity not in {"light", "medium", "heavy"}:
        raise ValueError("Damage intensity must be light, medium or heavy")
    if not 0.0 <= scratch_probability <= 1.0:
        raise ValueError("Scratch probability must be between 0 and 1")
    if not 0.0 <= dent_probability <= 1.0:
        raise ValueError("Dent probability must be between 0 and 1")
    if not 0.0 <= multi_part_probability <= 1.0:
        raise ValueError("Multi-part probability must be between 0 and 1")
    if not 0.0 <= overlay_probability <= 1.0:
        raise ValueError("Overlay probability must be between 0 and 1")
    if not 0.0 <= heavy_damage_probability <= 1.0:
        raise ValueError("Heavy damage probability must be between 0 and 1")
    if not 0.0 <= min_damage_area_ratio <= 1.0 or not 0.0 <= max_damage_area_ratio <= 1.0:
        raise ValueError("Damage area ratios must be between 0 and 1")
    if min_damage_area_ratio >= max_damage_area_ratio:
        raise ValueError("Min damage area ratio must be < max damage area ratio")
    if max_damaged_parts_per_event < 1:
        raise ValueError("Max damaged parts per event must be >= 1")

    rng = random.Random(seed)
    stats = {
        "source_dataset_id": source_dataset_id,
        "target_dataset_id": target_dataset_id,
        "total_images": len(images),
        "processed_images": 0,
        "created_images": 0,
        "skipped_images": 0,
        "failed_images": 0,
        "started_at": time.monotonic(),
    }

    if progress_cb is not None:
        progress_cb({**stats, "processed": 0, "total": len(images)})

    with tempfile.TemporaryDirectory(prefix="sly_car_destroyer_") as tmp_dir:
        for idx, image_info in enumerate(images, start=1):
            try:
                ann_json = api.annotation.download_json(image_info.id)
                ann = sly.Annotation.from_json(ann_json, project_meta)
                labels = [lbl for lbl in ann.labels if isinstance(lbl.geometry, sly.Polygon)]
                if allowed_classes:
                    allowed_set = {name.strip() for name in allowed_classes if str(name).strip()}
                    if len(allowed_set) > 0:
                        labels = [lbl for lbl in labels if lbl.obj_class.name in allowed_set]
                if len(labels) == 0:
                    stats["skipped_images"] += 1
                    stats["processed_images"] += 1
                    continue

                local_path = os.path.join(tmp_dir, f"{image_info.id}_{image_info.name}")
                api.image.download_path(image_info.id, local_path)
                base_image = np.array(Image.open(local_path).convert("RGB"), dtype=np.uint8)
                image_size = (base_image.shape[1], base_image.shape[0])

                label_masks = {id(label): _label_mask(label, image_size) for label in labels}
                for result_idx in range(n_results):
                    working_image = base_image.copy()
                    new_labels = list(ann.labels)
                    generated_damage_types: List[str] = []

                    for retry_idx in range(MAX_RESULT_RETRIES):
                        candidate_image = base_image.copy()
                        candidate_damage_types: List[str] = []
                        current_damage = rng.randint(damage_count_min, damage_count_max)
                        current_damage = min(current_damage, len(labels))

                        for _ in range(current_damage):
                            event_intensity = (
                                "heavy"
                                if damage_intensity == "heavy" or rng.random() < heavy_damage_probability
                                else damage_intensity
                            )
                            event_multi_part_probability = multi_part_probability
                            event_max_parts = max_damaged_parts_per_event
                            if event_intensity == "heavy":
                                event_multi_part_probability = max(event_multi_part_probability, 0.75)
                                event_max_parts = max(event_max_parts, 3)
                            targets = _select_damage_group(
                                labels,
                                label_masks,
                                rng,
                                event_multi_part_probability if prefer_adjacent else 0.0,
                                event_max_parts,
                            )
                            target_masks = _smart_damage_targets(targets, label_masks, image_size)
                            next_image, event_types = _apply_damage(
                                candidate_image,
                                target_masks,
                                targets,
                                rng,
                                enable_scratches=enable_scratches,
                                enable_dents=enable_dents,
                                intensity=event_intensity,
                                scratch_probability=scratch_probability,
                                dent_probability=dent_probability,
                                use_png_overlays=use_png_overlays,
                                overlay_probability=overlay_probability,
                                min_damage_area_ratio=min_damage_area_ratio,
                                max_damage_area_ratio=max_damage_area_ratio,
                            )
                            if event_types:
                                candidate_image = next_image
                                candidate_damage_types.extend(event_types)

                        if candidate_damage_types:
                            working_image = candidate_image
                            generated_damage_types = candidate_damage_types
                            if retry_idx > 0:
                                sly.logger.debug(
                                    f"Damage synthesis succeeded after {retry_idx + 1} attempts "
                                    f"for image id={image_info.id}, result={result_idx + 1}"
                                )
                            break

                    if not generated_damage_types:
                        sly.logger.warning(
                            f"Skipped output after {MAX_RESULT_RETRIES} damage attempts: "
                            f"image id={image_info.id}, result={result_idx + 1}"
                        )
                        stats["skipped_images"] += 1
                        continue

                    stem, ext = os.path.splitext(image_info.name)
                    if ext == "":
                        ext = ".png"
                    new_name = f"{stem}_dmg_{result_idx + 1}{ext}"
                    out_path = os.path.join(tmp_dir, new_name)
                    Image.fromarray(working_image).save(out_path)

                    new_ann = sly.Annotation(
                        img_size=ann.img_size,
                        labels=new_labels,
                        img_tags=_merge_img_tags(ann.img_tags, _damage_img_tags(project_meta, generated_damage_types)),
                    )
                    new_info = api.image.upload_path(target_dataset_id, new_name, out_path)
                    api.annotation.upload_ann(new_info.id, new_ann)
                    stats["created_images"] += 1

                stats["processed_images"] += 1
            except Exception as exc:
                sly.logger.exception(f"Failed to process image id={image_info.id}")
                stats["failed_images"] += 1
                stats["processed_images"] += 1
                if progress_cb is not None:
                    progress_cb({"error": str(exc), "image_id": image_info.id})

            if progress_cb is not None:
                progress_cb({**stats, "processed": idx, "total": len(images)})

    stats["elapsed_seconds"] = time.monotonic() - float(stats["started_at"])
    return stats


def run_damage_synthesis_smoke() -> Dict[str, Any]:
    """Placeholder backend hook for simple smoke test import."""
    return {"status": "ok"}

