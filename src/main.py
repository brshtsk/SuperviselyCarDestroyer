import os
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import supervisely as sly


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


def _mask_from_polygon(points: Sequence[Tuple[float, float]], size: Tuple[int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(points, fill=255)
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


def _apply_damage(
    image: Image.Image,
    mask: Image.Image,
    rng: random.Random,
    enable_scratches: bool,
    enable_dents: bool,
) -> Image.Image:
    base_rgb = image.convert("RGB")
    base_np = np.array(base_rgb, dtype=np.float32)
    mask_np = np.array(mask, dtype=np.uint8)
    mask_bool = mask_np > 0

    if np.any(mask_bool) and (enable_scratches or enable_dents):
        intensity = rng.uniform(0.12, 0.28)
        base_np[mask_bool] = base_np[mask_bool] * (1.0 - intensity)

    base_np = np.clip(base_np, 0, 255).astype(np.uint8)
    base_rgba = Image.fromarray(base_np, "RGB").convert("RGBA")

    overlay = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox = mask.getbbox()
    if bbox is not None and (enable_scratches or enable_dents):
        x0, y0, x1, y1 = bbox
        if enable_scratches:
            line_count = rng.randint(4, 10)
            for _ in range(line_count):
                x_start = rng.randint(x0, max(x0, x1 - 1))
                y_start = rng.randint(y0, max(y0, y1 - 1))
                x_end = rng.randint(x0, max(x0, x1 - 1))
                y_end = rng.randint(y0, max(y0, y1 - 1))
                width = rng.randint(1, 2)
                draw.line((x_start, y_start, x_end, y_end), fill=(30, 30, 30, 140), width=width)

        if enable_dents:
            dent_count = rng.randint(1, 3)
            for _ in range(dent_count):
                radius = rng.randint(8, 18)
                cx = rng.randint(x0, max(x0, x1 - 1))
                cy = rng.randint(y0, max(y0, y1 - 1))
                draw.ellipse(
                    (cx - radius, cy - radius, cx + radius, cy + radius),
                    fill=(20, 20, 20, 110),
                )

    overlay_np = np.array(overlay, dtype=np.uint8)
    if overlay_np.size > 0:
        overlay_np[..., 3] = (overlay_np[..., 3].astype(np.float32) * (mask_np / 255.0)).astype(np.uint8)
    overlay = Image.fromarray(overlay_np, "RGBA")

    composed = Image.alpha_composite(base_rgba, overlay)
    return composed.convert("RGB")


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
                base_image = Image.open(local_path).convert("RGB")

                for result_idx in range(n_results):
                    working_image = base_image.copy()
                    new_labels = list(ann.labels)
                    current_damage = rng.randint(damage_count_min, damage_count_max)
                    current_damage = min(current_damage, len(labels))
                    targets = _select_labels(labels, current_damage, prefer_adjacent, rng)

                    for target in targets:
                        points = _polygon_points(target)
                        mask_points = points
                        compress = False
                        if allow_mask_compress and allow_mask_unchanged:
                            compress = rng.random() < 0.5
                        elif allow_mask_compress:
                            compress = True
                        elif allow_mask_unchanged:
                            compress = False

                        if compress:
                            scale = rng.uniform(0.70, 0.90)
                            mask_points = _scale_polygon(points, scale, working_image.size)
                            compressed_geom = sly.Polygon(
                                exterior=[sly.PointLocation(row=y, col=x) for x, y in mask_points]
                            )
                            new_labels = [
                                lbl
                                if lbl is not target
                                else sly.Label(
                                    geometry=compressed_geom,
                                    obj_class=target.obj_class,
                                    tags=target.tags,
                                )
                                for lbl in new_labels
                            ]

                        mask = _mask_from_polygon(mask_points, working_image.size)
                        working_image = _apply_damage(
                            working_image,
                            mask,
                            rng,
                            enable_scratches=enable_scratches,
                            enable_dents=enable_dents,
                        )

                    stem, ext = os.path.splitext(image_info.name)
                    if ext == "":
                        ext = ".png"
                    new_name = f"{stem}_dmg_{result_idx + 1}{ext}"
                    out_path = os.path.join(tmp_dir, new_name)
                    working_image.save(out_path)

                    new_ann = sly.Annotation(
                        img_size=ann.img_size,
                        labels=new_labels,
                        img_tags=ann.img_tags,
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

