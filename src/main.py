import os
import random
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
import supervisely as sly


GENERATOR_VERSION = "simple_v2"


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


def _mask_area(mask: Image.Image) -> int:
    return int(np.count_nonzero(np.array(mask, dtype=np.uint8)))


def _mask_intersects(a: Image.Image, b: Image.Image) -> bool:
    return ImageChops.multiply(a, b).getbbox() is not None


def _union_masks(masks: Sequence[Image.Image], size: Tuple[int, int]) -> Image.Image:
    union = Image.new("L", size, 0)
    for mask in masks:
        union = ImageChops.lighter(union, mask)
    return union


def _label_mask(label: sly.Label, size: Tuple[int, int]) -> Image.Image:
    return _mask_from_polygon(_polygon_points(label), size)


def _neighbor_labels(
    target: sly.Label,
    labels: Sequence[sly.Label],
    label_masks: Dict[int, Image.Image],
    dilate_px: int = 25,
) -> List[sly.Label]:
    # A part is considered adjacent when a small dilation of the target touches it.
    kernel = max(3, dilate_px | 1)
    target_mask = label_masks[id(target)]
    dilated = target_mask.filter(ImageFilter.MaxFilter(kernel))
    return [
        label
        for label in labels
        if label is not target and _mask_intersects(dilated, label_masks[id(label)])
    ]


def _select_damage_group(
    labels: Sequence[sly.Label],
    label_masks: Dict[int, Image.Image],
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


def _random_point_in_mask(mask_np: np.ndarray, rng: random.Random) -> Optional[Tuple[int, int]]:
    ys, xs = np.nonzero(mask_np > 0)
    if len(xs) == 0:
        return None
    idx = rng.randrange(len(xs))
    return int(xs[idx]), int(ys[idx])


def _local_ellipse_mask(mask: Image.Image, rng: random.Random, intensity: str) -> Optional[Image.Image]:
    mask_np = np.array(mask, dtype=np.uint8)
    area = int(np.count_nonzero(mask_np))
    if area <= 0:
        return None

    bbox = mask.getbbox()
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    part_w = max(1, x1 - x0)
    part_h = max(1, y1 - y0)
    scale = 0.12 if intensity == "light" else 0.18

    for _ in range(24):
        center = _random_point_in_mask(mask_np, rng)
        if center is None:
            return None
        cx, cy = center
        rx = max(5, int(rng.uniform(0.6, 1.1) * min(part_w, part_h) * scale))
        ry = max(4, int(rx * rng.uniform(0.35, 0.75)))
        angle = rng.uniform(0.0, np.pi)

        yy, xx = np.mgrid[0 : mask.size[1], 0 : mask.size[0]]
        dx = xx - cx
        dy = yy - cy
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        xr = dx * cos_a + dy * sin_a
        yr = -dx * sin_a + dy * cos_a
        local_np = ((xr / rx) ** 2 + (yr / ry) ** 2 <= 1.0).astype(np.uint8) * 255
        local_np = np.minimum(local_np, mask_np)
        local = Image.fromarray(local_np, "L")
        if _passes_damage_mask_quality(local, mask):
            return local
    return None


def _passes_damage_mask_quality(damage_mask: Image.Image, union_mask: Image.Image) -> bool:
    union_area = _mask_area(union_mask)
    damage_area = _mask_area(damage_mask)
    if union_area <= 0 or damage_area <= 0:
        return False

    ratio = damage_area / float(union_area)
    if ratio < 0.002 or ratio > 0.22:
        return False

    # The synthetic event must stay local and must not effectively cover the whole part group.
    return ratio < 0.55 and _mask_intersects(damage_mask, union_mask)


def _clip_rgba_to_mask(layer: Image.Image, mask: Image.Image) -> Image.Image:
    rgba = layer.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    mask_np = np.array(mask, dtype=np.float32) / 255.0
    arr[..., 3] = (arr[..., 3].astype(np.float32) * mask_np).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def _draw_curved_scratch(
    size: Tuple[int, int],
    local_mask: Image.Image,
    rng: random.Random,
    intensity: str,
) -> Image.Image:
    # Several close curved strokes with a pale core and soft dark rim read better than straight black lines.
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    shadow = Image.new("RGBA", size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    draw_shadow = ImageDraw.Draw(shadow)
    bbox = local_mask.getbbox()
    if bbox is None:
        return overlay

    x0, y0, x1, y1 = bbox
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    base_angle = rng.uniform(-0.8, 0.8)
    length = rng.uniform(0.45, 0.85) * max(w, h)
    cx = rng.uniform(x0 + w * 0.25, x1 - w * 0.25)
    cy = rng.uniform(y0 + h * 0.25, y1 - h * 0.25)
    dx = np.cos(base_angle) * length / 2.0
    dy = np.sin(base_angle) * length / 2.0
    nx = -np.sin(base_angle)
    ny = np.cos(base_angle)
    curve = rng.uniform(-0.22, 0.22) * length
    stroke_count = rng.randint(2, 4 if intensity == "light" else 5)

    for stroke_idx in range(stroke_count):
        offset = (stroke_idx - (stroke_count - 1) / 2.0) * rng.uniform(2.0, 4.5)
        points: List[Tuple[float, float]] = []
        steps = rng.randint(7, 11)
        for step in range(steps):
            t = step / float(steps - 1)
            bend = np.sin(t * np.pi) * curve
            jitter = rng.uniform(-1.2, 1.2)
            x = cx - dx + 2.0 * dx * t + nx * (offset + bend + jitter)
            y = cy - dy + 2.0 * dy * t + ny * (offset + bend + jitter)
            points.append((x, y))

        width = rng.randint(1, 2 if intensity == "light" else 3)
        shadow_points = [(x + 1.0, y + 1.0) for x, y in points]
        draw_shadow.line(shadow_points, fill=(15, 15, 15, 45), width=width + 2, joint="curve")
        draw_overlay.line(points, fill=(230, 225, 210, 95), width=width, joint="curve")
        if rng.random() < 0.65:
            draw_overlay.line(points, fill=(255, 250, 230, 55), width=1, joint="curve")

    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=1.2))
    overlay = Image.alpha_composite(shadow, overlay.filter(ImageFilter.GaussianBlur(radius=0.45)))
    return _clip_rgba_to_mask(overlay, local_mask)


def _draw_soft_dent(
    image: Image.Image,
    local_mask: Image.Image,
    rng: random.Random,
    intensity: str,
) -> Image.Image:
    base = image.convert("RGB")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox = local_mask.getbbox()
    if bbox is None:
        return base

    x0, y0, x1, y1 = bbox
    w = x1 - x0
    h = y1 - y0
    shift_x = max(2, int(w * 0.12)) * rng.choice([-1, 1])
    shift_y = max(1, int(h * 0.08)) * rng.choice([-1, 1])
    alpha_shadow = 42 if intensity == "light" else 62
    alpha_highlight = 28 if intensity == "light" else 42

    shadow_box = (x0 + shift_x, y0 + shift_y, x1 + shift_x, y1 + shift_y)
    highlight_box = (x0 - shift_x, y0 - shift_y, x1 - shift_x, y1 - shift_y)
    draw.ellipse(shadow_box, fill=(20, 20, 22, alpha_shadow))
    draw.ellipse(highlight_box, fill=(245, 240, 225, alpha_highlight))
    draw.ellipse((x0, y0, x1, y1), outline=(25, 25, 25, 28), width=1)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(2.0, min(w, h) * 0.10)))
    overlay = _clip_rgba_to_mask(overlay, local_mask)
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _apply_damage(
    image: Image.Image,
    mask: Image.Image,
    rng: random.Random,
    enable_scratches: bool,
    enable_dents: bool,
    intensity: str,
    scratch_probability: float,
    dent_probability: float,
) -> Tuple[Image.Image, List[str]]:
    damage_types: List[str] = []
    if not enable_scratches and not enable_dents:
        return image, damage_types

    local_mask = _local_ellipse_mask(mask, rng, intensity)
    if local_mask is None:
        return image, damage_types

    before_mean = float(np.array(image.convert("L"), dtype=np.float32).mean())
    working = image.convert("RGB")

    do_scratch = enable_scratches and rng.random() < scratch_probability
    do_dent = enable_dents and rng.random() < dent_probability
    if not do_scratch and not do_dent:
        if enable_scratches and (not enable_dents or rng.random() < 0.5):
            do_scratch = True
        elif enable_dents:
            do_dent = True

    if do_dent:
        working = _draw_soft_dent(working, local_mask, rng, intensity)
        damage_types.append("dent")
    if do_scratch:
        scratch_layer = _draw_curved_scratch(working.size, local_mask, rng, intensity)
        working = Image.alpha_composite(working.convert("RGBA"), scratch_layer).convert("RGB")
        damage_types.append("scratch")

    after_mean = float(np.array(working.convert("L"), dtype=np.float32).mean())
    if before_mean - after_mean > 4.0:
        return image, []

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
    if damage_intensity not in {"light", "medium"}:
        raise ValueError("Damage intensity must be light or medium")
    if not 0.0 <= scratch_probability <= 1.0:
        raise ValueError("Scratch probability must be between 0 and 1")
    if not 0.0 <= dent_probability <= 1.0:
        raise ValueError("Dent probability must be between 0 and 1")
    if not 0.0 <= multi_part_probability <= 1.0:
        raise ValueError("Multi-part probability must be between 0 and 1")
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
                base_image = Image.open(local_path).convert("RGB")

                for result_idx in range(n_results):
                    working_image = base_image.copy()
                    new_labels = list(ann.labels)
                    label_masks = {id(label): _label_mask(label, working_image.size) for label in labels}
                    current_damage = rng.randint(damage_count_min, damage_count_max)
                    current_damage = min(current_damage, len(labels))
                    generated_damage_types: List[str] = []

                    for _ in range(current_damage):
                        targets = _select_damage_group(
                            labels,
                            label_masks,
                            rng,
                            multi_part_probability if prefer_adjacent else 0.0,
                            max_damaged_parts_per_event,
                        )
                        union_mask = _union_masks([label_masks[id(target)] for target in targets], working_image.size)
                        next_image, event_types = _apply_damage(
                            working_image,
                            union_mask,
                            rng,
                            enable_scratches=enable_scratches,
                            enable_dents=enable_dents,
                            intensity=damage_intensity,
                            scratch_probability=scratch_probability,
                            dent_probability=dent_probability,
                        )
                        if event_types:
                            working_image = next_image
                            generated_damage_types.extend(event_types)

                    if not generated_damage_types:
                        stats["skipped_images"] += 1
                        continue

                    stem, ext = os.path.splitext(image_info.name)
                    if ext == "":
                        ext = ".png"
                    new_name = f"{stem}_dmg_{result_idx + 1}{ext}"
                    out_path = os.path.join(tmp_dir, new_name)
                    working_image.save(out_path)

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

