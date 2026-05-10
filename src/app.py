import os
from typing import Any, Dict, List, Optional

import supervisely as sly
from supervisely.app.widgets import Button, Card, Checkbox, Container, Field, Input, InputNumber, Text

try:
    from supervisely.app.widgets import Progress
except Exception:
    Progress = None

try:
    from .main import run_damage_synthesis, _parse_seed
except ImportError:
    from main import run_damage_synthesis, _parse_seed


source_dataset_input = Input(value="", placeholder="e.g. 12345")
target_dataset_input = Input(value="", placeholder="e.g. 67890")

n_results_input = InputNumber(min=1, max=20, step=1, value=3)
damage_count_min_input = InputNumber(min=1, max=5, step=1, value=1)
damage_count_max_input = InputNumber(min=1, max=5, step=1, value=2)
class_filter_input = Input(value="", placeholder="e.g. hood, front-door, mirror")
image_ids_input = Input(value="", placeholder="e.g. 123, 456, 789")

allow_mask_compress = Checkbox(content="Allow mask compression (legacy, off by default)", checked=False)
allow_mask_unchanged = Checkbox(content="Allow mask unchanged", checked=True)
prefer_adjacent = Checkbox(content="Prefer adjacent parts", checked=True)
enable_scratches = Checkbox(content="Enable scratches", checked=True)
enable_dents = Checkbox(content="Enable dents", checked=True)
damage_intensity_input = Input(value="medium", placeholder="light, medium or heavy")
scratch_probability_input = InputNumber(min=0, max=1, step=0.05, value=0.75)
dent_probability_input = InputNumber(min=0, max=1, step=0.05, value=0.45)
multi_part_probability_input = InputNumber(min=0, max=1, step=0.05, value=0.30)
max_damaged_parts_input = InputNumber(min=1, max=3, step=1, value=3)
use_png_overlays_input = Checkbox(content="Use PNG overlays", checked=False)
overlay_probability_input = InputNumber(min=0, max=1, step=0.05, value=0.25)
heavy_damage_probability_input = InputNumber(min=0, max=1, step=0.05, value=0.0)
min_damage_area_ratio_input = InputNumber(min=0, max=1, step=0.01, value=0.002)
max_damage_area_ratio_input = InputNumber(min=0, max=1, step=0.01, value=0.35)

max_images_input = InputNumber(min=0, max=10000, step=1, value=0)
seed_input = Input(value="", placeholder="optional")

run_button = Button("Run synthesis", button_type="primary")

status_text = Text("", status="text")
summary_text = Text("", status="text")
progress_text = Text("", status="text")
eta_text = Text("", status="text")
progress = Progress() if Progress is not None else None


result_widgets: List[Any] = [status_text, summary_text, progress_text, eta_text]
if progress is not None:
    result_widgets.append(progress)


controls = Card(
    title="Car Destroyer",
    content=Container(
        [
            Field(content=source_dataset_input, title="Source dataset ID"),
            Field(content=target_dataset_input, title="Target dataset ID"),
            Field(content=n_results_input, title="n (results per image)"),
            Field(content=damage_count_min_input, title="Damage count min"),
            Field(content=damage_count_max_input, title="Damage count max"),
            Field(content=class_filter_input, title="Class filter (comma-separated)"),
            Field(content=image_ids_input, title="Image IDs (optional)"),
            Field(content=max_images_input, title="Max images (0 = all)"),
            Field(content=allow_mask_compress, title="Allow mask compression"),
            Field(content=allow_mask_unchanged, title="Allow mask unchanged"),
            Field(content=prefer_adjacent, title="Prefer adjacent parts"),
            Field(content=enable_scratches, title="Enable scratches"),
            Field(content=enable_dents, title="Enable dents"),
            Field(content=damage_intensity_input, title="Damage intensity"),
            Field(content=scratch_probability_input, title="Scratch probability"),
            Field(content=dent_probability_input, title="Dent probability"),
            Field(content=multi_part_probability_input, title="Multi-part probability"),
            Field(content=max_damaged_parts_input, title="Max parts per damage"),
            Field(content=use_png_overlays_input, title="Use PNG overlays"),
            Field(content=overlay_probability_input, title="Overlay probability"),
            Field(content=heavy_damage_probability_input, title="Heavy damage probability"),
            Field(content=min_damage_area_ratio_input, title="Min damage area ratio"),
            Field(content=max_damage_area_ratio_input, title="Max damage area ratio"),
            Field(content=seed_input, title="Random seed"),
            run_button,
        ]
    ),
)

results = Card(title="Status", content=Container(result_widgets))
layout = Container([controls, results])
app = sly.Application(layout=layout)
server = app.get_server()


def _parse_positive_int(value: Any, field_name: str) -> int:
    text = str(value).strip()
    parsed = int(text)
    if parsed < 1:
        raise ValueError(f"{field_name} must be >= 1")
    return parsed


def _parse_image_ids(value: Any) -> List[int]:
    raw = str(value).replace("\n", " ").replace(",", " ")
    parts = [chunk.strip() for chunk in raw.split() if chunk.strip()]
    ids: List[int] = []
    for part in parts:
        parsed = int(part)
        if parsed < 1:
            raise ValueError("Image IDs must be >= 1")
        ids.append(parsed)
    return ids


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {sec}s"
    if minutes > 0:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def _set_progress(current: int, total: int) -> None:
    if progress is None:
        return

    try:
        if hasattr(progress, "set_total"):
            progress.set_total(total)

        if hasattr(progress, "set_current_value"):
            progress.set_current_value(current)
        elif hasattr(progress, "set_current"):
            progress.set_current(current)
        elif hasattr(progress, "update"):
            progress.update(current)
    except Exception:
        sly.logger.debug("Progress widget update skipped due to API mismatch")


@run_button.click
def run_synthesis() -> None:
    try:
        source_dataset_id = _parse_positive_int(source_dataset_input.get_value(), "Source dataset ID")
        target_dataset_id = _parse_positive_int(target_dataset_input.get_value(), "Target dataset ID")
    except Exception as exc:
        status_text.set(f"Error: {exc}", status="error")
        return

    n_results = int(n_results_input.get_value())
    damage_min = int(damage_count_min_input.get_value())
    damage_max = int(damage_count_max_input.get_value())
    max_images_raw = int(max_images_input.get_value())
    max_images = max_images_raw if max_images_raw > 0 else None
    seed = _parse_seed(seed_input.get_value())

    allow_compress = bool(allow_mask_compress.is_checked())
    allow_unchanged = bool(allow_mask_unchanged.is_checked())
    scratches_on = bool(enable_scratches.is_checked())
    dents_on = bool(enable_dents.is_checked())
    damage_intensity = str(damage_intensity_input.get_value()).strip().lower()
    scratch_probability = float(scratch_probability_input.get_value())
    dent_probability = float(dent_probability_input.get_value())
    multi_part_probability = float(multi_part_probability_input.get_value())
    max_damaged_parts = int(max_damaged_parts_input.get_value())
    use_png_overlays = bool(use_png_overlays_input.is_checked())
    overlay_probability = float(overlay_probability_input.get_value())
    heavy_damage_probability = float(heavy_damage_probability_input.get_value())
    min_damage_area_ratio = float(min_damage_area_ratio_input.get_value())
    max_damage_area_ratio = float(max_damage_area_ratio_input.get_value())
    if not allow_compress and not allow_unchanged:
        status_text.set("Error: enable at least one mask mode", status="error")
        return
    if not scratches_on and not dents_on:
        status_text.set("Error: enable at least one damage type", status="error")
        return
    if damage_min < 1 or damage_max < 1 or damage_min > damage_max:
        status_text.set("Error: invalid damage count range", status="error")
        return
    if damage_intensity not in {"light", "medium", "heavy"}:
        status_text.set("Error: damage intensity must be light, medium or heavy", status="error")
        return
    if min_damage_area_ratio >= max_damage_area_ratio:
        status_text.set("Error: min damage area ratio must be < max damage area ratio", status="error")
        return
    prefer_adj = bool(prefer_adjacent.is_checked())
    class_filter_raw = str(class_filter_input.get_value()).strip()
    class_filter = [name.strip() for name in class_filter_raw.split(",") if name.strip()]
    image_ids_raw = image_ids_input.get_value()
    image_ids = _parse_image_ids(image_ids_raw) if str(image_ids_raw).strip() else []

    status_text.set("Running synthesis...", status="text")
    summary_text.set("", status="text")
    progress_text.set("", status="text")
    eta_text.set("", status="text")
    _set_progress(0, 1)

    def _on_progress(data: Dict[str, Any]) -> None:
        processed = int(data.get("processed", 0))
        total = int(data.get("total", 0))
        created = int(data.get("created_images", 0))
        failed = int(data.get("failed_images", 0))
        skipped = int(data.get("skipped_images", 0))
        elapsed = float(data.get("elapsed_seconds", 0.0))

        _set_progress(processed, max(total, 1))
        progress_text.set(
            f"Progress: {processed}/{total} | created: {created} | skipped: {skipped} | failed: {failed}",
            status="text",
        )
        if processed > 0:
            avg = elapsed / processed if elapsed > 0 else 0.0
            remaining = max(total - processed, 0)
            eta_text.set(f"ETA: {_format_duration(avg * remaining)} | avg: {avg:.2f} s/img", status="text")

    try:
        result = run_damage_synthesis(
            source_dataset_id=source_dataset_id,
            target_dataset_id=target_dataset_id,
            n_results=n_results,
            damage_count_min=damage_min,
            damage_count_max=damage_max,
            allow_mask_compress=allow_compress,
            allow_mask_unchanged=allow_unchanged,
            prefer_adjacent=prefer_adj,
            allowed_classes=class_filter,
            enable_scratches=scratches_on,
            enable_dents=dents_on,
            damage_intensity=damage_intensity,
            scratch_probability=scratch_probability,
            dent_probability=dent_probability,
            multi_part_probability=multi_part_probability,
            max_damaged_parts_per_event=max_damaged_parts,
            use_png_overlays=use_png_overlays,
            overlay_probability=overlay_probability,
            heavy_damage_probability=heavy_damage_probability,
            min_damage_area_ratio=min_damage_area_ratio,
            max_damage_area_ratio=max_damage_area_ratio,
            image_id_filter=image_ids,
            seed=seed,
            max_images=max_images,
            progress_cb=_on_progress,
        )
    except Exception as exc:
        sly.logger.exception("Damage synthesis failed")
        status_text.set(f"Error: {exc}", status="error")
        return

    status_text.set("Done", status="success")
    summary_text.set(
        "\n".join(
            [
                f"source dataset: {result.get('source_dataset_id')}",
                f"target dataset: {result.get('target_dataset_id')}",
                f"processed images: {result.get('processed_images')}",
                f"created images: {result.get('created_images')}",
                f"skipped images: {result.get('skipped_images')}",
                f"failed images: {result.get('failed_images')}",
                f"elapsed: {_format_duration(float(result.get('elapsed_seconds', 0.0)))}",
            ]
        ),
        status="text",
    )


if __name__ == "__main__":
    import uvicorn

    sly.logger.info("Starting Supervisely app: Car Destroyer")
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(server, host=host, port=port, log_level="info")

