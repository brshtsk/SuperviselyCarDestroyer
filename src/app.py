import os
from typing import Any, List

import supervisely as sly
from supervisely.app.widgets import Button, Card, Checkbox, Container, Field, Input, InputNumber, Text


source_dataset_input = Input(value="", placeholder="e.g. 12345")
target_dataset_input = Input(value="", placeholder="e.g. 67890")

n_results_input = InputNumber(min=1, max=20, step=1, value=3)
damage_count_input = InputNumber(min=1, max=5, step=1, value=2)

allow_mask_compress = Checkbox(content="Allow mask compression", checked=True)
allow_mask_unchanged = Checkbox(content="Allow mask unchanged", checked=True)

seed_input = Input(value="", placeholder="optional")

run_button = Button("Run smoke test", button_type="primary")

status_text = Text("", status="text")
summary_text = Text("", status="text")


controls = Card(
    title="Car Destroyer (Smoke Test)",
    content=Container(
        [
            Field(content=source_dataset_input, title="Source dataset ID"),
            Field(content=target_dataset_input, title="Target dataset ID"),
            Field(content=n_results_input, title="n (results per image)"),
            Field(content=damage_count_input, title="Damage count"),
            Field(content=allow_mask_compress, title="Allow mask compression"),
            Field(content=allow_mask_unchanged, title="Allow mask unchanged"),
            Field(content=seed_input, title="Random seed"),
            run_button,
        ]
    ),
)

results = Card(
    title="Status",
    content=Container([status_text, summary_text]),
)

layout = Container([controls, results])
app = sly.Application(layout=layout)
server = app.get_server()


@run_button.click
def run_smoke() -> None:
    status_text.set("Smoke test: button wired, backend not implemented.", status="info")
    summary_text.set("No changes were made.", status="text")


if __name__ == "__main__":
    import uvicorn

    sly.logger.info("Starting Supervisely app: Car Destroyer (Smoke Test)")
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(server, host=host, port=port, log_level="info")

