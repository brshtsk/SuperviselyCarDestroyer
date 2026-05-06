# Supervisely app: car destroyer (smoke test)

This is a smoke-test Supervisely app with UI only. Buttons do not run any backend logic yet.

## Purpose

The app will eventually generate synthetic damage on car parts and upload results into a target dataset.
For now, it only verifies that the app can be uploaded and opened in Supervisely.

## UI fields (placeholders)

- `Source dataset ID`
- `Target dataset ID`
- `n` (results per image)
- `Damage count` (number of parts to affect)
- `Allow mask compression`
- `Allow mask unchanged`
- `Random seed`

## Run locally (optional)

```bash
python -m uvicorn src.app:server --host 0.0.0.0 --port 8000
```

## Notes

- Buttons are intentionally non-functional in this smoke-test build.

