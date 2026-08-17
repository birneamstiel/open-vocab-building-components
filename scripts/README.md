# Manual demos and probes

These entry points reuse the installed `reusevision` package. They do not carry
independent provider request or response-parsing logic.

Run a single SAM3 detection and render its canonical predictions:

```bash
uv run python scripts/demos/sam3.py path/to/image.jpg \
  --classes "door" "door handle"
```

Inspect a SigLIP2 ranking using the same class-catalog loader and label mapping
as the classification evaluator:

```bash
uv run python scripts/demos/siglip2.py path/to/image.jpg \
  --classes-json path/to/classes.json --top-k 5
```

`scripts/probes/compare_gemini_masks.py` is a manual diagnostic, not a pytest
test. It sends the same image and candidate labels through both OpenRouter and
the native Gemini API, so running it can incur API usage charges:

```bash
uv run python scripts/probes/compare_gemini_masks.py path/to/image.jpg \
  --classes "door handle" "door hinge" --env-file .env
```

Use `--help` on any script for checkpoint, model, cache, and output options.
