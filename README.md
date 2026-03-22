### Setup
```
uv venv
source .venv/bin/activate
uv sync
```

### Environment
Create a `.env` file with:
```
WANDB_API_KEY=...
WANDB_ENTITY=...
OPENROUTER_API_KEY=...
GEMINI_API_KEY=...
GOOGLE_API_KEY=...
```

`WANDB_API_KEY` is required for both providers. `OPENROUTER_API_KEY` is required when `--provider openrouter`.
`GEMINI_API_KEY` or `GOOGLE_API_KEY` is required when `--provider gemini`.

### Example usage
```
uv run python openrouter_counting.py eval-one \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-counting \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model google/gemini-2.5-pro \
  --output-root runs \
  --image-name "JPEGImages/ec4390ce-spind.jpg"
```

```
uv run python openrouter_counting.py eval-all \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-counting \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model qwen/qwen2.5-vl-72b-instruct \
  --output-root runs
```

```
uv run python openrouter_ap.py eval-one \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-ap \
  --provider gemini \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model gemini-2.5-pro \
  --output-root runs \
  --iou-type segm \
  --image-name "JPEGImages/ec4390ce-spind.jpg"
```

Dataset runs log:
- final aggregate dataset metrics
- per-image summary and per-class error tables
- core local output files as W&B artifacts
