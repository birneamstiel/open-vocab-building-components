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
HF_TOKEN=...
```

`WANDB_API_KEY` is required for both providers. `OPENROUTER_API_KEY` is required when `--provider openrouter`.
`GEMINI_API_KEY` or `GOOGLE_API_KEY` is required when `--provider gemini`.
`HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` is optional for Hugging Face downloads, but can be useful for authenticated SigLIP2 access or rate limits.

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

### Zero-shot classification
`--provider siglip2` uses the local Hugging Face pipeline and falls back to `google/siglip2-so400m-patch14-384` when `--model` is omitted.
`--provider openrouter` requires both `OPENROUTER_API_KEY` in the `.env` file and an explicit `--model`.

```
uv run python zero_shot_classification.py eval-one \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-classification \
  --provider siglip2 \
  --classes-json "evaluation_dataset/UC4/uc4_classes.json" \
  --images-json "evaluation_dataset/UC4/uc4_images.json" \
  --model google/siglip2-so400m-patch14-384 \
  --output-root runs \
  --image-name "8df2f85f-eddb-4a6a-9393-1ca58a5747b3.jpg"
```

```
uv run python zero_shot_classification.py eval-all \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-classification \
  --provider siglip2 \
  --classes-json "evaluation_dataset/UC4/uc4_classes.json" \
  --images-json "evaluation_dataset/UC4/uc4_images.json" \
  --model google/siglip2-so400m-patch14-384 \
  --output-root runs \
  --top-k 5 \
  --max-images 10
```

```
uv run python zero_shot_classification.py eval-one \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-classification \
  --provider openrouter \
  --classes-json "evaluation_dataset/UC4/uc4_classes.json" \
  --images-json "evaluation_dataset/UC4/uc4_images.json" \
  --model openai/gpt-4o \
  --reasoning-effort low \
  --output-root runs \
  --top-k 5 \
  --image-name "8df2f85f-eddb-4a6a-9393-1ca58a5747b3.jpg"
```
