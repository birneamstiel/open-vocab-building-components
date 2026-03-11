


### Setup
```
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```


### Example usage
```
uv run python openrouter_counting.py eval-one \
  --env-file .env.local \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model google/gemini-2.5-pro \
  --output-root runs \
  --image-name "JPEGImages/ec4390ce-spind.jpg"
```

```
uv run python openrouter_counting.py eval-all \
  --env-file .env.local \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model qwen/qwen2.5-vl-72b-instruct \
  --output-root runs
```