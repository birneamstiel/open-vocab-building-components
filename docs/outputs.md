# Evaluation outputs

Every command writes a timestamped run directory beneath `--output-root` before
optional W&B reporting. Local files are the source of truth.

The structural refactor preserves the established task-specific artifact names
for compatibility. The common concepts are:

- a run/config JSON containing task, dataset, provider, model, and effective
  options;
- an aggregate `summary.json`;
- per-image details and a tabular per-image summary;
- a per-class table;
- normalized predictions where the task produces them;
- provider-independent visualizations when spatial predictions are available.

## Detection

Detection retains:

```text
run.json
summary.json
predictions.json
per_image_details.jsonl
per_image_summary.csv
per_class_ap.csv
visualizations/
```

`summary.json` contains the requested bbox/segmentation COCO metrics plus
image-level recall and zero-hit class-rate summaries.

## Counting

Counting retains:

```text
run.json
summary.json
summary.csv
per_class_abs_error.csv
per_image_details.jsonl
visualizations/
```

Visualizations are present only for `detect_then_count`, because direct count
responses have no spatial instances.

## Classification

Classification retains:

```text
config.json
summary.json
per_image_predictions.jsonl
per_image_summary.csv
per_class_summary.csv
```

## Compatibility and versioning

Prompts, request schemas, metric keys, CSV columns, and output filenames are
treated as public experiment contracts. A future standardization of names should
add an explicit output schema version rather than silently changing existing
artifacts.

W&B mirrors selected metrics, tables, and local files. It is a reporting sink;
metric computation does not depend on it.

