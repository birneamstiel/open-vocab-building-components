## Background

This repository contains several scripts for evaluating and benchmarking multi modal LLMs (and other open vocabulary capable vision models) on real-world use cases from <reuse-focused> on-site building audits. The use cases,  such as reusable building component identification in overview images, are mapped to traditional computer vision tasks (e.g. object detection, instance segmentation or image classification).

Structured by the different use cases, this repository contains 
* the structure for creating benchmark datasets from image data
* evaluation scripts utilizing different backends (e.g. openrouter for LLM-inference, native model setups for SAM3 and YOLOE) to run predictions on a dataset
* utility scripts for calculating metrics corresponding to the specific computer vision task and reporting for retrieving comparable results

[here maybe Figure 1]
### Supported Use Cases
Following the framing in the paper [ecaade2026_130_draft-10.pdf](ecaade2026_130_draft-10.pdf), the repository currently covers four reuse-oriented PDA use cases. These map audit tasks to standard computer-vision formulations so that different open-vocabulary model families can be evaluated in a shared setup.

| Use case | PDA stage | Purpose in the audit workflow | CV formulation in this repo | Main metrics used in the paper | Current script |
| --- | --- | --- | --- | --- | --- |
| Scene-level identification | Stage 1: preliminary assessment | Screen overview images against a predefined list of relevant building components to support first-pass inventory creation. | Open-vocabulary detection with image-level class recovery analysis. | `ILR`, `AP50BOX`, `ZHCR` | `openrouter_ap.py` |
| Quantity estimation | Stage 1: preliminary assessment | Estimate counts of repeated and standardized elements such as panels, tiles, or stacked dismantled products. | Instance counting from detected objects or direct per-class count prediction. | `MAE`, `NAE` | `openrouter_counting.py` |
| Detailed classification | Stage 2: detailed testing | Match close-up component images against product names or inventory categories to refine entries. | Zero-shot image classification. | `Acc@5` | `zero_shot_classification.py` |
| Sub-component segmentation | Stage 2: detailed testing | Localize meaningful sub-parts such as frame, glazing, fittings, or comparable internal component structure. | Promptable instance segmentation. | `AP50SEG` | `openrouter_ap.py --iou-type segm` |

For more details read the [eCAADe paper](ecaade2026_130_draft-10.pdf).

### Supported Models and Backends
The table below lists the model and backend combinations that are explicitly wired and tested. Other vision-capable OpenRouter models may also work when passed via `--model`, but might need some adjustments in parsing the detection and segmentation results.

| Model name | Version / size / checkpoint | Model family | Provider/backend | Scene-level identification | Quantity estimation | Detailed classification | Sub-component segmentation | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini | `google/gemini-2.5-pro` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | partial | Use native Gemini for segmentation-heavy AP runs because the OpenRouter Gemini path can return unreliable mask payloads. |
| Gemini | `gemini-2.5-pro` | multimodal large language model | `gemini` | yes | no | no | yes | Native Gemini is currently exposed only through `openrouter_ap.py`. |
| GPT-4o | `openai/gpt-4o` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | no documented support | Explicit example model for OpenRouter-based runs. |
| Qwen2.5-VL | `qwen/qwen2.5-vl-72b-instruct` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | no documented support | Explicit alias/example model for OpenRouter-based runs. |
| Qwen3-VL | `qwen/qwen3-vl-plus` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | no documented support | Exposed through the `qwen3` alias in the counting utilities. |
| SigLIP2 | `google/siglip2-so400m-patch14-384` | vision-language encoder | `transformers` | no | no | yes | no | Default local zero-shot classification backend. |
| SAM3 | `sam3-local` run label | promptable segmentation foundation model | `sam3` | yes | yes: `detect_then_count` | no | yes | Actual weights are selected with `--sam3-checkpoint`. |
| YOLOE | `11s`, `11m`, `11l` | open-vocabulary real-time detector-segmentor | `Ultralytics` | yes | yes: `detect_then_count` | no | yes | `11l` is the default; aliases: `s`/`small`, `m`/`medium`, `l`/`large`. |

Notes:
- `Scene-level identification` is evaluated through `openrouter_ap.py`, which reports image-level recall alongside COCO-style localization metrics.
- `Quantity estimation` is evaluated through `openrouter_counting.py`.
- `Detailed classification` is evaluated through `zero_shot_classification.py`.
- `Sub-component segmentation` refers to segmentation-capable runs in `openrouter_ap.py --iou-type segm`.

## Create an evaluation dataset

## How to evaluate


### Setup
```
uv venv
source .venv/bin/activate
uv sync
```

### Reporting
The scripts support either plain reporting by exporting csv files per run or via the wandb platform.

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
uv run python openrouter_counting.py \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-counting \
  eval-one \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model google/gemini-2.5-pro \
  --output-root runs \
  --image-name "JPEGImages/ec4390ce-spind.jpg"
```

```
uv run python openrouter_counting.py \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-counting \
  eval-all \
  --coco-json "evaluation_dataset/UC3/labelme-test/dataset_coco/annotations.json" \
  --model qwen/qwen2.5-vl-72b-instruct \
  --output-root runs
```

```
uv run python openrouter_ap.py \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-ap \
  eval-one \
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
uv run python zero_shot_classification.py \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-classification \
  eval-one \
  --provider siglip2 \
  --classes-json "evaluation_dataset/UC4/uc4_classes.json" \
  --images-json "evaluation_dataset/UC4/uc4_images.json" \
  --model google/siglip2-so400m-patch14-384 \
  --output-root runs \
  --image-name "8df2f85f-eddb-4a6a-9393-1ca58a5747b3.jpg"
```

```
uv run python zero_shot_classification.py \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-classification \
  eval-all \
  --provider siglip2 \
  --classes-json "evaluation_dataset/UC4/uc4_classes.json" \
  --images-json "evaluation_dataset/UC4/uc4_images.json" \
  --model google/siglip2-so400m-patch14-384 \
  --output-root runs \
  --top-k 5 \
  --max-images 10
```

```
uv run python zero_shot_classification.py \
  --env-file .env.local \
  --wandb-project long-tail-open-vocabulary-classification \
  eval-one \
  --provider openrouter \
  --classes-json "evaluation_dataset/UC4/uc4_classes.json" \
  --images-json "evaluation_dataset/UC4/uc4_images.json" \
  --model openai/gpt-4o \
  --reasoning-effort low \
  --output-root runs \
  --top-k 5 \
  --image-name "8df2f85f-eddb-4a6a-9393-1ca58a5747b3.jpg"
```

## Citation

## 
