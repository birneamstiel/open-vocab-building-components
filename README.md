# Open-vocabulary evaluation for building reuse audits
This repository contains the accompanying code for the paper **Addressing the Long Tail of Building Component Reuse through Open-Vocabulary Vision: Image-Based Analysis of Building Components in On-Site Audits**.

The paper investigates how recent open-vocabulary vision models can support pre-deconstruction audits (PDAs) for building component reuse. These audits are carried out before demolition or refurbishment to document existing materials and components and assess their potential for reuse, recycling, or disposal. In current practice, this process relies heavily on manual on-site inspection, photographic documentation, and expert assessment. Building reuse makes automated image analysis particularly challenging because relevant components form a heterogeneous long tail: beyond common elements such as doors and windows, audits encounter many specific products, fixtures, fittings, and building-service components that are difficult to represent with a fixed set of classes.

To explore where open-vocabulary approaches can assist this process, the paper maps four activities from reuse-oriented audits to established computer-vision tasks: scene-level identification, quantity estimation, detailed classification, and sub-component segmentation. The models are evaluated on image data derived from real-world commercial building audits, with the broader aim of assessing their potential to support more scalable digital inventories of the existing building stock.

![Overview of open-vocabulary vision tasks for pre-deconstruction audits](docs/fig01.jpg)

*Figure 1. Open-vocabulary vision tasks supporting the two stages of a pre-deconstruction audit (PDA), from initial component identification and quantity estimation to detailed classification and sub-component segmentation.*

This repository provides the evaluation framework used for these experiments. It benchmarks multimodal LLMs and other open-vocabulary vision models across the four use cases using shared datasets, metrics, and outputs. Reuse-oriented activities are mapped to conventional computer-vision tasks such as object detection, instance segmentation or image classification so that different model families can be evaluated within a common setup.

The implementation is organized by task and inference provider:

- task CLIs select datasets and evaluation settings;
- providers contain only backend-specific inference logic;
- evaluation packages compute provider-independent metrics and visualizations;
- local artifacts are always written, with optional Weights & Biases reporting.

See architecture section, [dataset formats](docs/datasets.md),
and [output contracts](docs/outputs.md) for details.

## Evaluated use cases

The paper frames four reuse-oriented PDA use cases. Detection is the umbrella
term used in this repository for instance predictions represented by bounding
boxes, masks, or both.

| Use case | PDA stage | CV formulation | Main metrics | Command |
| --- | --- | --- | --- | --- |
| Scene-level identification | Stage 1: preliminary assessment | Open-vocabulary bbox detection with image-level class recovery | `ILR`, `AP50BOX`, `ZHCR` | `reusevision-detection --iou-type bbox` |
| Quantity estimation | Stage 1: preliminary assessment | Detection-derived or direct per-class counting | `MAE`, `NAE` | `reusevision-counting` |
| Detailed classification | Stage 2: detailed testing | Zero-shot image classification | `Acc@5` | `reusevision-classification` |
| Sub-component segmentation | Stage 2: detailed testing | Promptable instance segmentation | `AP50SEG` | `reusevision-detection --iou-type segm` |

For details have a look at the [eCAADe paper]() (published end of September).

## Supported models and providers


| Model name | Version / size / checkpoint | Model family | Provider/backend | Scene-level identification | Quantity estimation | Detailed classification | Sub-component segmentation | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemini | `google/gemini-2.5-pro` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | partial | Use native Gemini for segmentation-heavy AP runs because the OpenRouter Gemini path can return unreliable mask payloads. |
| Gemini | `gemini-2.5-pro` | multimodal large language model | `gemini` | yes | no | no | yes | Native Gemini is currently exposed only through `openrouter_ap.py`. |
| GPT-4o | `openai/gpt-4o` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | no documented support | Explicit example model for OpenRouter-based runs. |
| Qwen2.5-VL | `qwen/qwen2.5-vl-72b-instruct` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | no documented support | Explicit alias/example model for OpenRouter-based runs. |
| Qwen3-VL | `qwen/qwen3-vl-plus` | multimodal large language model | `openrouter` | yes | yes: `detect_then_count`, `direct_count` | yes | no documented support | Exposed through the `qwen3` alias in the counting utilities. |
| Qwen3.8-Max | `qwen/qwen3.8-max` | multimodal large language model | `openrouter` | yes | untested | untested | yes | Identification and segmentation are supported; remaining use cases are untested. |
| SigLIP2 | `google/siglip2-so400m-patch14-384` | vision-language encoder | `transformers` | no | no | yes | no | Default local zero-shot classification backend. |
| SAM3 | `sam3-local` run label | promptable segmentation foundation model | `sam3` | yes | yes: `detect_then_count` | no | yes | Actual weights are selected with `--sam3-checkpoint`. |
| YOLOE | `11s`, `11m`, `11l` | open-vocabulary real-time detector-segmentor | `Ultralytics` | yes | yes: `detect_then_count` | no | yes | `11l` is the default; aliases: `s`/`small`, `m`/`medium`, `l`/`large`. |

OpenRouter mask support depends on the selected model. Native Gemini is the
recommended Gemini path for segmentation-heavy runs because OpenRouter may omit
or alter mask payloads.

## Setup

Create and synchronize the `uv` environment:

```bash
uv venv
source .venv/bin/activate
uv sync
```

Install only the backend stacks you use:

```bash
uv sync --extra openrouter
uv sync --extra gemini
uv sync --extra siglip2
uv sync --extra yoloe
uv sync --extra sam3
uv sync --extra wandb
```

Extras can be combined, for example `uv sync --extra openrouter --extra wandb`,
or installed together with `uv sync --all-extras`. The base install contains
the datasets, metrics, local artifact writers, and visualization runtime.

SAM3 is pinned to upstream commit
`96914d2425f90a64f45ca977c2b5165418099543`. This revision uses complete
package discovery, so a normal wheel contains the `model`, `train`, `eval`,
and `agent` modules used by the adapter. The extra also constrains Setuptools to
a release that still provides the upstream runtime's deprecated
`pkg_resources` import. The older top-level `sam3/` checkout is left untouched
for local experimentation; it is not imported or packaged as first-party
`reusevision` source. If that checkout is installed editable, it overrides the
pinned wheel and is the user's responsibility to keep aligned.

The provider registry uses lazy imports, so importing or running one backend
does not initialize all other model stacks.

## Environment

Copy `.env.example` to a local ignored file such as `.env.local` and fill only
the credentials needed for the selected integrations:

```dotenv
OPENROUTER_API_KEY=...
GEMINI_API_KEY=...
GOOGLE_API_KEY=...
HF_TOKEN=...
HUGGINGFACE_HUB_TOKEN=...
WANDB_API_KEY=...
WANDB_ENTITY=...
```

- OpenRouter requires `OPENROUTER_API_KEY`.
- Native Gemini accepts `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
- Hugging Face credentials are optional for public SigLIP2 downloads but may
  help with authentication or rate limits.
- W&B credentials are required only when `--wandb-project` is supplied.
- When `--env-file` is explicitly supplied, required provider and W&B
  credentials must come from that file; ambient credentials do not fill gaps.
- For SigLIP2, `--cache-dir` overrides Hugging Face cache environment settings
  for the process and is passed to model/configuration/processor loading.

## Command structure

Each task supports `eval-one` and `eval-all`. Global environment/reporting
options precede the subcommand, as in:

```text
reusevision-<task> [--env-file ...] [--wandb-project ...] eval-one|eval-all [task options]
```

Use `--help` on a command and subcommand for the complete interface:

```bash
reusevision-detection --help
reusevision-counting --help
reusevision-classification --help
```

The historical root scripts remain compatibility entry points during the
migration:

- `python openrouter_ap.py` → detection;
- `python openrouter_counting.py` → counting;
- `python zero_shot_classification.py` → classification.

## Examples

Set portable paths for your local datasets:

```bash
export REUSE_COCO_JSON="/path/to/dataset_coco/annotations.json"
export REUSE_CLASSES_JSON="/path/to/classification/classes.json"
export REUSE_IMAGES_JSON="/path/to/classification/images.json"
```

### Quantity estimation

Run OpenRouter direct counting on a dataset:

```bash
uv run reusevision-counting \
  --env-file .env.local \
  --wandb-project reuse-counting \
  eval-all \
  --provider openrouter \
  --coco-json "$REUSE_COCO_JSON" \
  --model qwen/qwen2.5-vl-72b-instruct \
  --counting-mode direct_count \
  --output-root runs
```

For a local-only run, omit `--wandb-project`.

### Bounding-box detection

```bash
uv run reusevision-detection \
  --env-file .env.local \
  eval-all \
  --provider openrouter \
  --coco-json "$REUSE_COCO_JSON" \
  --model openai/gpt-4o \
  --iou-type bbox \
  --output-root runs
```

### Instance segmentation

```bash
uv run reusevision-detection \
  --env-file .env.local \
  eval-one \
  --provider gemini \
  --coco-json "$REUSE_COCO_JSON" \
  --model gemini-2.5-pro \
  --iou-type segm \
  --image-name "images/example.jpg" \
  --output-root runs
```

Pass `--predictions-json /path/to/coco-results.json` to evaluate stored COCO
predictions without live inference.

### Zero-shot classification

```bash
uv run reusevision-classification \
  --env-file .env.local \
  eval-all \
  --provider siglip2 \
  --classes-json "$REUSE_CLASSES_JSON" \
  --images-json "$REUSE_IMAGES_JSON" \
  --model google/siglip2-so400m-patch14-384 \
  --top-k 5 \
  --output-root runs
```

## Tests

The default suite uses generated fixtures and test doubles; it does not call
external APIs, download models, or create real W&B runs:

```bash
uv run pytest
```

Reviewed request/output contracts live under `tests/expected/`. Optional real
provider smoke tests should use explicit `api`, `model`, or `slow` markers and
remain excluded from the default suite.

## Notes on Package Architecture

`reusevision` separates benchmark tasks from inference backends. Detection is the
umbrella term used for instance predictions with bounding boxes, masks, or both.

```text
CLI
 ├─ dataset loader and record selection
 ├─ provider registry → provider capability → domain predictions
 ├─ task evaluator → metrics and optional visualization → task result
 └─ local/W&B reporters ← task result
```

### Subpackages

- `reusevision.cli` parses arguments, selects records and capabilities, composes
  the workflow, and maps failures to exit codes.
- `reusevision.domain` defines canonical predictions, inference metadata, errors,
  and the detection/direct-count/classification protocols.
- `reusevision.datasets` owns COCO and classification-manifest input formats.
- `reusevision.providers` owns SDK/model initialization, prompts, response
  parsing, and conversion from backend-native values to canonical predictions.
- `reusevision.evaluation` owns task loops, metrics, COCO conversion, and
  provider-independent visualization.
- `reusevision.reporting` persists local artifacts and optionally mirrors run
  results to Weights & Biases.


### Canonical inference contracts

- Detection boxes are absolute `(xmin, ymin, xmax, ymax)` coordinates in the
  original image's pixel coordinate system.
- Detection masks are full-original-image COCO RLE values with `(height, width)`
  dimensions.
- Direct counts are non-negative integers keyed by candidate class label.
- Classification predictions use exact candidate labels, scores in `[0, 1]`,
  and one-based ranks.

Provider adapters normalize their native values before returning. Detection
evaluation performs one provider-independent conversion from canonical boxes
and masks into COCO result entries.


## Citation

Citation metadata will be added when the accompanying paper is published.
