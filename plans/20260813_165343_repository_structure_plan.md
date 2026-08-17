# Repository restructuring plan

## Status and scope

Implemented on 2026-08-13. The repository now uses the task-oriented
`src/reuse_eval` package described below, with `detection` as the umbrella term
for bounding-box and instance-segmentation evaluation.

The implementation retains the three root compatibility shims, preserves the
established scientific/request/output contracts through automated tests, and
keeps the user-owned `main.py` and nested `sam3/` checkout untouched. SAM3 is
instead available as an exact, optional upstream dependency. Empty speculative
directories such as `scripts/datasets/` were intentionally not created.

The rest of this document records the rationale, target boundaries, migration
sequence, and acceptance criteria used for the implementation.

## Executive recommendation

Turn the repository into an installable `src/reuse_eval` package organized along two independent axes:

- **Task/evaluation logic:** detection, counting, and classification.
- **Inference backend logic:** OpenRouter, native Gemini, SAM3, YOLOE, and SigLIP2.

Expose one CLI module and console command per task:

- `reuse-eval-detection`: scene-level identification and sub-component segmentation.
- `reuse-eval-counting`: quantity estimation.
- `reuse-eval-classification`: detailed zero-shot classification.

Bounding-box detection and instance segmentation should stay together under **detection**. In this repository, `detection` is the umbrella term for instance-level predictions represented by boxes, masks, or both. The two modes already share dataset traversal, instance predictions, COCO conversion, most reporting, and the current `--iou-type bbox|segm|both` switch. Splitting them would duplicate orchestration without creating a useful boundary.

Provider modules should do only backend-specific work: loading a model/client, constructing backend requests, parsing native responses, and normalizing those responses into provider-neutral prediction objects. They should not know about COCO evaluation, dataset iteration, task metrics, CSV files, run directories, or W&B.

Evaluation modules should own the use-case/task logic and consume normalized predictions without branching on provider names.

## Why the current layout needs a structural refactor

The public workflows are task-oriented, but much of the internal code still reflects the first OpenRouter counting implementation:

- [`openrouter_counting_utils.py`](../openrouter_counting_utils.py) is about 2,000 lines and combines COCO dataset access, environment loading, four-provider initialization/dispatch, OpenRouter prompting and parsing, counting metrics, visualization, file persistence, W&B, and evaluation loops.
- [`openrouter_ap_utils.py`](../openrouter_ap_utils.py) is about 2,100 lines and combines OpenRouter inference, four provider-response converters, mask/box geometry, offline prediction validation, COCO metrics, ILR, ZHCR, visualization, persistence, W&B, and orchestration. It also imports shared infrastructure from the counting module.
- [`zero_shot_classification.py`](../zero_shot_classification.py) is about 1,100 lines and contains its CLI, dataset representation, provider dispatch, evaluation loop, metrics, output writing, and W&B integration.
- Native Gemini, SAM3, and YOLOE are exposed through a file named `openrouter_ap.py`; the filenames no longer describe the supported backends.
- Classification and Gemini modules import generic functionality from `openrouter_counting_utils.py`, coupling unrelated tasks to counting terminology.
- Provider lists, defaults, environment handling, and reasoning-effort rules are duplicated across entry points and can drift.
- [`sam3_inference.py`](../sam3_inference.py) mixes reusable provider inference with demo-only visualization and file-writing helpers.
- [`evaluate_siglip2.py`](../evaluate_siglip2.py) duplicates classification catalog parsing, while [`test_openrouter_gemini.py`](../test_openrouter_gemini.py) is a manual probe rather than an automated pytest test and duplicates image/JSON/mask helpers.
- The three production CLIs have different output details even though they all create comparable experiment runs.

The existing split between `*_inference.py` and `*_utils.py` was useful while capabilities were being added, but the generic utility modules have accumulated too many responsibilities.

## Proposed target structure

```text
evaluation_scripts/
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example
│
├── src/
│   └── reuse_eval/
│       ├── __init__.py
│       ├── config.py
│       │
│       ├── cli/
│       │   ├── __init__.py
│       │   ├── common.py
│       │   ├── detection.py
│       │   ├── counting.py
│       │   └── classification.py
│       │
│       ├── domain/
│       │   ├── __init__.py
│       │   ├── predictions.py
│       │   ├── capabilities.py
│       │   └── errors.py
│       │
│       ├── datasets/
│       │   ├── __init__.py
│       │   ├── coco.py
│       │   └── classification.py
│       │
│       ├── providers/
│       │   ├── __init__.py
│       │   ├── registry.py
│       │   ├── openrouter/
│       │   │   ├── __init__.py
│       │   │   ├── client.py
│       │   │   ├── detection.py
│       │   │   ├── counting.py
│       │   │   └── classification.py
│       │   ├── gemini/
│       │   │   ├── __init__.py
│       │   │   ├── client.py
│       │   │   └── detection.py
│       │   ├── sam3/
│       │   │   ├── __init__.py
│       │   │   ├── runtime.py
│       │   │   └── detection.py
│       │   ├── yoloe/
│       │   │   ├── __init__.py
│       │   │   ├── runtime.py
│       │   │   └── detection.py
│       │   └── siglip2/
│       │       ├── __init__.py
│       │       ├── runtime.py
│       │       └── classification.py
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── detection/
│       │   │   ├── __init__.py
│       │   │   ├── evaluator.py
│       │   │   ├── coco.py
│       │   │   ├── metrics.py
│       │   │   ├── prediction_io.py
│       │   │   └── visualization.py
│       │   ├── counting/
│       │   │   ├── __init__.py
│       │   │   ├── evaluator.py
│       │   │   ├── metrics.py
│       │   │   └── visualization.py
│       │   └── classification/
│       │       ├── __init__.py
│       │       ├── evaluator.py
│       │       └── metrics.py
│       │
│       └── reporting/
│           ├── __init__.py
│           ├── artifacts.py
│           └── wandb.py
│
├── scripts/
│   ├── demos/
│   │   ├── sam3.py
│   │   └── siglip2.py
│   ├── probes/
│   │   └── compare_gemini_masks.py
│   └── datasets/
│       └── README.md
│
├── tests/
│   ├── conftest.py
│   ├── expected/
│   ├── unit/
│   │   ├── datasets/
│   │   ├── evaluation/
│   │   ├── providers/
│   │   └── reporting/
│   └── integration/
│       └── cli/
│
├── docs/
│   ├── architecture.md
│   ├── datasets.md
│   └── outputs.md
│
└── plans/
```

Notes about this tree:

- Do not create empty directories merely to match the diagram. Add `scripts/datasets/` when the currently undocumented dataset-building workflow has real, reproducible commands.
- Keep generated `runs/`, provider caches, model checkpoints, and datasets outside version control. They are runtime data, not source packages.
- Do not put the upstream SAM3 implementation inside `src/reuse_eval/providers/sam3/`; that directory is only the adapter owned by this project.
- Avoid reviving broad modules named `utils.py`. Small helpers should live in the module whose responsibility they serve, such as `reporting/artifacts.py` or `evaluation/detection/coco.py`.

## Module responsibilities and dependency boundaries

### `cli/`

Owns only the user-facing command interface:

- `argparse` parser construction;
- CLI defaults and help text;
- conversion from parsed arguments into typed task options;
- user-facing validation that does not require loading a model;
- selecting a provider capability through the registry;
- result printing and exit-code handling.

It must not contain dataset evaluation loops, inference request construction, metric calculations, W&B table construction, or visualization logic.

`cli/common.py` should contain only genuinely shared argument helpers and output/error formatting. Task-specific flags stay in the relevant task CLI.

### `domain/`

Defines the small provider-neutral contracts shared by providers and evaluators. Suggested types are:

- `DetectionPrediction`: class label, confidence, absolute original-image bounding box, optional full-image mask, and optional diagnostic metadata;
- `CountPrediction`: per-class non-negative counts and optional confidence/diagnostic metadata;
- `ClassificationPrediction`: class label, score, and rank;
- `InferenceMetadata`: provider, model/checkpoint, input dimensions, and timing/token metadata when available;
- capability protocols for detection, direct counting, and classification.

Use absolute pixel coordinates in one documented convention, preferably `xyxy`, and require masks to match the original image dimensions. Each provider converts its native representation—OpenRouter's 0–1000 coordinates, Gemini's box-local encoded masks, SAM3 RLE, or YOLOE normalized boxes/polygons—before returning. The task layer then performs one provider-independent conversion to COCO `xywh` and RLE.

Do not force all backends through one large base class. Use small capability protocols:

```text
DetectionProvider.predict_instances(...)  -> DetectionResult
DirectCountProvider.predict_counts(...)   -> CountResult
ClassificationProvider.classify(...)      -> ClassificationResult
```

This models actual support cleanly:

- counting in `detect_then_count` mode accepts a detection capability and derives counts;
- counting in `direct_count` mode requires the direct-count capability;
- detection requires boxes and optionally requires masks based on `--iou-type`;
- classification requires the classification capability.

Capability checks should happen before loading heavyweight models. OpenRouter capabilities may need to be declared per model rather than only per provider because segmentation support varies by model.

### `datasets/`

Owns input formats and image resolution:

- `coco.py`: the current `CocoDataset`, class modes (`present_only`, `all`, `evaluated_images`), image lookup/path resolution, category mappings, and ground-truth access used by detection and counting;
- `classification.py`: `ClassificationClassCatalog`, `ClassificationImageRecord`, `ClassificationDataset`, and validation of the class/image manifests.

Dataset modules do not perform inference, compute aggregate metrics, create runs, or report to W&B.

The semantics of `present_only` and `evaluated_images` should be documented explicitly because they use ground-truth information to choose prompts and can materially affect benchmark interpretation.

### `providers/`

Contains only concrete backend integration:

- client/model/runtime initialization;
- credentials needed by that backend;
- model aliases, checkpoint selection, and backend-specific inference options;
- prompts and structured response schemas;
- SDK/model calls;
- native response parsing and normalization into `domain` predictions;
- provider/model capability declarations.

It must not import `evaluation`, `datasets`, or `reporting`. Provider calls receive an image and candidate labels/options rather than a full dataset object.

`providers/registry.py` maps provider names to lazily imported factories and capability declarations. Lazy imports are important so an OpenRouter command does not require Torch, SAM3, Transformers, Ultralytics, and Google SDKs to import successfully.

### `evaluation/`

Contains the task-specific benchmark logic:

- `detection/evaluator.py`: record selection, inference/offline-prediction flow, per-image collection, and result assembly for bbox and segmentation;
- `detection/coco.py`: the single normalized-prediction-to-COCO adapter and COCOeval invocation;
- `detection/metrics.py`: AP summaries, per-class AP, image-level recall, and zero-hit class rate;
- `detection/prediction_io.py`: validation/loading of `--predictions-json`; offline predictions are an input source, not a fake provider;
- `detection/visualization.py`: provider-independent box/mask rendering;
- `counting/evaluator.py`: both direct-count and detect-then-count workflows;
- `counting/metrics.py`: MAE, RMSE, NAE, SRE, per-class errors, and aggregate summaries;
- `counting/visualization.py`: provider-independent detection visualization when spatial predictions exist;
- `classification/evaluator.py`: per-record inference and dataset orchestration;
- `classification/metrics.py`: top-1/top-k accuracy and per-class summaries.

Each task should have one evaluator that accepts a selected list of records. `eval-one` and `eval-all` should differ in record selection and presentation, not duplicate the underlying evaluation loop.

Evaluation code may depend on `domain` and `datasets`. It must not import provider SDKs, concrete reporters, or branch on strings such as `provider == "sam3"`.

### `reporting/`

Owns experiment outputs:

- `artifacts.py`: run-directory creation, safe names, JSON/JSONL/CSV writes, artifact manifests, and stable output paths;
- `wandb.py`: W&B run creation, metric/table logging, summaries, and artifact upload.

The evaluator should produce task result objects. Local persistence and W&B should consume those results rather than being interleaved with metric calculation. The CLI is the composition layer that wires the selected provider, evaluator, and reporters together; this wiring should remain small and declarative.

The desired dependency flow is:

```text
task CLI
   ├──> dataset loader and record selection
   ├──> provider registry ──> concrete provider ──> domain predictions
   ├──> task evaluator ──> task metrics/visualization ──> task result
   └──> reporters <───────────────────────────────────────┘
```

Important one-way rules:

```text
providers  ──> domain
datasets   ──> domain (only if shared types are needed)
evaluation ──> domain + datasets
reporting  ──> domain result contracts
cli        ──> config + datasets + providers + evaluation + reporting
```

There should be no imports from providers into evaluation/reporting and no imports between the three task packages.

## Proposed CLI surface

Declare console entry points in `pyproject.toml`:

```toml
[project.scripts]
reuse-eval-detection = "reuse_eval.cli.detection:main"
reuse-eval-counting = "reuse_eval.cli.counting:main"
reuse-eval-classification = "reuse_eval.cli.classification:main"
```

Keep the established `eval-one` and `eval-all` subcommands and the existing argument names during the structural migration. Examples of the intended shape are:

```text
reuse-eval-detection [shared options] eval-one --provider gemini \
  --coco-json ... --image-name ... --iou-type segm

reuse-eval-detection [shared options] eval-all --provider yoloe \
  --coco-json ... --iou-type both

reuse-eval-counting [shared options] eval-all --provider openrouter \
  --coco-json ... --counting-mode direct_count

reuse-eval-classification [shared options] eval-all --provider siglip2 \
  --classes-json ... --images-json ... --top-k 5
```

Why use `detection` rather than `ap` or separate bbox/segmentation commands:

- `ap` is a metric, not a task;
- in this repository, detection is the agreed umbrella term for instance predictions using boxes, masks, or both;
- the workflow supports both boxes and masks through the same provider and evaluator contracts;
- scene identification adds ILR and ZHCR, so it is broader than AP alone;
- the name remains valid if detection metrics beyond AP are added later.

For a transition period, the root scripts should be very small compatibility shims:

- `openrouter_ap.py` forwards to `reuse_eval.cli.detection.main`;
- `openrouter_counting.py` forwards to `reuse_eval.cli.counting.main`;
- `zero_shot_classification.py` forwards to `reuse_eval.cli.classification.main`.

This preserves current README commands, direct imports in tests, and downstream scripts while the new commands are introduced. Remove the shims only after users and documentation have migrated. A single umbrella `reuse-eval` command can be added later if desired, but it is not needed for this refactor and should not replace the per-task modules.

## Current-to-target code map

| Current file/responsibility | Proposed target | Notes |
| --- | --- | --- |
| `openrouter_ap.py` | `cli/detection.py` | Rename by task, not provider; keep a temporary root shim. |
| `openrouter_counting.py` | `cli/counting.py` | Keep parser/printing only; keep a temporary root shim. |
| CLI and printing in `zero_shot_classification.py` | `cli/classification.py` | Keep a temporary root shim. |
| `CocoDataset` and class-selection logic in `openrouter_counting_utils.py` | `datasets/coco.py` | Shared by detection and counting. |
| Classification catalog, records, and manifest loading | `datasets/classification.py` | Also reuse this in the SigLIP2 demo. |
| Generic env-file loading | `config.py` | Provider/reporting credential validation stays with the component that needs it. |
| OpenRouter client/model/image helpers | `providers/openrouter/client.py` | Shared only within the OpenRouter package. |
| OpenRouter detection/segmentation prompt, schema, parser, and request | `providers/openrouter/detection.py` | One backend adapter for bbox/segm options. |
| OpenRouter direct-count prompt, schema, parser, and request | `providers/openrouter/counting.py` | Implements direct-count capability. Detect-then-count reuses detection. |
| `openrouter_classification_inference.py` | `providers/openrouter/classification.py` | Keep label validation common via domain/provider-local helpers. |
| `gemini_inference.py` | `providers/gemini/client.py` and `providers/gemini/detection.py` | Gemini reasoning/model rules remain backend-specific. |
| Provider-only portions of `sam3_inference.py` | `providers/sam3/runtime.py` and `providers/sam3/detection.py` | Move demo rendering/output elsewhere. |
| `yoloe_inference.py` | `providers/yoloe/runtime.py` and `providers/yoloe/detection.py` | Normalize before returning to evaluators. |
| `siglip2_inference.py` | `providers/siglip2/runtime.py` and `providers/siglip2/classification.py` | Cache/model loading stays provider-specific. |
| Provider response converters in `openrouter_ap_utils.py` | Corresponding provider detection adapters | Providers return the same canonical instances; remove four-way conversion from evaluation. |
| COCO conversion, validation, and COCOeval | `evaluation/detection/coco.py` | One provider-independent implementation. |
| AP, per-class AP, ILR, and ZHCR | `evaluation/detection/metrics.py` | Keep metric names and thresholds stable initially. |
| AP evaluation loops | `evaluation/detection/evaluator.py` | One loop for selected images and bbox/segm/both. |
| Counting evaluation and aggregation | `evaluation/counting/{evaluator,metrics}.py` | Separate inference orchestration from metric math. |
| Classification evaluation and aggregation | `evaluation/classification/{evaluator,metrics}.py` | Split the current monolith. |
| Counting/AP visualization functions | Task-specific `visualization.py` modules | Consume canonical predictions; no provider branches. |
| Run-directory and JSON/JSONL/CSV helpers | `reporting/artifacts.py` | Preserve current filenames/schemas during migration. |
| W&B helpers across all three modules | `reporting/wandb.py` | Expose task-neutral primitives plus small task payload builders where necessary. |
| `sam3_demo.py` | `scripts/demos/sam3.py` | Manual use, not production CLI. |
| `evaluate_siglip2.py` | `scripts/demos/siglip2.py` | Reuse the production dataset/catalog and provider adapter. |
| `test_openrouter_gemini.py` | `scripts/probes/compare_gemini_masks.py` | Rename so its manual/probe status is unambiguous. Move reusable behavior into provider code/tests. |
| Placeholder `main.py` | Omit from target | Do not delete the untracked user file without confirming its purpose; it could later host an optional umbrella CLI. |

## Provider/task capability matrix

The registry should express capabilities instead of duplicating provider choice lists in each CLI.

| Provider | Detection boxes | Detection masks | Detect-then-count | Direct count | Classification |
| --- | --- | --- | --- | --- | --- |
| OpenRouter | yes | model-dependent | yes | yes | yes |
| Native Gemini | yes | yes for supported models/responses | technically derivable, not currently exposed | no | no |
| SAM3 | yes | yes | yes | no | no |
| YOLOE | yes | yes | yes | no | no |
| SigLIP2 | no | no | no | no | yes |

The matrix documents current behavior, not hypothetical support. Adding a new backend should usually require:

1. one concrete adapter implementing one or more capability protocols;
2. one lazy registry entry;
3. provider unit/contract tests;
4. no changes to task metrics or evaluation loops.

## Output and reporting structure

During the structural refactor, treat current output names, JSON keys, CSV columns, W&B keys, prompts, schemas, defaults, and exit behavior as public contracts. Moving code should not silently alter scientific results or downstream analysis inputs.

After parity is established, a separate versioned change can standardize every task run around a common shape such as:

```text
runs/<timestamp>_<task>_<provider>_<model>/
├── config.json
├── summary.json
├── predictions.json or predictions.jsonl
├── per_image.csv
├── per_class.csv
└── visualizations/
```

The README currently says local CSV reporting or W&B is supported, but all production CLIs require `--wandb-project` and `WANDB_API_KEY`. The target reporting split should make local persistence unconditional and W&B composable/optional. However, changing that runtime contract should be a focused behavioral change after the structural move, with its own CLI and tests.

## External code, models, and dependencies

### SAM3 source tree

The current untracked `sam3/` directory is a large upstream project with its own package metadata and Git history. It should not be moved wholesale into the first-party package.

Preferred approach:

1. Declare SAM3 as a pinned `uv` Git/source dependency at an exact revision.
2. Keep only this repository's thin SAM3 adapter in `src/reuse_eval/providers/sam3/`.

Fallback if local upstream patches are required:

1. Put the dependency under an explicit `vendor/sam3/` location.
2. Manage it as a pinned submodule/subtree with documented provenance and patches.
3. Keep first-party adapter code separate from vendored code.

Choose and document one strategy before restructuring imports. The present working tree must not be deleted or relocated without inspecting its local changes and confirming ownership.

### Optional backend dependencies

The root project currently installs heavyweight local and remote backends together. After imports are isolated and lazy, split dependencies into provider extras/groups where practical, for example OpenRouter, Gemini, SigLIP2, SAM3, YOLOE, W&B, and an `all` development setup. Keep a small common runtime for datasets, metrics, image handling, and local artifacts.

This dependency split should follow—not precede—the import-boundary refactor, so it can be validated by importing and running each CLI in a minimal environment.

### Checkpoints, caches, and datasets

- Keep YOLOE/SAM3 weights and Hugging Face caches ignored and configurable; do not rely on a checkpoint at the repository root.
- Keep evaluation datasets external and pass their paths through CLI/configuration.
- Replace machine-specific absolute paths in README examples with portable placeholders or a documented environment variable.
- Document a canonical dataset layout in `docs/datasets.md` before adding dataset-generation commands.

## Staged migration plan

This should be an incremental refactor, not a single move. Every phase should leave the existing CLI contract tests green.

### Phase 0: Freeze observable behavior

1. Record the current working-tree state and resolve how the uncommitted `pyproject.toml`, `main.py`, and `sam3/` changes should be incorporated.
2. Keep the existing OpenRouter request-contract tests as a guard for prompts, schemas, images, model options, and reasoning effort.
3. Add focused characterization tests for:
   - counting metric edge cases and aggregate summaries;
   - AP/ILR/ZHCR values on a tiny fixture;
   - classification top-k/per-class metrics;
   - output filenames and important JSON/CSV fields;
   - offline `--predictions-json` behavior;
   - provider response normalization, especially masks and coordinates.
4. Record which behavior is intentionally preserved even if imperfect. For example, do not fix native Gemini prompt behavior, W&B optionality, or output naming in the same commits as file moves.

### Phase 1: Introduce the package and neutral contracts

1. Configure `pyproject.toml` for the `src` package without changing the effective dependency set yet.
2. Add `domain/predictions.py`, `domain/capabilities.py`, and task option/result dataclasses.
3. Specify and test the canonical box/mask conventions.
4. Add the three console entry points, initially forwarding to existing implementations if necessary.
5. Keep existing root scripts operational.

### Phase 2: Extract shared input/configuration/reporting infrastructure

1. Move `CocoDataset` and class-mode logic into `datasets/coco.py`.
2. Move classification catalog/manifest types into `datasets/classification.py`.
3. Move generic environment-file parsing into `config.py`; credentials remain validated by providers/reporters.
4. Move run-directory and file writers into `reporting/artifacts.py`.
5. Move W&B integration into `reporting/wandb.py` while preserving all current keys and tables.
6. Leave compatibility re-exports in old modules until their consumers have moved.

### Phase 3: Isolate providers

Extract and test one provider at a time:

1. OpenRouter common client/model configuration, then its detection, counting, and classification capabilities.
2. Native Gemini client and detection capability.
3. SAM3 runtime and detection capability.
4. YOLOE runtime and detection capability.
5. SigLIP2 runtime and classification capability.
6. Add a lazy registry and remove provider initialization/dispatch from counting and classification modules.
7. For each provider, add raw-response-to-domain contract tests before switching the evaluator to the new adapter.

Provider adapters should retain raw response data only as optional diagnostic metadata. Evaluation should use the normalized fields exclusively.

### Phase 4: Extract detection evaluation

1. Move normalized-prediction-to-COCO conversion and offline prediction loading into the detection package.
2. Move bbox/segmentation visualization into `detection/visualization.py`.
3. Move AP, per-class AP, ILR, and ZHCR into `detection/metrics.py`.
4. Build one evaluator over an explicit selected-image list and use it for both `eval-one` and `eval-all`.
5. Replace provider-specific conversion branches with the detection capability protocol.
6. Point `cli/detection.py` and the root compatibility script at the new evaluator.
7. Remove detection responsibilities from `openrouter_ap_utils.py` only after all tests and output comparisons pass.

### Phase 5: Extract counting evaluation

1. Move counting metrics and aggregates into `counting/metrics.py`.
2. Make `detect_then_count` consume normalized detection predictions and derive counts once in task code.
3. Make `direct_count` consume the separate direct-count capability.
4. Consolidate single-image and dataset evaluation around one selected-record evaluator.
5. Move provider-independent visualization into `counting/visualization.py`.
6. Point `cli/counting.py` and the compatibility script at the new evaluator.
7. Remove remaining counting responsibilities from `openrouter_counting_utils.py` after parity checks.

### Phase 6: Extract classification evaluation

1. Move dataset types first so both the production flow and demo can reuse them.
2. Move top-k/per-class calculations into `classification/metrics.py`.
3. Move the per-record loop and result assembly into `classification/evaluator.py`.
4. Make OpenRouter and SigLIP2 conform to the same classification capability.
5. Point `cli/classification.py` and its compatibility script at the new evaluator.
6. Reduce `zero_shot_classification.py` to a shim and remove it later.

### Phase 7: Rehome demos, probes, and external assets

1. Move the SAM3 and SigLIP2 manual examples under `scripts/demos/` and make them consume production providers/datasets.
2. Rename the Gemini comparison script into `scripts/probes/` and convert reusable parsing/normalization behavior into automated tests.
3. Decide and implement the pinned SAM3 dependency strategy.
4. Remove reliance on root-level model checkpoints and provider-specific output directories.
5. Delete or repurpose the placeholder `main.py` only after confirming the user's intent for the untracked file.

### Phase 8: Documentation and cleanup

1. Update README examples to the task-named console commands and portable paths.
2. Add architecture, dataset format, and output-contract documentation.
3. Document the provider/task capability matrix and optional dependencies.
4. Verify no imports of the old utility modules remain.
5. Remove compatibility shims only after a deliberate migration window.
6. Make W&B optional in a separate tested change if local-only reporting is the intended contract.

## Test structure and verification strategy

Retain the current strengths:

- full CLI execution against a recording OpenRouter client;
- reviewed expected request contracts under `tests/expected/`;
- generated temporary datasets/images;
- no network, model downloads, or real W&B in the default test suite;
- semantic visualization checks rather than brittle full-image snapshots.

Expand coverage in the target structure:

- `tests/unit/datasets/`: manifest validation, duplicate labels, path resolution, missing images, class modes, and evaluated-image class unions;
- `tests/unit/providers/`: prompt/schema construction, response parsing, coordinate/mask normalization, model aliases, and capability declarations for each backend;
- `tests/unit/evaluation/detection/`: COCO conversion, empty results, invalid masks, AP extraction, ILR thresholds, and ZHCR;
- `tests/unit/evaluation/counting/`: zero-GT behavior, MAE/RMSE/NAE/SRE, direct counts, and counts derived from detections;
- `tests/unit/evaluation/classification/`: ranking validation, top-k accuracy, missing predictions, and per-class aggregates;
- `tests/unit/reporting/`: stable run paths and artifact schemas;
- `tests/integration/cli/`: `--help`, `eval-one`, `eval-all`, offline detection, unsupported capability errors, and compatibility wrappers;
- optional `slow`, `model`, and `api` markers for real backend smoke tests that are excluded by default;
- an import-boundary test preventing concrete providers from importing `evaluation` or `reporting`.

At the end of every migration phase, run at least:

```text
uv run pytest
reuse-eval-detection --help
reuse-eval-counting --help
reuse-eval-classification --help
```

For task migration phases, additionally compare a deterministic fixture run before and after the change for:

- request contracts;
- normalized predictions;
- aggregate metrics;
- per-image and per-class tables;
- output filenames and serialized fields;
- W&B metric/table payloads through stubs.

## Acceptance criteria for the completed restructure

- Three task-named CLI modules and console entry points exist and support the current `eval-one`/`eval-all` workflows.
- Bounding-box and instance-segmentation evaluation share the detection evaluator and remain selectable through `--iou-type`.
- Provider modules contain no dataset traversal, COCOeval, task metrics, artifact writing, or W&B logic.
- Evaluation modules contain no OpenAI, Google, Transformers, Ultralytics, Torch, or upstream SAM3 SDK imports.
- Evaluation code consumes provider-neutral typed predictions and contains no provider-name branches.
- `detect_then_count` reuses the same normalized detection predictions used by detection evaluation.
- OpenRouter request contracts and current scientific metric/output contracts remain unchanged unless a later change explicitly versions them.
- Backend imports are lazy enough that installing/running one provider does not require importing every other provider stack.
- Existing root commands continue to work through compatibility shims during migration.
- Demos and probes are clearly separated from production CLIs and pytest tests.
- The upstream SAM3 source and model weights have an explicit, reproducible dependency/storage strategy.
- No generic kitchen-sink `*_utils.py` module replaces the current ones.
- README, architecture, dataset, and output documentation match the implemented structure and use portable examples.

## Decisions to make before implementation

Recommended defaults are included so these questions do not need to block the proposal:

1. **Package/command name:** use Python package `reuse_eval` and the three `reuse-eval-*` commands.
2. **Combined bbox/segmentation name:** use `detection` as the umbrella term and retain `--iou-type bbox|segm|both`.
3. **Compatibility period:** keep the three root entry scripts as forwarding shims until README examples and known downstream use have migrated.
4. **SAM3 dependency:** prefer a pinned `uv` Git/source dependency; use `vendor/sam3` only if local patches make that impossible.
5. **W&B behavior:** preserve current requirements during file moves, then make W&B opt-in in a separate behavioral change to match the README's local-reporting claim.
6. **Output standardization:** preserve current artifacts first; standardize names only with an explicit schema/version migration.
7. **Dataset-building tools:** do not invent a framework yet. First document the expected dataset formats, then add reproducible scripts under `scripts/datasets/` as actual conversion workflows are defined.

## Suggested implementation order in one line

Freeze contracts → add package/domain types → extract datasets/config/reporting → isolate providers → extract detection → extract counting → extract classification → rehome demos/dependencies → update docs → retire shims.
