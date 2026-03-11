# Plan for SAM3 provider integration

## Goal
Integrate the local SAM3 model into the existing counting evaluation flow so `openrouter_counting.py` can use either OpenRouter or local SAM3 via CLI, while keeping `sam3_demo.py` working as a standalone CLI exactly as it does now.

## Current structure
- `sam3_demo.py` already contains the local SAM3 loading, multiclass inference, serialization, and visualization logic.
- `openrouter_counting.py` is a thin CLI that delegates evaluation work to `openrouter_counting_utils.py`.
- `openrouter_counting_utils.py` currently assumes a single inference backend: OpenRouter.

## Planned work

1. Extract reusable SAM3 inference code into `sam3_inference.py`
   - Move the reusable non-CLI logic out of `sam3_demo.py`.
   - Keep `sam3_demo.py` focused on argument parsing, validation, optional image opening, and calling the shared module.
   - Preserve the current single-prompt and multi-class demo behavior.

2. Define a stable SAM3 result interface
   - Decide which functions in `sam3_inference.py` should be public, likely:
     - model setup/loading
     - single-image multiclass inference
     - serialization to a predictable detection structure
     - optional visualization writing
   - Normalize SAM3 outputs into the same kind of per-detection records the evaluation pipeline already consumes:
     - `label`
     - `confidence`
     - `box_2d`
   - mask data should remain available for SAM3-specific visualization, even if counting only needs boxes and labels.

3. Add provider selection to the evaluation CLI
   - Extend `openrouter_counting.py` to pick `sam3` provider if `sam3` is specified as `--model` parameter
   - Keep the current OpenRouter path unchanged by default unless there is a stronger reason to change the default.
   - Add SAM3-specific CLI options only where needed, such as checkpoint path and possibly threshold.

4. Refactor evaluation utilities around a provider abstraction
   - Introduce a shared inference entrypoint in `openrouter_counting_utils.py` that dispatches by provider.
   - Keep dataset loading, class selection, counting, summaries, output writing, and visualization logic shared across providers.
   - Avoid duplicating the `eval_one_image` and `eval_all_images` flow for SAM3.

5. Reuse SAM3 inference inside evaluation
   - For each image, pass the PIL image or resolved image path plus the prompt class list into `sam3_inference.py`.
   - Convert the SAM3 response into the same detection JSON shape already used by:
     - `pred_counts_from_detection_json`
     - `render_and_save_viz`
   - Verify that confidence threshold handling stays consistent between providers.

6. Keep `sam3_demo.py` backward-compatible
   - Preserve its existing CLI flags and output behavior.
   - Ensure the demo still writes JSON and PNG outputs under the current output directory layout.
   - Limit changes in `sam3_demo.py` to replacing inlined inference code with calls into `sam3_inference.py`.

7. Validation after implementation
   - Run `--help` for the updated evaluation CLI and `sam3_demo.py`.
   - Smoke-test `sam3_demo.py` to confirm behavior is unchanged.
   - Run a limited `eval-one` check with OpenRouter mode and SAM3 mode.
   - Verify that summaries, per-image JSONL details, and visualizations are still produced for both providers.

## Design constraints
- Do not break the current `sam3_demo.py` CLI workflow.
- Do not regress the existing OpenRouter evaluation path.
- Keep the evaluation output format as consistent as possible across providers so downstream analysis stays unchanged.
- Prefer a small refactor over a broad rewrite.

## Open implementation decisions to resolve during coding
- Whether SAM3 model initialization should happen once per run and be passed through both `eval-one` and `eval-all`.


## Expected deliverables
- New shared module: `sam3_inference.py`
- Updated `sam3_demo.py` using the shared module
- Updated `openrouter_counting.py` CLI with provider support
- Updated `openrouter_counting_utils.py` with provider-dispatched inference

## Non-goals for this step
- No implementation changes yet beyond this plan file.
- No changes to dataset format, metrics, or output report structure unless required by the integration.
