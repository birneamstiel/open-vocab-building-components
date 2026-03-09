# Refactor plan for local OpenRouter evaluation

## Goal
Turn the current Colab-exported `openrouter_counting.py` notebook script into a local command line tool for evaluating one image or all images from a COCO-like dataset, while keeping the existing OpenRouter-based inference workflow.

## Planned tasks

1. Review and isolate Colab-specific logic
   - Remove notebook-only code paths such as `google.colab`, drive mounting, `pip install`, `wget`, and `display()` usage.
   - Identify the reusable parts that should remain: dataset loading, prompt/schema creation, OpenRouter inference, prediction parsing, metrics, visualization and output writing.

2. Define a small local module structure
   - Keep one main entrypoint file for the CLI and orchestration.
   - Move reusable helpers into one utility file.
   - Keep the split simple so the evaluation flow stays easy to follow for publication experiments.
   - make sure application structure follows best practices (list dependencies etc.) and is callable by uv
   - create short README.md with setup and run instructions

3. Introduce configuration and environment loading
   - Load the OpenRouter API key from a local `.env` file.
   - Validate required configuration early with clear error messages.
   - Replace hard-coded Colab paths with CLI parameters, while documenting the synced dataset root at:
     `evaluation_dataset/UC3/labelme-test/dataset_coco` (should not appear in the code, only for prodviding a sample call)

4. Add a descriptive command line interface
   - Expose a CLI that accepts:
     - the COCO-like dataset JSON path
     - the model name
     - the output run directory root
     - either a single image name or an `all` mode
   - Prefer explicit subcommands or a similarly clear interface for `eval_one` and `eval_all`.
   - Add helpful `--help` text so the workflow is self-documenting.

5. Refactor dataset and image resolution logic for local execution
   - Make dataset loading independent from global notebook state.
   - Resolve image paths relative to the provided dataset JSON location and image metadata.
   - Preserve support for the current dataset layout without relying on mounted drives.

6. Refactor evaluation flow into reusable functions
   - Keep one-image and all-images evaluation as callable functions used by the CLI.
   - Avoid duplicated logic around class selection, inference, counting, summaries, and visualization output.
   - Clean up a few notebook artifacts and inconsistent branches in the current script during the refactor.

7. Preserve and organize run outputs
   - Continue writing timestamped run folders under the user-specified output directory.
   - Keep useful artifacts such as run metadata, per-image details, summary CSVs, and visualizations.
   - Ensure single-image and full-dataset runs both produce consistent, publication-friendly outputs.

8. Basic validation after refactor
   - Run the CLI help command(s).
   - Perform a dry run or limited local check on one image if dependencies and credentials are available.
   - Confirm imports, argument parsing, and output directory creation work as expected.

## Expected deliverables
- A local CLI entrypoint script.
- A utility module containing shared dataset, inference, and output helpers.
- `.env`-based OpenRouter API key loading.
- Updated local workflow with no Colab or Google Drive mount dependency.

## Notes
- I will keep the current OpenRouter-based model calling approach.
- I will not assume the dataset path is fixed; it will be passed explicitly to the CLI.
- I will omit Google Drive mounting logic entirely, as requested.
