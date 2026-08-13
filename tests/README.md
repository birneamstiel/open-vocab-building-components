# Test data and expected contracts

Run the suite from the repository root with:

```bash
uv run pytest
```

The hardcoded expected behavior lives only under `tests/expected/`:

- `tests/expected/openrouter_requests/` contains the stored OpenRouter request
  contracts produced by real CLI execution against the recording mock client.
- `tests/expected/ap_visualization/` contains semantic results extracted from
  bounding-box conversion, mask decoding, and the rendered visualization.

OpenRouter image data URLs are intentionally not stored verbatim. The tests replace
each base64 payload with its media type, decoded dimensions, color mode, and SHA-256
hash of decoded pixels. This keeps request contracts readable while still detecting
changes to the image sent to the provider.

Input datasets and images are generated in pytest temporary directories by
`tests/conftest.py`. They are test inputs, not expected results. Network calls,
model downloads, and W&B reporting are disabled by test doubles.

Expected JSON is deliberately reviewed and edited by hand. There is no automatic
snapshot-update flag, so a production behavior change cannot silently overwrite the
stored contract during a test run.
