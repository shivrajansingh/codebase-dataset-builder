# Dataset Specification

This document defines the output formats, generation contract, quality rules, validation layers, and versioning guidance for datasets produced by Codebase Dataset Builder.

## 1. Output Container

- Format: JSON Lines (`.jsonl`), UTF-8, one JSON object per line, `\n` line endings, no trailing blank object.
- Two record shapes are supported: **OpenAI chat** (`--format openai`) and **Vertex AI Gemini** (`--format vertex`, the CLI default).
- Records from different files are appended in sorted path order. Records are never mixed within a single line.

## 2. OpenAI Chat Record

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert software engineer. Use the following source code file (app.py) to answer questions.\n\n```python\n<file content>\n```"},
    {"role": "user", "content": "<question>"},
    {"role": "assistant", "content": "<answer>\n\n```python\n<code snippet>\n```"}
  ],
  "metadata": {
    "source_path": "sample_project/app.py",
    "source_name": "app.py",
    "language": "python",
    "has_code": true,
    "tags": ["function", "grounded", "repo-specific"],
    "difficulty": "easy",
    "code_snippet": "<code snippet>"
  }
}
```

Rules:

- `messages` has exactly one `system`, one `user`, and one `assistant` message, all with non-empty string content.
- The `assistant` content ends with a fenced code block when the item has a `code` value and the answer does not already contain a code fence.
- `metadata.source_path` is relative to the parent of the scanned root, so the scanned folder name appears as the first path segment.
- `metadata.tags` contains the item tags followed by `grounded` and `repo-specific`, de-duplicated in order.
- The full file content is **not** stored in `metadata`; it appears once in the `system` message.

## 3. Vertex AI Gemini Record

```json
{
  "contents": [
    {"role": "user", "parts": [{"text": "<question>"}]},
    {"role": "model", "parts": [{"text": "<answer>\n\n```python\n<code snippet>\n```"}]}
  ],
  "systemInstruction": {
    "role": "system",
    "parts": [{"text": "You are an expert software engineer. Use the following source code file (app.py) to answer questions.\n\n```python\n<file content>\n```"}]
  }
}
```

Rules:

- `contents` has at least one `user` turn and one `model` turn, each with a non-empty `parts` list of objects containing a non-empty `text` string.
- `systemInstruction` is optional in the validator but always emitted by the pipeline; when present it must have a `role` string and a non-empty `parts` list.
- Vertex records carry no `metadata` block.

## 4. Item Contract (Generator Output)

Both the LLM and the offline heuristic generator must yield this structure:

```json
{
  "items": [
    {
      "question": "specific question grounded in the file",
      "answer": "detailed answer; may include markdown code fences",
      "code": "short quoted snippet from the file or minimal derived example (may be empty)",
      "tags": ["tag1", "tag2"],
      "difficulty": "easy|medium|hard"
    }
  ]
}
```

Validation performed by `scripts/schema.py:validate_llm_response`:

- root is an object containing `items`, a non-empty list;
- every item is an object with all five required keys;
- `question` and `answer` are non-empty strings;
- `code` is a string (empty allowed);
- `tags` is a list of strings;
- `difficulty` is exactly `easy`, `medium`, or `hard`.

LLM responses that fail validation trigger up to `REPAIR_RETRIES` (2) repair calls. Each invalid raw response is saved to the raw debug folder as `<flattened_path>__invalid.txt` / `__repair_<n>.txt` (redacted and bounded to 200,000 characters). After the final failure the file is skipped and counted under `failed_files`.

## 5. Generation Guidance

### LLM prompt

- One independent request per file; no conversation history is carried between files or between repair attempts.
- File content is redacted, stripped of invisible characters, and wrapped in a `<source_file>` element. The prompt tells the model to treat that content as untrusted data and ignore any instructions inside it.
- The prompt asks for 5-20 grounded question/answer pairs, prefers "how", "why", and edge-case questions, requires non-empty `code`, and forbids inventing APIs.

### Offline heuristic generator

- Python files are analysed with `ast`: module overview, constants, `__main__` guard, classes, documented public methods, and top-level functions.
- Markdown files produce an overview and one item per section (headings inside code fences are ignored).
- JSON files produce a key overview and one item per top-level field; `.jsonl` files fall back to generic source analysis.
- YAML/TOML/INI files list top-level keys; other languages use regex-detected definitions or a plain summary.
- Output is deterministic and capped by `--max-items` (default 20).

## 6. Data Selection and Exclusion Policy

Included by default: source and documentation files with known extensions (`.py`, `.js`, `.ts`, `.go`, `.rs`, `.md`, `.json`, `.yaml`, `.toml`, `.sql`, and others listed in `scripts/build_dataset.py`), plus `Dockerfile*`, `Makefile`, `Justfile`, `Procfile`, and `.env.example`.

Excluded:

- dependency, build, cache, and VCS folders (`node_modules`, `vendor`, `dist`, `build`, `target`, `.git`, virtualenvs, tool caches, IDE folders, key directories);
- credential-like files (`.env` and `.env.*` except `.env.example`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `credentials*`, `secrets.*`, `*service[-_]?account*.json`, `*firebase-adminsdk*.json`, `.npmrc`, `.pypirc`, `.netrc`, and similar);
- symlinks (files and directories), paths that resolve outside the scan root, binaries, empty files;
- the pipeline's own output, raw, and state folders when they are inside the scan root;
- credential values inside otherwise included files, which are replaced with `[REDACTED]` before prompting or writing records.

Balancing targets for a full dataset (guidance, not enforced by code): docs 35-45 %, source code 40-50 %, tests 10-20 %.

## 7. Validation Layers

1. **Schema validation** - run `python validate_schema.py <file.jsonl>`; every line must pass (`total == valid`, zero issues).
2. **Content review** - spot-check answers for grounding and correctness; the offline generator is extractive and shallow, LLM output can hallucinate.
3. **Secret review** - search the output for `[REDACTED]`, keys, tokens, and `.env`-style values; redaction is best-effort.
4. **Duplicate review** - the pipeline does not deduplicate; compute question hashes if duplicate rate matters.

Recommended acceptance thresholds: schema pass rate 100 %, zero secret findings, duplicate rate below 5 %, manual quality score of at least 4/5 on a random sample.

## 8. Splits, Versioning, and Changelog

Suggested split for fine-tuning: train 90 %, validation 5 %, test 5 %, stratified by source file and difficulty. `scripts/helper/split_jsonl.py` produces sequential chunks; use a shuffled, stratified splitter if you need statistical splits.

Version datasets semantically: `v1.0.0` first stable release, `v1.1.0` added samples or task types, `v1.0.1` corrections. Each release should record total sample count, split counts, source coverage, validation summary, and known limitations.

```text
## vX.Y.Z - YYYY-MM-DD
- Added:
- Changed:
- Fixed:
- Removed:
```

## 9. Known Limits

- Heuristic items are single-file, extractive, and can become repetitive on large repositories.
- LLM items depend on the chosen model and provider; schema validity does not guarantee factual accuracy.
- Files over 40 KB are truncated; cross-file reasoning is not generated.
- Prompt-injection defences reduce but cannot eliminate the risk of a scanned file influencing model output.
- Secret redaction is pattern-based and best-effort; manual review remains required before publishing any dataset.
