# Codebase Dataset Builder

A local Python pipeline that scans a codebase, generates grounded question/answer pairs for its files, validates every example, and writes a training-ready JSONL dataset for supervised fine-tuning. It works with any OpenAI-compatible LLM API and can also run fully offline with a deterministic heuristic generator, so you can try the entire pipeline without an API key.

## Features

- **Two generators, one pipeline:** `--mode llm` calls an OpenAI-compatible Chat Completions API; `--mode heuristic` builds Q/A pairs offline with Python `ast` and lightweight regex analysis; `--mode auto` (default) uses the LLM when `OPENAI_API_KEY` is set and falls back to the heuristic otherwise.
- **Two dataset formats:** OpenAI chat fine-tuning records (`messages` + `metadata`) and Vertex AI Gemini tuning records (`contents` + `systemInstruction`).
- **Strict validation with repair:** every LLM response is parsed and validated against a JSON schema. Invalid output is saved to a debug folder and retried with a targeted repair prompt (2 retries by default).
- **Resumable and incremental:** a checkpoint ledger and an optional content-hash cache live under `datasets/state/`, so interrupted runs resume and unchanged files can be skipped.
- **Hardened file scanning:** skips dependency/build folders, credential-like files, binaries, and symlinks; enforces path containment; bounds file reads; redacts common secret shapes before content reaches a prompt or dataset; and wraps untrusted file content so it cannot break out of the prompt delimiter.
- **Fallback provider:** an optional secondary OpenAI-compatible endpoint is used after transient failures (rate limits, timeouts, connection errors, 5xx responses) on the primary endpoint.
- **Zero-dependency offline mode:** the heuristic generator and validator only need the Python standard library.

## How It Works

```text
  source codebase
        |
        v
  [1] walk_files() ............ prune build/deps/secret files, skip symlinks, stay inside root
        |
        v
  [2] load_file_content() ..... bounded read, binary skip, redact secrets, truncate to 40 KB
        |
        v
  [3] generate items .......... LLM prompt (+ JSON repair retries)  OR  offline heuristic generator
        |
        v
  [4] validate_llm_response() . required keys, non-empty text, tags list, difficulty enum
        |
        v
  [5] to_jsonl_record() ....... OpenAI or Vertex format, code snippet embedded in the answer
        |
        v
  [6] append + checkpoint ..... JSONL output, processed.txt, optional cache.json, raw debug output
        |
        v
  validate_schema.py .......... re-check the finished dataset
```

1. **Scan:** `walk_files()` recursively visits the `--root` folder without following symlinks, skipping `SKIP_DIRS` (`.git`, `node_modules`, `dist`, `build`, virtualenvs, caches, key directories, and more) and credential-like files (`.env`, `*.pem`, `*.key`, `id_rsa`, `credentials.json`, ...). `.env.example` and `Dockerfile*` are allowed.
2. **Load:** each file is read as UTF-8 with a hard byte cap, rejected if it looks binary (NUL bytes), stripped of invisible control characters, redacted with `redact_secrets()`, and truncated on a line boundary if it exceeds 40 KB.
3. **Generate:** each file gets one independent request (or one offline heuristic pass). The LLM sees the file wrapped in a `<source_file>` element with instructions to treat it as untrusted data.
4. **Validate & repair:** the response must be a JSON object with a non-empty `items` list; every item needs `question`, `answer`, `code`, `tags`, and `difficulty`. Invalid output triggers a repair prompt, and the raw text is written to `datasets/raw/` for debugging.
5. **Write:** each item becomes one JSONL record. The code snippet is appended to the answer as a fenced block when the answer does not already contain one. Generated items are redacted again before writing.
6. **Checkpoint:** the state key (absolute root + relative path) is appended to `datasets/state/processed.txt`; with `--since-cache`, the file hash is stored in `datasets/state/cache.json`.

## Project Structure

```text
codebase-dataset-builder/
├── main.py                       # Edit-and-run entry point (no CLI flags needed)
├── validate_schema.py            # Validate a generated JSONL dataset
├── requirements.txt              # Runtime dependencies (LLM mode only)
├── requirements-dev.txt          # Runtime + test dependencies
├── pyproject.toml                # Package metadata, console script, pytest config
├── .env.example                  # Environment variable names + placeholders
├── LICENSE                       # MIT
├── docs/
│   ├── DATASET_SPEC.md           # Formats, generation rules, validation, splits, limits
│   └── ENV_MANAGEMENT.md         # Environment variables and secret handling
├── scripts/
│   ├── build_dataset.py          # Pipeline, file walking, prompts, CLI
│   ├── heuristic.py              # Offline Q/A generator (Python AST, Markdown, JSON, regex)
│   ├── openai_client.py          # OpenAI-compatible client with retries + fallback
│   ├── schema.py                 # Item schema, record conversion, record validators
│   ├── security.py               # Secret-file detection, redaction, prompt hardening
│   ├── count_files.py            # List the files the pipeline would scan
│   └── helper/
│       ├── combine_jsonl.py      # Merge a folder of .jsonl files
│       └── split_jsonl.py        # Split a .jsonl file into chunks
├── examples/
│   └── sample_project/           # Small generic Python project used for demos and tests
├── sample/
│   └── sft_train_data.jsonl      # Bundled sample output (Vertex format, generated from the sample project)
└── tests/                        # pytest suite (offline, no network)
```

## Prerequisites

- Python 3.10 or newer (tested on Python 3.12).
- No API key is required for offline/heuristic mode.
- For LLM mode: an API key for OpenAI or any OpenAI-compatible endpoint (a local server such as Ollama or vLLM also works).

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt        # runtime dependencies (LLM mode)
# or, to also run the tests:
pip install -r requirements-dev.txt
```

Optional editable install that adds the `codebase-dataset-builder` console command:

```powershell
pip install -e .
```

On macOS/Linux the activate command is `source .venv/bin/activate`.

## Configuration

### Environment Variables

Copy `.env.example` to `.env` and replace the placeholders. `.env` is git-ignored; variables already set in the environment take precedence over `.env`.

| Variable | Required | Default | Description | Placeholder example |
| --- | --- | --- | --- | --- |
| `OPENAI_API_KEY` | LLM mode only | _(none)_ | API key for the primary OpenAI-compatible provider. Without it, `--mode auto` uses the offline heuristic generator. | `your_openai_api_key_here` |
| `OPENAI_MODEL` | No | `gpt-4o` | Primary model name. Overridden by `--model`. | `gpt-4o` |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | Base URL of the primary provider. Point it at a local server (e.g. `http://localhost:11434/v1`) for offline LLM inference. | `https://api.openai.com/v1` |
| `FALLBACK_OPENAI_API_KEY` | No | _(none)_ | Secondary provider key, used after transient failures on the primary endpoint. Leave blank to disable. | `your_fallback_api_key_here` |
| `FALLBACK_OPENAI_MODEL` | No | `gpt-4o-mini` | Model used for the fallback provider. | `gpt-4o-mini` |
| `FALLBACK_OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | Base URL of the fallback provider. | `https://api.openai.com/v1` |

### Command-Line Options

Run `python scripts/build_dataset.py --help` for the full list.

| Flag | Default | Description |
| --- | --- | --- |
| `--root DIR` | `examples/sample_project` | Folder to scan (relative to the project root or absolute). |
| `--out FILE` | `datasets/out/dataset_qa.jsonl` | Output JSONL file. |
| `--mode {auto,llm,heuristic}` | `auto` | Generation backend. `auto` picks `llm` when `OPENAI_API_KEY` is set. |
| `--format {openai,vertex}` | `vertex` | Output record format. |
| `--model NAME` | from `OPENAI_MODEL` | Override the primary LLM model. |
| `--max-files N` | all | Process only the first N files. |
| `--max-items N` | `20` | Maximum Q/A pairs per file in heuristic mode. |
| `--since-cache` | off | Skip files whose content hash is unchanged. |
| `--restart` | off | Ignore the checkpoint, clear cached hashes for this root, and recreate the output file. |
| `--raw-dir DIR` | `datasets/raw` | Where invalid raw LLM outputs are saved. |
| `--state-dir DIR` | `datasets/state` | Where `processed.txt` and `cache.json` live. |
| `--delay SECONDS` | `0.5` | Pause between files in LLM mode. |
| `--verbose`, `-v` | off | Debug-level logging. |

Relative paths are resolved against the project root (the folder containing `main.py`), not the current working directory. Absolute paths are used as-is.

## Quick Start (Offline, No API Key)

Run the full pipeline on the bundled sample project:

```powershell
python scripts/build_dataset.py --root examples/sample_project --out datasets/out/demo_qa.jsonl --format openai --mode heuristic
python validate_schema.py datasets/out/demo_qa.jsonl --format openai
```

Or edit the constants at the top of `main.py` and run:

```powershell
python main.py
```

With the default settings `main.py` scans `examples/sample_project`, uses LLM mode only if `OPENAI_API_KEY` is available, and writes `datasets/out/sample_qa.jsonl` in Vertex format.

## Using an LLM Provider

1. Create `.env` from `.env.example` and set `OPENAI_API_KEY` (plus `OPENAI_MODEL` / `OPENAI_BASE_URL` if needed).
2. Run the pipeline against your repository, starting small:

```powershell
python scripts/build_dataset.py --root path/to/your/repo --out datasets/out/my_repo_qa.jsonl --format openai --mode llm --max-files 5
```

3. Check the output, then run the full scan:

```powershell
python scripts/build_dataset.py --root path/to/your/repo --out datasets/out/my_repo_qa.jsonl --format openai
python validate_schema.py datasets/out/my_repo_qa.jsonl --format openai
```

Using a local OpenAI-compatible server instead of a hosted API:

```dotenv
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.1
```

## Example and Demo

`examples/sample_project/` is a small, dependency-free inventory toolkit (models, CLI, README, tests) written for this repository. All names and values in it are fictional.

`sample/sft_train_data.jsonl` is the bundled output of running the pipeline over that project in heuristic/Vertex mode: 33 schema-valid records covering all 5 source files.

```powershell
python scripts/build_dataset.py --root examples/sample_project --out sample/sft_train_data.jsonl --format vertex --mode heuristic --restart
```

A Vertex-format record looks like this (truncated for readability):

```json
{
  "contents": [
    {"role": "user", "parts": [{"text": "What does `parse_item(raw: str) -> Item` do in `cli.py`?"}]},
    {"role": "model", "parts": [{"text": "`parse_item(raw: str) -> Item` - Parse a 'sku,name,quantity,unit_price' string into an Item.\n\n```python\ndef parse_item(raw: str) -> Item:\n    ...\n```"}]}
  ],
  "systemInstruction": {
    "role": "system",
    "parts": [{"text": "You are an expert software engineer. Use the following source code file (cli.py) to answer questions.\n\n```python\n...file content...\n```"}]
  }
}
```

An OpenAI-format record produced with `--format openai` looks like this:

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert software engineer. Use the following source code file (cli.py) to answer questions.\n\n```python\n...file content...\n```"},
    {"role": "user", "content": "What does `parse_item(raw: str) -> Item` do in `cli.py`?"},
    {"role": "assistant", "content": "`parse_item(raw: str) -> Item` - Parse a 'sku,name,quantity,unit_price' string into an Item.\n\n```python\n...\n```"}
  ],
  "metadata": {
    "source_path": "sample_project/inventory/cli.py",
    "source_name": "cli.py",
    "language": "python",
    "has_code": true,
    "tags": ["function", "grounded", "repo-specific"],
    "difficulty": "easy",
    "code_snippet": "def parse_item(raw: str) -> Item:\n    ..."
  }
}
```

### What the Offline Heuristic Generator Produces

- **Python files:** a module overview, module-level constants, `__main__` entry-point behaviour, classes with their public API, and documented public methods and functions (with docstrings, parameter/return signatures, branch/loop/raise notes, and key calls).
- **Markdown:** a document summary plus one item per section.
- **JSON:** top-level keys plus one item per field (type and structure).
- **YAML/TOML/INI and other languages:** top-level configuration keys, regex-detected definitions (`function`, `class`, `const ... =>`, ...), or a plain summary fallback.

Heuristic answers are extractive and deterministic; they are useful for smoke tests, offline demos, and as a baseline, but LLM-generated items are richer for real fine-tuning data.

## Dataset Formats and Schema

Each line of the output JSONL is one JSON object in one of two formats. See `docs/DATASET_SPEC.md` for the complete specification.

**OpenAI chat format (`--format openai`)**

| Field | Type | Notes |
| --- | --- | --- |
| `messages` | array | `system` (instructions + source file), `user` (question), `assistant` (answer, with code block when available). |
| `metadata.source_path` | string | Path relative to the scanned folder's parent, e.g. `sample_project/inventory/cli.py`. |
| `metadata.source_name` | string | File basename. |
| `metadata.language` | string | Inferred language label. |
| `metadata.has_code` | boolean | Whether `code_snippet` is non-empty. |
| `metadata.tags` | array of strings | Item tags plus `grounded` and `repo-specific`. |
| `metadata.difficulty` | string | `easy`, `medium`, or `hard`. |
| `metadata.code_snippet` | string | Code quoted or derived for the answer. |

**Vertex AI Gemini format (`--format vertex`)**

| Field | Type | Notes |
| --- | --- | --- |
| `contents` | array | One `user` turn and one `model` turn, each with a `parts` array of `{"text": ...}` objects. |
| `systemInstruction` | object | `{"role": "system", "parts": [{"text": ...}]}` containing the instructions and the source file. |

Vertex records intentionally carry no `metadata` block. The full file content is duplicated in `systemInstruction` for each record from the same file, which is what lets a tuned model learn file context.

**Item contract (LLM response or heuristic output)**

```json
{
  "items": [
    {
      "question": "non-empty string",
      "answer": "non-empty string",
      "code": "string (may be empty)",
      "tags": ["string"],
      "difficulty": "easy | medium | hard"
    }
  ]
}
```

## Validating a Dataset

```powershell
python validate_schema.py datasets/out/demo_qa.jsonl
python validate_schema.py datasets/out/demo_qa.jsonl --format vertex
python validate_schema.py datasets/out/demo_qa.jsonl --format openai --max-issues 25
```

`--format auto` (default) detects the format per line. The validator checks JSON syntax, required turns/keys, non-empty text parts, roles, and metadata types. It exits with `0` when every line is valid, `1` when issues are found (or the file has no records), and `2` on read errors.

## Checkpointing, Cache, and Restart

- State lives in `datasets/state/` (`processed.txt` and `cache.json`), separate from the output.
- State keys are `absolute-root::relative/path`, so two different scanned folders never skip each other's files.
- A file is added to the checkpoint only after its records are written (or when heuristic mode extracts zero items).
- An interrupted run resumes where it stopped; already covered files are skipped.
- `--since-cache` stores a SHA-256 hash per file and skips unchanged files when they are not already covered by the checkpoint.
- `--restart` ignores the checkpoint, clears cached hashes for the scanned root, and recreates the output file so records are never appended twice.
- If the output, raw, or state folders live inside the scanned root, they are excluded from the scan automatically.
- Delete `datasets/state/processed.txt` (or use `--restart`) to regenerate files.

## Helper Utilities

```powershell
# List the files the pipeline would scan
python scripts/count_files.py
python scripts/count_files.py path/to/repo

# Split a large dataset into chunks of 100 records
python scripts/helper/split_jsonl.py datasets/out/demo_qa.jsonl --output datasets/out/parts --limit 100

# Merge all .jsonl files in a folder
python scripts/helper/combine_jsonl.py datasets/out/parts datasets/out/combined.jsonl
```

## Running Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The suite is fully offline: LLM behaviour (repair retries, redaction, failures) is exercised with an injected fake client, and end-to-end runs use the bundled sample project in heuristic mode. Tests cover file walking/filtering, symlink and exclusion handling, content redaction and truncation, secret redaction patterns, prompt-injection hardening, the heuristic generator, both output formats, checkpoint/cache/restart behaviour, the validator, and the CLI.

## Security Notes and Limitations

- **Best-effort redaction:** `redact_secrets()` catches common token formats, private-key blocks, URL credentials, bearer headers, and secret-like assignments, but it cannot catch every possible secret (for example custom formats or secrets split across lines). Always review generated datasets before publishing them, and never point the pipeline at folders containing credentials you cannot share.
- **Prompt injection:** scanned files are wrapped and labelled as untrusted data, delimiter tags are neutralized, and outputs are schema-validated, but no prompt-level defence is perfect. Use a model you trust and review outputs for sensitive repositories.
- **Heuristic mode is shallow:** it reads one file at a time and does not reason across files; generated questions can be repetitive on large codebases.
- **LLM mode costs money and depends on a provider:** token usage, rate limits, and output quality depend on the chosen model and provider. Generated content can be wrong or hallucinated even when it passes schema validation.
- **Truncation:** files larger than 40 KB are truncated on a line boundary before generation.
- **Duplicates:** the pipeline does not deduplicate questions across files or across runs; `--restart` rebuilds the output, while normal runs append only new files.
- **Bundled sample output** was produced by the offline heuristic generator from the fictional sample project; it contains no real user data.

## Deployment

This project is a local Python CLI/pipeline. It is not a web app and has no frontend, serverless function, or static site, so **Vercel is not applicable** and no deployment step is provided or needed. Distribution is via a public GitHub repository and local installation as described above.

## License and Attribution

Released under the [MIT License](LICENSE). The pipeline, offline generator, sample project, tests, and documentation in this repository were written for Codebase Dataset Builder. Third-party runtime dependencies (`openai`, `python-dotenv`, and `pytest` for development) remain under their respective licenses; "OpenAI", "Vertex AI", and "Gemini" are trademarks of their respective owners and are referenced only to describe compatible formats and APIs.
