# Environment Management

Codebase Dataset Builder reads a small set of environment variables. They are only needed for LLM mode; the offline heuristic generator and the validator require no configuration.

## Where Variables Come From

1. Real environment variables (highest priority).
2. A `.env` file at the project root (the folder containing `main.py`), loaded by `python-dotenv` when it is installed.

If `OPENAI_API_KEY` is missing, `--mode auto` logs a warning and switches to the offline heuristic generator. `--mode llm` exits with a clear error instead.

## Creating a `.env` File

```powershell
Copy-Item .env.example .env
```

Then edit `.env` and replace the placeholder values. `.env` is listed in `.gitignore`; `.env.example` is committed and must contain placeholders only.

## Variable Reference

| Variable | Required | Default | Placeholder example | Purpose |
| --- | --- | --- | --- | --- |
| `OPENAI_API_KEY` | LLM mode only | _(none)_ | `your_openai_api_key_here` | API key sent to the primary OpenAI-compatible provider. |
| `OPENAI_MODEL` | No | `gpt-4o` | `gpt-4o` | Primary model name; `--model` takes precedence. |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | `https://api.openai.com/v1` | Base URL of the primary provider. |
| `FALLBACK_OPENAI_API_KEY` | No | _(none)_ | `your_fallback_api_key_here` | Secondary provider key, used after transient primary failures. |
| `FALLBACK_OPENAI_MODEL` | No | `gpt-4o-mini` | `gpt-4o-mini` | Model used with the fallback provider. Note: `--model` does not override this value. |
| `FALLBACK_OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | `https://api.openai.com/v1` | Base URL of the fallback provider. |

Only variables with the `OPENAI_` and `FALLBACK_OPENAI_` prefixes are read by the application.

## Provider Examples

Hosted OpenAI-compatible API:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o
OPENAI_BASE_URL=https://api.openai.com/v1
```

Local OpenAI-compatible server (no hosted API key needed, but LLM mode still expects a non-empty key):

```dotenv
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.1
```

Fallback provider (for example a second hosted endpoint or a local server used when the primary is rate-limited):

```dotenv
FALLBACK_OPENAI_API_KEY=your_fallback_api_key_here
FALLBACK_OPENAI_BASE_URL=http://localhost:11434/v1
FALLBACK_OPENAI_MODEL=llama3.1
```

## Retry and Fallback Behaviour

`scripts/openai_client.py` retries transient failures up to 3 attempts with exponential backoff starting at 2 seconds:

- rate-limit errors, timeouts, and connection errors are always treated as transient;
- API status errors are transient only when the HTTP status is 500 or higher;
- client errors such as 400 or 401 are raised immediately;
- when `FALLBACK_OPENAI_API_KEY` is set, attempts after a transient primary failure use the fallback endpoint.

The client is created lazily, so LLM mode fails with a clear message if the `openai` package is not installed, while heuristic mode keeps working without it.

## Security Practices

- Never commit `.env` or real keys; keep placeholders in `.env.example`.
- Values loaded from `.env` are never logged. Logs only mention the model name and base URL defaults.
- In CI or scheduled jobs, inject `OPENAI_API_KEY` from your secret store as an environment variable instead of writing a `.env` file.
- The scanner refuses to read `.env*` files other than `.env.example`, and `redact_secrets()` masks token-like strings that appear inside scanned source code, prompts, generated items, and raw debug files.
- If a key is ever pasted into a scanned repository, rotate it: redaction is best-effort and cannot guarantee removal.
