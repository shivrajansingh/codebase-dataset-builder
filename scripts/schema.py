"""
schema.py - JSON schema definitions, validation, and record conversion helpers.

The LLM (or the offline heuristic generator) must produce a JSON object with
this top-level shape::

    {
      "items": [
        {
          "question": "...",
          "answer": "...",
          "code": "...",
          "tags": ["..."],
          "difficulty": "easy|medium|hard"
        }
      ]
    }

Each validated item is converted into either an OpenAI-style chat record
(``messages`` + ``metadata``) or a Vertex AI Gemini tuning record
(``contents`` + ``systemInstruction``).
"""

from __future__ import annotations

from typing import Any

REQUIRED_ITEM_KEYS: set[str] = {"question", "answer", "code", "tags", "difficulty"}
VALID_DIFFICULTIES: set[str] = {"easy", "medium", "hard"}
OUTPUT_FORMATS: set[str] = {"openai", "vertex"}

_OPENAI_ROLES: set[str] = {"system", "user", "assistant"}
_VERTEX_ROLES: set[str] = {"user", "model"}


class SchemaValidationError(Exception):
    """Raised when generated content does not conform to the expected schema."""


def validate_llm_response(data: Any) -> list[dict]:
    """Validate the parsed JSON returned by a generator.

    Args:
        data: Python object (result of ``json.loads`` on the raw output).

    Returns:
        The validated ``items`` list.

    Raises:
        SchemaValidationError: on any structural or type violation.
    """
    if not isinstance(data, dict):
        raise SchemaValidationError(
            f"Top-level response must be a JSON object, got {type(data).__name__}"
        )

    if "items" not in data:
        raise SchemaValidationError("Top-level key 'items' is missing")

    items = data["items"]
    if not isinstance(items, list):
        raise SchemaValidationError(
            f"'items' must be a list, got {type(items).__name__}"
        )

    if len(items) == 0:
        raise SchemaValidationError("'items' list is empty - no Q/A pairs generated")

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise SchemaValidationError(
                f"items[{idx}] must be a JSON object, got {type(item).__name__}"
            )

        missing = REQUIRED_ITEM_KEYS - item.keys()
        if missing:
            raise SchemaValidationError(
                f"items[{idx}] is missing required keys: {sorted(missing)}"
            )

        if not isinstance(item["question"], str) or not item["question"].strip():
            raise SchemaValidationError(
                f"items[{idx}].question must be a non-empty string"
            )

        if not isinstance(item["answer"], str) or not item["answer"].strip():
            raise SchemaValidationError(
                f"items[{idx}].answer must be a non-empty string"
            )

        if not isinstance(item["code"], str):
            raise SchemaValidationError(
                f"items[{idx}].code must be a string (may be empty)"
            )

        tags = item["tags"]
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise SchemaValidationError(
                f"items[{idx}].tags must be a list of strings"
            )

        difficulty = item.get("difficulty")
        if difficulty not in VALID_DIFFICULTIES:
            raise SchemaValidationError(
                f"items[{idx}].difficulty must be one of {sorted(VALID_DIFFICULTIES)}, "
                f"got {difficulty!r}"
            )

    return items


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def to_jsonl_record(
    item: dict,
    source_path: str,
    source_name: str,
    language: str,
    file_content: str,
    output_format: str = "openai",
) -> dict:
    """Convert a validated item into a fine-tuning JSONL record.

    Args:
        item: Validated item dict (see :func:`validate_llm_response`).
        source_path: Relative path of the source file (e.g. ``sample_project/app.py``).
        source_name: Basename of the source file (e.g. ``app.py``).
        language: Inferred programming language (e.g. ``python``).
        file_content: Source file contents (already redacted and truncated).
        output_format: ``"openai"`` or ``"vertex"``.

    Returns:
        A dict ready to be serialised as a single JSONL line.
    """
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output format {output_format!r}; expected one of {sorted(OUTPUT_FORMATS)}"
        )

    answer = item["answer"].strip()
    code_snippet = item.get("code", "").strip()
    lang_hint = language if language != "unknown" else ""

    if code_snippet and "```" not in answer:
        answer = f"{answer}\n\n```{lang_hint}\n{code_snippet}\n```"

    system_message = (
        f"You are an expert software engineer. "
        f"Use the following source code file ({source_name}) to answer questions.\n\n"
        f"```{lang_hint}\n{file_content}\n```"
    )

    if output_format == "vertex":
        return {
            "contents": [
                {"role": "user", "parts": [{"text": item["question"].strip()}]},
                {"role": "model", "parts": [{"text": answer}]},
            ],
            "systemInstruction": {
                "role": "system",
                "parts": [{"text": system_message}],
            },
        }

    tags = [tag for tag in item.get("tags", []) if isinstance(tag, str) and tag.strip()]
    metadata_block = {
        "source_path": source_path,
        "source_name": source_name,
        "language": language,
        "has_code": bool(code_snippet),
        "tags": _dedupe(tags + ["grounded", "repo-specific"]),
        "difficulty": item.get("difficulty", "medium"),
        "code_snippet": code_snippet,
    }
    return {
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": item["question"].strip()},
            {"role": "assistant", "content": answer},
        ],
        "metadata": metadata_block,
    }


# ---------------------------------------------------------------------------
# Dataset record validation (used by validate_schema.py and the test-suite)
# ---------------------------------------------------------------------------


def detect_format(record: Any) -> str | None:
    """Return ``"vertex"``, ``"openai"``, or None for an unknown record shape."""
    if not isinstance(record, dict):
        return None
    if "contents" in record:
        return "vertex"
    if "messages" in record:
        return "openai"
    return None


def _validate_parts(parts: Any, label: str) -> list[str]:
    problems: list[str] = []
    if not isinstance(parts, list) or not parts:
        return [f"{label} must be a non-empty list"]
    for k, part in enumerate(parts):
        if not isinstance(part, dict):
            problems.append(f"{label}[{k}] is not an object")
            continue
        text = part.get("text")
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{label}[{k}] must contain a non-empty 'text' string")
    return problems


def validate_vertex_record(record: Any) -> list[str]:
    """Return a list of schema problems for a Vertex AI tuning record."""
    if not isinstance(record, dict):
        return ["Root is not an object"]

    problems: list[str] = []
    contents = record.get("contents")
    if not isinstance(contents, list) or not contents:
        return ["Missing or empty 'contents' list"]

    roles_seen: set[str] = set()
    for j, content in enumerate(contents):
        if not isinstance(content, dict):
            problems.append(f"contents[{j}] is not an object")
            continue
        role = content.get("role")
        if role not in _VERTEX_ROLES:
            problems.append(f"contents[{j}].role must be 'user' or 'model'")
        else:
            roles_seen.add(role)
        problems.extend(_validate_parts(content.get("parts"), f"contents[{j}].parts"))

    if "user" not in roles_seen:
        problems.append("contents must include at least one 'user' turn")
    if "model" not in roles_seen:
        problems.append("contents must include at least one 'model' turn")

    if "systemInstruction" in record:
        sys_inst = record["systemInstruction"]
        if not isinstance(sys_inst, dict):
            problems.append("systemInstruction is not an object")
        else:
            if not isinstance(sys_inst.get("role"), str) or not sys_inst.get("role"):
                problems.append("systemInstruction.role must be a non-empty string")
            problems.extend(
                _validate_parts(sys_inst.get("parts"), "systemInstruction.parts")
            )

    if "metadata" in record and not isinstance(record["metadata"], dict):
        problems.append("metadata must be an object")

    return problems


def validate_openai_record(record: Any) -> list[str]:
    """Return a list of schema problems for an OpenAI chat fine-tuning record."""
    if not isinstance(record, dict):
        return ["Root is not an object"]

    problems: list[str] = []
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return ["Missing or empty 'messages' list"]

    roles_seen: set[str] = set()
    for j, message in enumerate(messages):
        if not isinstance(message, dict):
            problems.append(f"messages[{j}] is not an object")
            continue
        role = message.get("role")
        if role not in _OPENAI_ROLES:
            problems.append(f"messages[{j}].role must be system, user, or assistant")
        else:
            roles_seen.add(role)
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            problems.append(f"messages[{j}].content must be a non-empty string")

    for required_role in ("user", "assistant"):
        if required_role not in roles_seen:
            problems.append(f"messages must include at least one '{required_role}' message")

    if "metadata" in record:
        metadata = record["metadata"]
        if not isinstance(metadata, dict):
            problems.append("metadata must be an object")
        elif "source_path" in metadata and not isinstance(metadata["source_path"], str):
            problems.append("metadata.source_path must be a string")

    return problems


def validate_record(record: Any, output_format: str = "auto") -> list[str]:
    """Validate a dataset record.

    Args:
        record: Parsed JSON value.
        output_format: ``"auto"``, ``"openai"``, or ``"vertex"``.

    Returns:
        A list of human-readable problems (empty when the record is valid).
    """
    if output_format == "auto":
        detected = detect_format(record)
        if detected is None:
            return ["Record has neither 'contents' (vertex) nor 'messages' (openai)"]
        output_format = detected

    if output_format == "vertex":
        return validate_vertex_record(record)
    if output_format == "openai":
        return validate_openai_record(record)
    return [f"Unknown output format {output_format!r}"]
