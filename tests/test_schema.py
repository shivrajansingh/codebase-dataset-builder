"""Tests for schema validation, record conversion, and the validate_schema CLI."""

from __future__ import annotations

import json
import pathlib

import pytest

from scripts.schema import (
    SchemaValidationError,
    detect_format,
    to_jsonl_record,
    validate_llm_response,
    validate_record,
)
from validate_schema import main as validate_main
from validate_schema import validate_jsonl

from conftest import SAMPLE_OUTPUT

VALID_ITEM = {
    "question": "What does add() return?",
    "answer": "It returns the sum of its arguments.",
    "code": "def add(a, b):\n    return a + b",
    "tags": ["function"],
    "difficulty": "easy",
}


def _item(**overrides):
    item = dict(VALID_ITEM)
    item.update(overrides)
    return item


class TestValidateLlmResponse:
    def test_accepts_valid_payload(self):
        items = validate_llm_response({"items": [VALID_ITEM]})
        assert items == [VALID_ITEM]

    def test_rejects_non_object_root(self):
        with pytest.raises(SchemaValidationError):
            validate_llm_response([VALID_ITEM])

    def test_rejects_missing_items(self):
        with pytest.raises(SchemaValidationError, match="items"):
            validate_llm_response({"data": []})

    def test_rejects_empty_items(self):
        with pytest.raises(SchemaValidationError, match="empty"):
            validate_llm_response({"items": []})

    def test_rejects_missing_key(self):
        bad = _item()
        del bad["code"]
        with pytest.raises(SchemaValidationError, match="missing required keys"):
            validate_llm_response({"items": [bad]})

    @pytest.mark.parametrize("field", ["question", "answer"])
    def test_rejects_blank_text(self, field):
        with pytest.raises(SchemaValidationError):
            validate_llm_response({"items": [_item(**{field: "   "})]})

    def test_rejects_non_string_code(self):
        with pytest.raises(SchemaValidationError):
            validate_llm_response({"items": [_item(code=None)]})

    def test_rejects_bad_tags(self):
        with pytest.raises(SchemaValidationError):
            validate_llm_response({"items": [_item(tags="python")]})
        with pytest.raises(SchemaValidationError):
            validate_llm_response({"items": [_item(tags=[1, 2])]})

    def test_rejects_bad_difficulty(self):
        with pytest.raises(SchemaValidationError):
            validate_llm_response({"items": [_item(difficulty="trivial")]})


class TestToJsonlRecord:
    def test_openai_format(self):
        record = to_jsonl_record(
            item=VALID_ITEM,
            source_path="sample_project/app.py",
            source_name="app.py",
            language="python",
            file_content="def add(a, b):\n    return a + b\n",
            output_format="openai",
        )
        assert detect_format(record) == "openai"
        assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
        assert "app.py" in record["messages"][0]["content"]
        assert record["messages"][1]["content"] == VALID_ITEM["question"]
        assert "```python" in record["messages"][2]["content"]
        metadata = record["metadata"]
        assert metadata["source_path"] == "sample_project/app.py"
        assert metadata["has_code"] is True
        assert "file_content" not in metadata
        assert metadata["tags"] == ["function", "grounded", "repo-specific"]
        assert validate_record(record, "openai") == []

    def test_openai_format_does_not_duplicate_code_fence(self):
        item = _item(answer="It returns the sum.\n\n```python\nprint(add(1, 2))\n```")
        record = to_jsonl_record(item, "a.py", "a.py", "python", "x", "openai")
        assert record["messages"][2]["content"].count("```") == 2
        assert record["metadata"]["has_code"] is True

    def test_vertex_format(self):
        record = to_jsonl_record(
            item=VALID_ITEM,
            source_path="sample_project/app.py",
            source_name="app.py",
            language="python",
            file_content="def add(a, b):\n    return a + b\n",
            output_format="vertex",
        )
        assert detect_format(record) == "vertex"
        assert set(record) == {"contents", "systemInstruction"}
        assert [turn["role"] for turn in record["contents"]] == ["user", "model"]
        assert "app.py" in record["systemInstruction"]["parts"][0]["text"]
        assert validate_record(record, "vertex") == []

    def test_unknown_format_rejected(self):
        with pytest.raises(ValueError):
            to_jsonl_record(VALID_ITEM, "a.py", "a.py", "python", "x", "yaml")


class TestRecordValidators:
    def test_auto_detects_format(self):
        assert validate_record({"foo": "bar"}) != []

    def test_vertex_missing_model_turn(self):
        record = {
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        }
        assert any("model" in problem for problem in validate_record(record))

    def test_vertex_empty_part_text(self):
        record = {
            "contents": [
                {"role": "user", "parts": [{"text": "Hello"}]},
                {"role": "model", "parts": [{"text": "  "}]},
            ]
        }
        assert any("text" in problem for problem in validate_record(record))

    def test_vertex_system_instruction_checked(self):
        record = {
            "contents": [
                {"role": "user", "parts": [{"text": "Hello"}]},
                {"role": "model", "parts": [{"text": "Hi"}]},
            ],
            "systemInstruction": {"role": "system", "parts": []},
        }
        assert any("systemInstruction" in problem for problem in validate_record(record))

    def test_openai_missing_assistant(self):
        record = {"messages": [{"role": "user", "content": "Hello"}]}
        assert any("assistant" in problem for problem in validate_record(record))

    def test_openai_bad_metadata_type(self):
        record = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
            "metadata": [],
        }
        assert any("metadata" in problem for problem in validate_record(record))


class TestValidateSchemaCli:
    def test_bundled_sample_is_valid_vertex(self, capsys):
        total, valid, issues = validate_jsonl(SAMPLE_OUTPUT, "vertex")
        assert total == valid > 0
        assert issues == []
        assert validate_main([str(SAMPLE_OUTPUT), "--format", "vertex"]) == 0
        assert "All lines conform" in capsys.readouterr().out

    def test_auto_detect_on_bundled_sample(self):
        total, valid, issues = validate_jsonl(SAMPLE_OUTPUT, "auto")
        assert total == valid > 0
        assert issues == []

    def test_reports_invalid_lines(self, tmp_path, capsys):
        bad_file = tmp_path / "bad.jsonl"
        bad_file.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": "Q"},
                                {"role": "assistant", "content": "A"},
                            ]
                        }
                    ),
                    "{not json",
                    json.dumps({"unknown": True}),
                ]
            ),
            encoding="utf-8",
        )
        total, valid, issues = validate_jsonl(bad_file)
        assert total == 3
        assert valid == 1
        assert len(issues) == 2
        assert validate_main([str(bad_file)]) == 1
        out = capsys.readouterr().out
        assert "Line 2" in out and "Line 3" in out

    def test_empty_file_fails(self, tmp_path):
        empty = tmp_path / "empty.jsonl"
        empty.write_text("\n\n", encoding="utf-8")
        assert validate_main([str(empty)]) == 1

    def test_missing_file_returns_2(self, tmp_path):
        assert validate_main([str(tmp_path / "nope.jsonl")]) == 2
