"""Tests for the offline heuristic generator."""

from __future__ import annotations

import json

import pytest

from scripts.heuristic import generate_items
from scripts.schema import validate_llm_response

from conftest import SAMPLE_PROJECT


def _check_items(items):
    assert validate_llm_response({"items": items}) == items
    for item in items:
        assert item["code"].strip()


class TestPythonGeneration:
    def test_models_file_produces_grounded_items(self):
        content = (SAMPLE_PROJECT / "inventory" / "models.py").read_text(encoding="utf-8")
        items = generate_items("models.py", "python", content)
        _check_items(items)
        questions = " ".join(item["question"] for item in items)
        assert "class `Item`" in questions
        assert "class `Inventory`" in questions
        assert "`Inventory.low_stock" in questions
        assert "module-level constants" in questions

    def test_is_deterministic(self):
        content = (SAMPLE_PROJECT / "inventory" / "cli.py").read_text(encoding="utf-8")
        first = generate_items("cli.py", "python", content)
        second = generate_items("cli.py", "python", content)
        assert first == second

    def test_respects_max_items(self):
        content = (SAMPLE_PROJECT / "inventory" / "models.py").read_text(encoding="utf-8")
        items = generate_items("models.py", "python", content, max_items=3)
        assert len(items) == 3
        assert generate_items("models.py", "python", content, max_items=0) == []

    def test_small_function_and_entrypoint(self):
        content = (
            '"""Tiny CLI."""\n\n'
            "LIMIT = 5\n\n"
            "def greet(name: str) -> str:\n"
            '    """Return a greeting."""\n'
            '    return f"Hello, {name}"\n\n'
            "def run() -> None:\n"
            "    if LIMIT > 0:\n"
            "        print(greet('Ada'))\n\n"
            'if __name__ == "__main__":\n'
            "    raise SystemExit(run())\n"
        )
        items = generate_items("tiny.py", "python", content)
        _check_items(items)
        questions = [item["question"] for item in items]
        assert any("purpose of the module" in q for q in questions)
        assert any("module-level constants" in q for q in questions)
        assert any("executed as a script" in q for q in questions)
        entry = next(item for item in items if "executed as a script" in item["question"])
        assert "run()" in entry["answer"]
        assert "SystemExit" not in entry["answer"]

    def test_undocumented_function_is_described(self):
        content = (
            "def classify(value: int) -> str:\n"
            "    if value < 0:\n"
            '        raise ValueError("negative")\n'
            "    if value == 0:\n"
            '        return "zero"\n'
            '    return "positive"\n'
        )
        items = generate_items("classify.py", "python", content)
        _check_items(items)
        func_item = next(item for item in items if "`classify(" in item["question"])
        assert "ValueError" in func_item["answer"]
        assert "conditional logic" in func_item["answer"]
        assert func_item["difficulty"] in {"easy", "medium", "hard"}

    def test_private_helpers_are_labelled(self):
        content = "def _hidden() -> int:\n    return 1\n"
        items = generate_items("hidden.py", "python", content)
        _check_items(items)
        helper = next(item for item in items if "`_hidden" in item["question"])
        assert helper["answer"].startswith("Private helper.")

    def test_syntax_error_falls_back_to_generic(self):
        content = "def broken(:\n    pass\n"
        items = generate_items("broken.py", "python", content)
        _check_items(items)
        assert items

    def test_empty_content(self):
        assert generate_items("empty.py", "python", "   \n") == []


class TestMarkdownGeneration:
    def test_readme_sections(self):
        content = (SAMPLE_PROJECT / "README.md").read_text(encoding="utf-8")
        items = generate_items("README.md", "markdown", content)
        _check_items(items)
        assert "Sample Inventory Toolkit" in items[0]["answer"]
        headings = [item["question"] for item in items[1:]]
        assert any('"Usage" section' in q for q in headings)
        assert len(items) == 5  # overview + 4 H2 sections

    def test_ignores_headings_inside_code_fences(self):
        content = "# Title\n\nIntro text.\n\n```bash\n# not a heading\n```\n\n## Real\n\nBody.\n"
        items = generate_items("doc.md", "markdown", content)
        _check_items(items)
        assert len(items) == 2
        assert "Real" in items[1]["question"]


class TestJsonAndConfigGeneration:
    def test_json_object(self):
        content = json.dumps(
            {
                "name": "demo",
                "version": 2,
                "tags": ["a", "b"],
                "config": {"debug": True},
            },
            indent=2,
        )
        items = generate_items("package.json", "json", content)
        _check_items(items)
        assert "top-level keys" in items[0]["question"]
        assert len(items) == 5
        field_questions = " ".join(item["question"] for item in items[1:])
        assert "`tags`" in field_questions and "`config`" in field_questions

    def test_json_array(self):
        items = generate_items("data.json", "json", json.dumps([{"a": 1}, {"a": 2}]))
        _check_items(items)
        assert "2 item(s)" in items[0]["answer"]

    def test_invalid_json_falls_back_to_generic(self):
        items = generate_items("broken.json", "json", '{"a": 1,,,}\n')
        _check_items(items)
        assert items

    def test_yaml_keys(self):
        content = "service:\n  port: 8080\nname: demo\n\n# comment\nlogging:\n  level: info\n"
        items = generate_items("config.yaml", "yaml", content)
        _check_items(items)
        assert "`service`" in items[0]["answer"]
        assert "`logging`" in items[0]["answer"]

    def test_javascript_definitions(self):
        content = (
            "// Adds two numbers.\n"
            "export function add(a, b) {\n"
            "  return a + b;\n"
            "}\n\n"
            "export const multiply = (a, b) => a * b;\n"
        )
        items = generate_items("math.js", "javascript", content)
        _check_items(items)
        questions = " ".join(item["question"] for item in items)
        assert "`add`" in questions
        assert "`multiply`" in questions
        assert "Adds two numbers" in items[0]["answer"]

    def test_plain_text_summary(self):
        items = generate_items("notes.txt", "unknown", "First line of notes.\nSecond line.\n")
        _check_items(items)
        assert len(items) == 1
        assert "First line of notes." in items[0]["answer"]


@pytest.mark.parametrize(
    "filename,language",
    [
        ("models.py", "python"),
        ("README.md", "markdown"),
    ],
)
def test_sample_project_items_pass_schema(filename, language):
    path = SAMPLE_PROJECT / (f"inventory/{filename}" if language == "python" else filename)
    items = generate_items(filename, language, path.read_text(encoding="utf-8"))
    _check_items(items)
