"""Tests for file walking, content loading, the pipeline, and the CLI."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from scripts import build_dataset
from scripts.build_dataset import (
    TRUNCATION_MARKER,
    load_file_content,
    resolve_mode,
    run_pipeline,
    safe_filename,
    walk_files,
)
from validate_schema import validate_jsonl

from conftest import REPO_ROOT, SAMPLE_PROJECT

FAKE_TOKEN = "sk" + "-" + "A1b2C3d4E5f6G7h8I9j0K1l2"


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pipeline_kwargs(tmp_path: pathlib.Path, **overrides) -> dict:
    kwargs = dict(
        root_dir=str(SAMPLE_PROJECT),
        out_file=str(tmp_path / "out" / "qa.jsonl"),
        raw_dir=str(tmp_path / "raw"),
        state_dir=str(tmp_path / "state"),
        output_format="openai",
        mode="heuristic",
        delay=0,
    )
    kwargs.update(overrides)
    return kwargs


# ---------------------------------------------------------------------------
# File walking
# ---------------------------------------------------------------------------


def _make_project(root: pathlib.Path) -> None:
    files = {
        "src/app.py": "print('hi')\n",
        "README.md": "# Demo\n",
        "Dockerfile": "FROM python:3.12-slim\n",
        "Dockerfile.dev": "FROM python:3.12-slim\n",
        "package.json": "{}\n",
        "tests/test_app.py": "def test_ok():\n    assert True\n",
        "notes.txt": "hello\n",
        ".env.example": "OPENAI_API_KEY=your_key_here\n",
        "node_modules/pkg/index.js": "module.exports = 1;\n",
        ".git/config": "[core]\n",
        "build/generated.py": "x = 1\n",
        "dist/bundle.js": "var a = 1;\n",
        "__pycache__/mod.py": "x = 1\n",
        ".venv/lib/site.py": "x = 1\n",
        ".env": "OPENAI_API_KEY=placeholder\n",
        ".env.local": "X=1\n",
        "certs/server.pem": "not-a-real-cert\n",
        "id_rsa": "not-a-real-key\n",
        "credentials.json": "{}\n",
        "image.png": "not-a-real-image\n",
        ".vscode/settings.json": "{}\n",
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def test_walk_files_includes_only_safe_source_files(tmp_path):
    root = tmp_path / "project"
    _make_project(root)
    found = {path.relative_to(root).as_posix() for path in walk_files(root)}
    assert found == {
        "src/app.py",
        "README.md",
        "Dockerfile",
        "Dockerfile.dev",
        "package.json",
        "tests/test_app.py",
        "notes.txt",
        ".env.example",
    }


def test_walk_files_works_when_root_is_inside_skipped_name(tmp_path):
    # Regression: the original filter checked absolute path parts, so a project
    # living under e.g. "D:/build/repo" was skipped entirely.
    root = tmp_path / "build" / "dist" / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    found = walk_files(root)
    assert [path.name for path in found] == ["app.py"]


def test_walk_files_excludes_output_paths(tmp_path):
    root = tmp_path / "project"
    _make_project(root)
    out_dir = root / "out"
    out_dir.mkdir()
    (out_dir / "qa.jsonl").write_text("{}\n", encoding="utf-8")
    found = {path.relative_to(root).as_posix() for path in walk_files(root)}
    assert "out/qa.jsonl" in found  # not excluded when no exclude_paths are given
    found = {
        path.relative_to(root).as_posix()
        for path in walk_files(root, exclude_paths=[out_dir])
    }
    assert "out/qa.jsonl" not in found
    assert "src/app.py" in found


def test_walk_files_skips_symlinks(tmp_path):
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    outside_file = tmp_path / "outside.py"
    outside_file.write_text("SECRET = 1\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "leak.py").write_text("TOKEN = 1\n", encoding="utf-8")

    try:
        (root / "src" / "link.py").symlink_to(outside_file)
        (root / "linked_dir").symlink_to(outside_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are not available on this system")

    names = {path.name for path in walk_files(root)}
    assert names == {"app.py"}


def test_walk_files_does_not_escape_root_via_directory_link(tmp_path):
    # Windows junctions are not reported as symlinks by Python, so containment
    # of resolved paths is what keeps the walk inside the root.
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.py").write_text("TOKEN = 1\n", encoding="utf-8")
    link = root / "linked"

    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            pytest.skip("Directory junctions are not available on this system")
    else:
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("Symbolic links are not available on this system")

    names = {path.name for path in walk_files(root)}
    assert names == {"app.py"}


# ---------------------------------------------------------------------------
# Content loading
# ---------------------------------------------------------------------------


def test_load_file_content_redacts_and_normalizes(tmp_path):
    target = tmp_path / "secrets.py"
    target.write_text(
        f'OPENAI_API_KEY = "{FAKE_TOKEN}"\r\nprint("ok")\r\n', encoding="utf-8"
    )
    content = load_file_content(target)
    assert FAKE_TOKEN not in content
    assert "[REDACTED]" in content
    assert "\r" not in content
    assert 'print("ok")' in content


def test_load_file_content_truncates_large_files(tmp_path):
    target = tmp_path / "big.py"
    target.write_text("line = 'value'\n" * 20000, encoding="utf-8")
    content = load_file_content(target, max_file_bytes=2000)
    assert content.endswith(TRUNCATION_MARKER)
    assert len(content.encode("utf-8")) <= 2000 + len(TRUNCATION_MARKER.encode("utf-8"))


def test_load_file_content_skips_binary_and_empty(tmp_path):
    binary = tmp_path / "binary.py"
    binary.write_bytes(b"abc\x00def\x00ghi")
    assert load_file_content(binary) == ""

    empty = tmp_path / "empty.py"
    empty.write_text("", encoding="utf-8")
    assert load_file_content(empty) == ""


def test_load_file_content_missing_file(tmp_path):
    assert load_file_content(tmp_path / "missing.py") == ""


def test_safe_filename_flattens_and_guards_reserved_names():
    assert safe_filename("sample_project/inventory/cli.py") == "sample_project_inventory_cli.py"
    assert safe_filename("CON") == "_CON"
    assert safe_filename("../../etc/passwd") == "etc_passwd"
    assert len(safe_filename("a/" * 400 + "x.py")) <= 150


# ---------------------------------------------------------------------------
# Mode resolution
# ---------------------------------------------------------------------------


def test_resolve_mode(monkeypatch):
    assert resolve_mode("heuristic") == "heuristic"
    assert resolve_mode("auto") == "heuristic"
    with pytest.raises(SystemExit):
        resolve_mode("llm")

    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-real-key")
    assert resolve_mode("auto") == "llm"
    assert resolve_mode("llm") == "llm"
    assert resolve_mode("heuristic") == "heuristic"


def test_run_pipeline_rejects_bad_arguments(tmp_path):
    with pytest.raises(ValueError):
        run_pipeline(**_pipeline_kwargs(tmp_path, output_format="csv"))
    with pytest.raises(ValueError):
        run_pipeline(**_pipeline_kwargs(tmp_path, max_files=-1))
    with pytest.raises(ValueError):
        run_pipeline(**_pipeline_kwargs(tmp_path, max_items=0))
    with pytest.raises(SystemExit):
        run_pipeline(**_pipeline_kwargs(tmp_path, root_dir=str(tmp_path / "missing")))


# ---------------------------------------------------------------------------
# End-to-end (offline heuristic mode)
# ---------------------------------------------------------------------------


def test_heuristic_pipeline_openai_format(tmp_path):
    out = tmp_path / "out" / "qa.jsonl"
    summary = run_pipeline(**_pipeline_kwargs(tmp_path))

    assert summary["mode"] == "heuristic"
    assert summary["files_found"] == 5
    assert summary["files_processed"] == 5
    assert summary["records_written"] > 0
    assert summary["failed_files"] == 0

    records = _read_jsonl(out)
    assert len(records) == summary["records_written"]
    for record in records:
        assert set(record) == {"messages", "metadata"}
        assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
        metadata = record["metadata"]
        assert metadata["source_path"].startswith("sample_project/")
        assert "file_content" not in metadata

    source_paths = {record["metadata"]["source_path"] for record in records}
    assert source_paths == {
        "sample_project/README.md",
        "sample_project/inventory/__init__.py",
        "sample_project/inventory/cli.py",
        "sample_project/inventory/models.py",
        "sample_project/tests/test_inventory.py",
    }

    total, valid, issues = validate_jsonl(out, "openai")
    assert (total, valid, issues) == (len(records), len(records), [])

    state_dir = tmp_path / "state"
    processed = (state_dir / "processed.txt").read_text(encoding="utf-8").splitlines()
    assert len(processed) == 5
    assert all("::sample_project/" in line for line in processed)


def test_heuristic_pipeline_vertex_format_and_output_excluded_from_scan(tmp_path):
    # The output and state directories live inside the scanned root; they must
    # not be scanned as source files on a second run.
    project = tmp_path / "mini_project"
    project.mkdir()
    (project / "app.py").write_text(
        '"""Mini app."""\n\n\ndef main() -> int:\n    """Return the exit code."""\n    return 0\n',
        encoding="utf-8",
    )
    out = project / "datasets" / "out" / "qa.jsonl"
    kwargs = dict(
        root_dir=str(project),
        out_file=str(out),
        raw_dir=str(project / "datasets" / "raw"),
        state_dir=str(project / "datasets" / "state"),
        output_format="vertex",
        mode="heuristic",
        delay=0,
    )
    first = run_pipeline(**kwargs)
    assert first["files_found"] == 1
    assert first["records_written"] > 0
    assert out.exists()

    second = run_pipeline(**kwargs, restart=True)
    assert second["files_found"] == 1
    assert second["records_written"] == first["records_written"]

    records = _read_jsonl(out)
    assert all(detect_vertex(record) for record in records)
    total, valid, issues = validate_jsonl(out, "vertex")
    assert (total, valid, issues) == (len(records), len(records), [])


def detect_vertex(record: dict) -> bool:
    return "contents" in record and "systemInstruction" in record


def test_checkpoint_resume_and_restart(tmp_path):
    out = tmp_path / "out" / "qa.jsonl"
    kwargs = _pipeline_kwargs(tmp_path)

    first = run_pipeline(**kwargs)
    records_first = _read_jsonl(out)

    second = run_pipeline(**kwargs)
    assert second["records_written"] == 0
    assert second["files_processed"] == 0
    assert second["skipped_checkpoint"] == first["files_found"]
    assert len(_read_jsonl(out)) == len(records_first)

    restarted = run_pipeline(**kwargs, restart=True)
    assert restarted["records_written"] == first["records_written"]
    assert restarted["files_processed"] == first["files_found"]
    assert _read_jsonl(out) == records_first


def test_max_files_and_cross_root_state_isolation(tmp_path):
    kwargs = _pipeline_kwargs(tmp_path, max_files=1)
    first = run_pipeline(**kwargs)
    assert first["files_processed"] == 1
    assert first["files_found"] == 5
    assert first["skipped_checkpoint"] == 0

    # A different root with the same relative file name must not be skipped.
    other_root = tmp_path / "other" / "sample_project"
    other_root.mkdir(parents=True)
    (other_root / "README.md").write_text("# Other project\n\nSome intro.\n", encoding="utf-8")
    second = run_pipeline(**_pipeline_kwargs(tmp_path, root_dir=str(other_root), out_file=str(tmp_path / "out" / "other.jsonl")))
    assert second["files_processed"] == 1
    assert second["skipped_checkpoint"] == 0
    assert second["records_written"] >= 1


def test_since_cache_skips_unchanged_files(tmp_path, monkeypatch):
    kwargs = _pipeline_kwargs(tmp_path, since_cache=True)
    first = run_pipeline(**kwargs)
    cache = json.loads((tmp_path / "state" / "cache.json").read_text(encoding="utf-8"))
    assert len(cache) == first["files_processed"]

    # Simulate a lost checkpoint: unchanged files are then skipped via the cache.
    checkpoint = tmp_path / "state" / "processed.txt"
    checkpoint.unlink()
    second = run_pipeline(**kwargs)
    assert second["skipped_cache"] == first["files_found"]
    assert second["records_written"] == 0

    # Restart ignores the cache and regenerates the output from scratch.
    restarted = run_pipeline(**kwargs, restart=True)
    assert restarted["records_written"] == first["records_written"]
    assert len(_read_jsonl(tmp_path / "out" / "qa.jsonl")) == first["records_written"]


def test_default_mode_auto_without_key_uses_heuristic(tmp_path):
    summary = run_pipeline(**_pipeline_kwargs(tmp_path, mode="auto"))
    assert summary["mode"] == "heuristic"
    assert summary["records_written"] > 0


# ---------------------------------------------------------------------------
# LLM mode with an injected fake client (no network)
# ---------------------------------------------------------------------------


def test_llm_mode_redacts_secrets_and_repairs_invalid_json(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-real-key")
    project = tmp_path / "repo"
    project.mkdir()
    (project / "app.py").write_text(
        f'"""Greeting app."""\n\nOPENAI_API_KEY = "{FAKE_TOKEN}"\n\n\n'
        'def main():\n    """Print a greeting."""\n    print("hello")\n',
        encoding="utf-8",
    )

    valid_payload = json.dumps(
        {
            "items": [
                {
                    "question": "What does main() print?",
                    "answer": "It prints a greeting using the module's message.",
                    "code": 'print("hello")',
                    "tags": ["function", "python"],
                    "difficulty": "easy",
                }
            ]
        }
    )
    responses = iter(["Sure! Here is the JSON you asked for:", valid_payload])
    prompts: list[str] = []

    def fake_llm(prompt: str, model=None) -> str:
        prompts.append(prompt)
        return next(responses)

    summary = run_pipeline(
        root_dir=str(project),
        out_file=str(tmp_path / "out" / "llm.jsonl"),
        raw_dir=str(tmp_path / "raw"),
        state_dir=str(tmp_path / "state"),
        output_format="openai",
        mode="llm",
        delay=0,
        llm_call=fake_llm,
    )

    assert summary["mode"] == "llm"
    assert summary["files_processed"] == 1
    assert summary["records_written"] == 1
    assert len(prompts) == 2
    assert "<source_file" in prompts[0]
    assert FAKE_TOKEN not in prompts[0]
    assert "repair attempt #1" in prompts[1]

    raw_files = sorted(path.name for path in (tmp_path / "raw").iterdir())
    assert raw_files == ["repo_app.py__invalid.txt"]
    raw_text = (tmp_path / "raw" / raw_files[0]).read_text(encoding="utf-8")
    assert "Sure! Here is the JSON" in raw_text

    records = _read_jsonl(tmp_path / "out" / "llm.jsonl")
    assert len(records) == 1
    assert FAKE_TOKEN not in records[0]["messages"][0]["content"]
    assert "[REDACTED]" in records[0]["messages"][0]["content"]
    assert records[0]["metadata"]["source_path"] == "repo/app.py"
    assert validate_jsonl(tmp_path / "out" / "llm.jsonl", "openai")[2] == []


def test_llm_mode_gives_up_after_repair_retries(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-real-key")
    project = tmp_path / "repo"
    project.mkdir()
    (project / "app.py").write_text("x = 1\n", encoding="utf-8")

    calls: list[str] = []

    def always_invalid(prompt: str, model=None) -> str:
        calls.append(prompt)
        return "still not json"

    summary = run_pipeline(
        root_dir=str(project),
        out_file=str(tmp_path / "out" / "llm.jsonl"),
        raw_dir=str(tmp_path / "raw"),
        state_dir=str(tmp_path / "state"),
        output_format="vertex",
        mode="llm",
        delay=0,
        llm_call=always_invalid,
    )
    assert len(calls) == 1 + build_dataset.REPAIR_RETRIES
    assert summary["failed_files"] == 1
    assert summary["records_written"] == 0
    raw_names = sorted(path.name for path in (tmp_path / "raw").iterdir())
    assert raw_names == [
        "repo_app.py__invalid.txt",
        "repo_app.py__repair_1.txt",
        "repo_app.py__repair_2.txt",
    ]


def test_llm_mode_redacts_secrets_from_generated_items(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-real-key")
    project = tmp_path / "repo"
    project.mkdir()
    (project / "app.py").write_text("x = 1\n", encoding="utf-8")

    payload = json.dumps(
        {
            "items": [
                {
                    "question": "Which key is configured?",
                    "answer": f"The module sets the key to {FAKE_TOKEN}.",
                    "code": f'OPENAI_API_KEY = "{FAKE_TOKEN}"',
                    "tags": ["config"],
                    "difficulty": "easy",
                }
            ]
        }
    )

    summary = run_pipeline(
        root_dir=str(project),
        out_file=str(tmp_path / "out" / "llm.jsonl"),
        raw_dir=str(tmp_path / "raw"),
        state_dir=str(tmp_path / "state"),
        output_format="openai",
        mode="llm",
        delay=0,
        llm_call=lambda prompt, model=None: payload,
    )
    assert summary["records_written"] == 1
    text = (tmp_path / "out" / "llm.jsonl").read_text(encoding="utf-8")
    assert FAKE_TOKEN not in text
    assert text.count("[REDACTED]") >= 2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_env() -> dict:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("OPENAI_", "FALLBACK_OPENAI_")):
            env.pop(key, None)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_cli_offline_run(tmp_path):
    out = tmp_path / "cli.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_dataset.py"),
            "--root",
            str(SAMPLE_PROJECT),
            "--out",
            str(out),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--state-dir",
            str(tmp_path / "state"),
            "--mode",
            "heuristic",
            "--format",
            "vertex",
            "--delay",
            "0",
        ],
        cwd=str(REPO_ROOT),
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
    total, valid, issues = validate_jsonl(out, "vertex")
    assert total == valid > 0
    assert issues == []


def test_cli_llm_mode_without_key_fails_cleanly(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_dataset.py"),
            "--root",
            str(SAMPLE_PROJECT),
            "--out",
            str(tmp_path / "cli.jsonl"),
            "--state-dir",
            str(tmp_path / "state"),
            "--mode",
            "llm",
        ],
        cwd=str(tmp_path),
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert result.returncode == 1
    assert "OPENAI_API_KEY is not set" in result.stderr
    assert not (tmp_path / "cli.jsonl").exists()
