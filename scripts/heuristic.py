"""
heuristic.py - Offline, deterministic Q/A generation without an LLM API.

Used when no API key is configured (``--mode auto``) or when the user asks for
``--mode heuristic``. The generator analyses each source file with Python's
``ast`` module (for Python) or lightweight regex heuristics (for Markdown,
JSON, and other languages) and emits items that match the same schema the LLM
is asked to produce.
"""

from __future__ import annotations

import ast
import json
import re

DEFAULT_MAX_ITEMS = 20
MAX_SNIPPET_CHARS = 900
MAX_ANSWER_CHARS = 700

_DEF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
        r"(?:function\*?|class|interface|struct|enum|trait|type|func|fn|def|module)\s+([A-Za-z_]\w*)"
    ),
    re.compile(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*"
        r"(?:async\s*)?(?:\([^)]*\)|[A-Za-z_]\w*)\s*=>"
    ),
)

_COMMENT_PREFIXES = ("#", "//", "/*", "*", "--", ";")

_NOISY_CALLS = frozenset(
    {
        "super", "isinstance", "issubclass", "len", "str", "repr", "int", "float", "bool",
        "list", "dict", "set", "tuple", "print", "range", "enumerate", "zip", "sorted",
        "round", "abs", "min", "max", "sum", "any", "all", "open", "type", "hasattr",
        "getattr", "setattr", "format", "join", "strip", "split", "append", "items",
        "values", "keys", "get", "add", "extend", "update",
    }
)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _first_paragraph(docstring: str | None) -> str:
    if not docstring:
        return ""
    for block in re.split(r"\n\s*\n", docstring.strip()):
        cleaned = " ".join(line.strip() for line in block.splitlines()).strip()
        if cleaned:
            return cleaned
    return ""


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _make_item(question: str, answer: str, code: str, tags: list[str], difficulty: str) -> dict:
    return {
        "question": _collapse(question),
        "answer": _clip(answer, MAX_ANSWER_CHARS),
        "code": _clip(code, MAX_SNIPPET_CHARS),
        "tags": tags,
        "difficulty": difficulty,
    }


# ---------------------------------------------------------------------------
# Python (AST based)
# ---------------------------------------------------------------------------


def _format_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args: list[str] = []
    positional = list(getattr(node.args, "posonlyargs", [])) + list(node.args.args)
    defaults = node.args.defaults
    first_default = len(positional) - len(defaults)
    for index, arg in enumerate(positional):
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        if index >= first_default:
            part += f"={ast.unparse(defaults[index - first_default])}"
        args.append(part)
    if node.args.vararg is not None:
        args.append("*" + node.args.vararg.arg)
    elif node.args.kwonlyargs:
        args.append("*")
    for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
        part = arg.arg
        if arg.annotation is not None:
            part += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            part += f"={ast.unparse(default)}"
        args.append(part)
    if node.args.kwarg is not None:
        args.append("**" + node.args.kwarg.arg)
    signature = "(" + ", ".join(args) + ")"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature


def _behaviour_notes(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    notes: list[str] = []
    branches = sum(
        isinstance(child, (ast.If, ast.IfExp, ast.BoolOp, ast.Match)) for child in ast.walk(node)
    )
    loops = sum(
        isinstance(child, (ast.For, ast.AsyncFor, ast.While)) for child in ast.walk(node)
    )
    raises: list[str] = []
    called: list[str] = []
    returns_value = False
    returns_none = False
    for child in ast.walk(node):
        if isinstance(child, ast.Raise) and child.exc is not None:
            exc = child.exc.func if isinstance(child.exc, ast.Call) else child.exc
            raises.append(ast.unparse(exc))
        elif isinstance(child, ast.Return):
            if child.value is None or (
                isinstance(child.value, ast.Constant) and child.value.value is None
            ):
                returns_none = True
            else:
                returns_value = True
        elif isinstance(child, ast.Call):
            func = child.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if name and name not in _NOISY_CALLS and name not in called:
                called.append(name)
    if branches:
        notes.append("It contains conditional logic.")
    if loops:
        notes.append("It iterates over data.")
    try_blocks = any(isinstance(child, (ast.Try, ast.TryStar)) for child in ast.walk(node))
    if try_blocks:
        notes.append("It handles errors with try/except blocks.")
    if raises:
        unique = sorted(set(raises))
        notes.append("It raises " + ", ".join(f"`{name}`" for name in unique) + ".")
    if returns_value:
        notes.append("It returns a computed value.")
    elif returns_none or not notes:
        notes.append("It does not return a value.")
    if called:
        notes.append("Key calls: " + ", ".join(f"`{name}`" for name in called[:5]) + ".")
    return " ".join(notes)


def _difficulty(node: ast.AST, line_count: int) -> str:
    branches = sum(
        isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.BoolOp, ast.IfExp, ast.Match))
        for child in ast.walk(node)
    )
    if line_count <= 8 and branches == 0:
        return "easy"
    if line_count > 45 or branches >= 6:
        return "hard"
    return "medium"


def _describe_callable(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    display_name: str,
    file_name: str,
    content: str,
) -> dict:
    signature = _format_signature(node)
    docstring = ast.get_docstring(node)
    line_count = (node.end_lineno or node.lineno) - node.lineno + 1
    if docstring:
        answer = f"`{display_name}{_clip(signature, 90)}` - {_clip(docstring, 560)}"
    else:
        answer = (
            f"`{display_name}{_clip(signature, 90)}` is defined in `{file_name}`. "
            f"{_behaviour_notes(node)}"
        )
    if node.name.startswith("_"):
        answer = "Private helper. " + answer
    tags = ["function" if display_name == node.name else "method"]
    if isinstance(node, ast.AsyncFunctionDef):
        tags.append("async")
    return _make_item(
        question=f"What does `{display_name}{_clip(signature, 90)}` do in `{file_name}`?",
        answer=answer,
        code=ast.get_source_segment(content, node) or "",
        tags=tags,
        difficulty=_difficulty(node, line_count),
    )


def _init_attribute_names(class_node: ast.ClassDef) -> list[str]:
    names: list[str] = []
    for child in class_node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == "__init__":
            for inner in ast.walk(child):
                targets: list[ast.expr] = []
                if isinstance(inner, ast.Assign):
                    targets = list(inner.targets)
                elif isinstance(inner, ast.AnnAssign):
                    targets = [inner.target]
                for target in targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and target.attr not in names
                    ):
                        names.append(target.attr)
    return names


def _python_items(
    source_name: str, language: str, content: str, max_items: int
) -> list[dict] | None:
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return None

    lines = content.splitlines()
    items: list[dict] = []

    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    constants: list[tuple[str, str]] = []
    seen_constants: set[str] = set()
    constant_lines: list[str] = []
    main_guard: ast.If | None = None

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id.isupper()
                    and len(target.id) > 1
                    and not target.id.startswith("_")
                    and target.id not in seen_constants
                ):
                    seen_constants.add(target.id)
                    constants.append((target.id, _clip(ast.unparse(node.value), 60)))
                    constant_lines.extend(lines[node.lineno - 1 : node.end_lineno or node.lineno])
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = node.target
            if (
                isinstance(target, ast.Name)
                and target.id.isupper()
                and len(target.id) > 1
                and not target.id.startswith("_")
                and target.id not in seen_constants
            ):
                seen_constants.add(target.id)
                constants.append((target.id, _clip(ast.unparse(node.value), 60)))
                constant_lines.extend(lines[node.lineno - 1 : node.end_lineno or node.lineno])
        elif isinstance(node, ast.If):
            test = node.test
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"
                and any(
                    isinstance(comp, ast.Constant) and comp.value == "__main__"
                    for comp in test.comparators
                )
            ):
                main_guard = node

    # 1. Module overview -----------------------------------------------------
    docstring = ast.get_docstring(tree)
    if docstring:
        overview = _clip(docstring, 560)
        doc_node = tree.body[0]
        overview_code = ast.get_source_segment(content, doc_node) or ""
    else:
        parts: list[str] = []
        if classes:
            parts.append("classes " + ", ".join(f"`{node.name}`" for node in classes[:8]))
        if functions:
            parts.append(
                "functions " + ", ".join(f"`{node.name}`" for node in functions[:10])
            )
        if constants:
            parts.append(
                "constants " + ", ".join(f"`{name}`" for name, _ in constants[:8])
            )
        listing = "; ".join(parts) if parts else "no top-level definitions"
        overview = f"`{source_name}` is a {language} module that defines {listing}."
        overview_code = "\n".join(lines[:6])
    items.append(
        _make_item(
            question=f"What is the purpose of the module `{source_name}`?",
            answer=overview,
            code=overview_code,
            tags=["module", "overview", language],
            difficulty="easy",
        )
    )

    # 2. Module constants ----------------------------------------------------
    if constants and len(items) < max_items:
        listed = "; ".join(f"`{name} = {value}`" for name, value in constants[:10])
        items.append(
            _make_item(
                question=f"Which module-level constants are defined in `{source_name}`, and what do they hold?",
                answer=f"The module defines {len(constants)} top-level constant(s): {listed}.",
                code="\n".join(constant_lines),
                tags=["constants", language],
                difficulty="easy",
            )
        )

    # 3. Entry point ---------------------------------------------------------
    if main_guard is not None and len(items) < max_items:
        calls: list[str] = []
        for statement in main_guard.body:
            for child in ast.walk(statement):
                if isinstance(child, ast.Call):
                    func = child.func
                    if isinstance(func, ast.Name) and func.id not in {"SystemExit", "exit", "quit"}:
                        calls.append(func.id + "()")
                    elif isinstance(func, ast.Attribute) and func.attr not in {"SystemExit", "exit", "quit"}:
                        calls.append(func.attr + "()")
        called = ", ".join(dict.fromkeys(calls))
        answer = (
            "When the file is executed as a script, the `if __name__ == \"__main__\":` block runs. "
            + (f"It calls {called}." if called else "It executes the guarded statements directly.")
        )
        items.append(
            _make_item(
                question=f"How is `{source_name}` executed as a script, and what does its entry point do?",
                answer=answer,
                code=ast.get_source_segment(content, main_guard) or "",
                tags=["entrypoint", "cli", language],
                difficulty="easy",
            )
        )

    # 4. Classes and their public methods ------------------------------------
    for cls in classes:
        if len(items) >= max_items:
            break
        if cls.name.startswith("_"):
            continue
        methods = [
            child
            for child in cls.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        public_methods = [m for m in methods if not m.name.startswith("_")]
        attributes = _init_attribute_names(cls)
        bases = ", ".join(f"`{ast.unparse(base)}`" for base in cls.bases)
        cls_doc = _first_paragraph(ast.get_docstring(cls))
        line_count = (cls.end_lineno or cls.lineno) - cls.lineno + 1
        answer_parts = [f"`{cls.name}` is a class in `{source_name}`"]
        if bases:
            answer_parts[0] += f" deriving from {bases}"
        answer_parts[0] += "."
        if cls_doc:
            answer_parts.append(cls_doc)
        if public_methods:
            answer_parts.append(
                "Public methods: " + ", ".join(f"`{m.name}`" for m in public_methods) + "."
            )
        else:
            answer_parts.append("It exposes no public methods.")
        if attributes:
            answer_parts.append(
                "Instance attributes: " + ", ".join(f"`{name}`" for name in attributes) + "."
            )
        items.append(
            _make_item(
                question=f"What does the class `{cls.name}` in `{source_name}` represent, and what is its public API?",
                answer=" ".join(answer_parts),
                code=ast.get_source_segment(content, cls) or "",
                tags=["class", "api", language],
                difficulty="hard" if (len(methods) > 8 or line_count > 80) else "medium",
            )
        )

        method_budget = min(6, max_items - len(items))
        documented_first = sorted(
            public_methods,
            key=lambda m: (0 if ast.get_docstring(m) else 1, m.lineno),
        )
        for method in documented_first[:method_budget]:
            if len(items) >= max_items:
                break
            items.append(
                _describe_callable(
                    method,
                    f"{cls.name}.{method.name}",
                    source_name,
                    content,
                )
            )

    # 5. Top-level functions ------------------------------------------------
    ordered_functions = sorted(
        functions, key=lambda node: (node.name.startswith("_"), node.lineno)
    )
    for func in ordered_functions:
        if len(items) >= max_items:
            break
        items.append(_describe_callable(func, func.name, source_name, content))

    return items[:max_items]


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _markdown_items(source_name: str, content: str, max_items: int) -> list[dict]:
    lines = content.splitlines()
    intro: list[str] = []
    sections: list[dict] = []
    in_fence = False
    title = ""
    current: dict | None = None

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else re.match(r"^(#{1,4})\s+(.*?)\s*#*\s*$", line)
        if match:
            level = len(match.group(1))
            heading = match.group(2).strip()
            if level == 1 and not title:
                title = heading
            if current is not None:
                sections.append(current)
            current = {"level": level, "heading": heading, "body": [], "line": index}
        elif current is not None:
            current["body"].append(line)
        else:
            intro.append(line)
    if current is not None:
        sections.append(current)

    if not title:
        title = source_name

    paragraph = ""
    for block in re.split(r"\n\s*\n", "\n".join(intro)):
        candidate = _collapse(block)
        if candidate and not candidate.startswith(("```", "|", "---")):
            paragraph = candidate
            break

    h2 = [s for s in sections if s["level"] == 2]
    h3 = [s for s in sections if s["level"] == 3]
    outline = [s for s in (h2 or h3 or sections) if s["level"] >= 2]

    items: list[dict] = []
    summary = f"`{source_name}` documents {title}."
    if paragraph:
        summary += f" {paragraph}"
    if outline:
        summary += " Main sections: " + ", ".join(f"\"{s['heading']}\"" for s in outline[:10]) + "."
    items.append(
        _make_item(
            question=f"What does the document `{source_name}` cover?",
            answer=summary,
            code="\n".join(lines[:10]),
            tags=["documentation", "overview"],
            difficulty="easy",
        )
    )

    candidates = [s for s in sections if s["level"] in (2, 3)]
    if not candidates:
        candidates = [s for s in sections if s["level"] >= 2]
    for section in candidates:
        if len(items) >= max_items:
            break
        body_text = "\n".join(section["body"]).strip()
        cleaned = _collapse(body_text)
        if cleaned:
            answer = f"The section \"{section['heading']}\" explains: {_clip(cleaned, 520)}"
        else:
            answer = f"The section \"{section['heading']}\" is a heading without body text."
        code_lines = [f"{'#' * section['level']} {section['heading']}"]
        code_lines.extend(line for line in section["body"][:12])
        items.append(
            _make_item(
                question=f"What does the \"{section['heading']}\" section of `{source_name}` describe?",
                answer=answer,
                code="\n".join(code_lines),
                tags=["documentation", "section"],
                difficulty="medium" if len(cleaned) > 240 else "easy",
            )
        )
    return items[:max_items]


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def _json_items(source_name: str, content: str, max_items: int) -> list[dict] | None:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return None

    items: list[dict] = []
    preview = json.dumps(data, indent=2, ensure_ascii=False)
    if isinstance(data, dict):
        keys = list(data.keys())
        listed = ", ".join(f"`{key}` ({_type_name(data[key])})" for key in keys[:15])
        items.append(
            _make_item(
                question=f"What top-level keys does the JSON file `{source_name}` define?",
                answer=f"`{source_name}` is a JSON object with {len(keys)} top-level key(s): {listed}.",
                code="\n".join(preview.splitlines()[:10]),
                tags=["json", "schema"],
                difficulty="easy",
            )
        )
        for key in keys:
            if len(items) >= max_items:
                break
            value = data[key]
            kind = _type_name(value)
            if isinstance(value, dict):
                detail = f"a JSON object with {len(value)} key(s): " + ", ".join(
                    f"`{name}`" for name in list(value.keys())[:8]
                )
            elif isinstance(value, list):
                detail = f"a JSON array with {len(value)} item(s)"
                if value:
                    detail += " of type " + ", ".join(sorted({_type_name(v) for v in value[:10]}))
            else:
                detail = f"a {kind} value: `{_clip(json.dumps(value, ensure_ascii=False), 120)}`"
            snippet = json.dumps({key: value}, indent=2, ensure_ascii=False)
            items.append(
                _make_item(
                    question=f"What does the `{key}` field contain in `{source_name}`?",
                    answer=f"`{key}` holds {detail}.",
                    code=snippet,
                    tags=["json", "field"],
                    difficulty="easy",
                )
            )
    elif isinstance(data, list):
        types = ", ".join(sorted({_type_name(entry) for entry in data[:20]})) or "none"
        items.append(
            _make_item(
                question=f"What is the structure of the JSON file `{source_name}`?",
                answer=f"`{source_name}` is a JSON array with {len(data)} item(s) of type: {types}.",
                code="\n".join(preview.splitlines()[:10]),
                tags=["json", "schema"],
                difficulty="easy",
            )
        )
    else:
        items.append(
            _make_item(
                question=f"What value does the JSON file `{source_name}` contain?",
                answer=f"`{source_name}` contains a single {_type_name(data)} value: `{_clip(preview, 200)}`.",
                code=preview,
                tags=["json", "value"],
                difficulty="easy",
            )
        )
    return items[:max_items]


# ---------------------------------------------------------------------------
# Generic source files / configs
# ---------------------------------------------------------------------------


def _config_keys(content: str) -> list[tuple[int, str]]:
    keys: list[tuple[int, str]] = []
    seen: set[str] = set()
    for index, line in enumerate(content.splitlines(), start=1):
        if not line or line[0].isspace() or line.lstrip().startswith(("#", ";", "[")):
            continue
        match = re.match(r"^([A-Za-z_][\w.\-]*)\s*[:=]", line)
        if match and match.group(1) not in seen:
            seen.add(match.group(1))
            keys.append((index, match.group(1)))
    return keys


def _generic_items(source_name: str, language: str, content: str, max_items: int) -> list[dict]:
    lines = content.splitlines()
    items: list[dict] = []
    lang_tag = language if language != "unknown" else "source"

    if language in {"yaml", "toml", "ini", "cfg", "hcl", "terraform"}:
        keys = _config_keys(content)
        if keys:
            items.append(
                _make_item(
                    question=f"Which top-level keys are configured in `{source_name}`?",
                    answer=(
                        f"`{source_name}` defines {len(keys)} top-level key(s): "
                        + ", ".join(f"`{name}` (line {line})" for line, name in keys[:15])
                        + "."
                    ),
                    code="\n".join(lines[:12]),
                    tags=[lang_tag, "configuration"],
                    difficulty="easy",
                )
            )

    seen_names: set[str] = set()
    for index, line in enumerate(lines):
        if len(items) >= max_items:
            break
        name = None
        for pattern in _DEF_PATTERNS:
            match = pattern.search(line)
            if match:
                name = match.group(1)
                break
        if not name or name in seen_names:
            continue
        seen_names.add(name)

        comment_lines: list[str] = []
        cursor = index - 1
        while cursor >= 0:
            previous = lines[cursor].strip()
            if previous.startswith(_COMMENT_PREFIXES):
                comment_lines.insert(0, previous)
                cursor -= 1
            else:
                break
        comment = _collapse(
            " ".join(re.sub(r"^(?:#|//+|/\*+|\*+|--|;)+\s?", "", c).replace("*/", "") for c in comment_lines)
        )

        block = [line]
        base_indent = len(line) - len(line.lstrip())
        depth = line.count("{") - line.count("}")
        cursor = index + 1
        while cursor < len(lines) and len(block) < 14:
            candidate = lines[cursor]
            if depth <= 0 and candidate.strip() and not candidate.lstrip().startswith(_COMMENT_PREFIXES):
                indent = len(candidate) - len(candidate.lstrip())
                if indent <= base_indent:
                    break
            block.append(candidate)
            depth += candidate.count("{") - candidate.count("}")
            cursor += 1
            if depth <= 0 and candidate.rstrip().endswith(("}", ";", ")")):
                break

        answer = f"`{name}` is defined in `{source_name}` at line {index + 1}."
        if comment:
            answer += f" Its inline documentation says: {comment}"
        items.append(
            _make_item(
                question=f"What is `{name}` in `{source_name}`, and what does it do?",
                answer=answer,
                code="\n".join((comment_lines[:4] if comment_lines else []) + block),
                tags=[lang_tag, "definition"],
                difficulty="easy",
            )
        )

    if not items:
        first_meaningful = next((line.strip() for line in lines if line.strip()), "")
        items.append(
            _make_item(
                question=f"What does `{source_name}` contain?",
                answer=(
                    f"`{source_name}` is a {language} file with {len(lines)} line(s). "
                    + (f"It begins with: {_clip(first_meaningful, 160)}" if first_meaningful else "")
                ),
                code="\n".join(lines[:12]),
                tags=[lang_tag, "summary"],
                difficulty="easy",
            )
        )
    return items[:max_items]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_items(
    source_name: str,
    language: str,
    content: str,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> list[dict]:
    """Return schema-valid items describing *content* without calling an LLM.

    Args:
        source_name: Basename of the file (e.g. ``app.py``).
        language: Language label from ``infer_language``.
        content: File text (already redacted/truncated by the pipeline).
        max_items: Upper bound on the number of items returned.

    Returns:
        A list of item dicts (possibly empty when the file has no usable text).
    """
    if max_items <= 0 or not content.strip():
        return []

    if language == "python":
        items = _python_items(source_name, language, content, max_items)
        if items is not None:
            return items
        return _generic_items(source_name, language, content, max_items)

    if language == "markdown":
        return _markdown_items(source_name, content, max_items)

    if language == "json":
        items = _json_items(source_name, content, max_items)
        if items is not None:
            return items

    if language in {"yaml", "toml", "shell"}:
        label = {"shell": "bash", "toml": "toml", "yaml": "yaml"}[language]
        return _generic_items(source_name, label, content, max_items)

    return _generic_items(source_name, language, content, max_items)
