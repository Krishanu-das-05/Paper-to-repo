"""Extract and expand LaTeX macros from .tex source preambles.

Handles: \\newcommand, \\renewcommand, \\def, \\DeclareMathOperator.
Supports macros with arguments (#1, #2, ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NEWCOMMAND_PATTERN = re.compile(
    r"\\(?:new|renew)command\*?"
    r"\s*\{?(\\[a-zA-Z]+)\}?"
    r"(?:\s*\[(\d+)\])?"
    r"(?:\s*\[[^\]]*\])?"  # optional default arg
    r"\s*\{",
    re.MULTILINE,
)

_DEF_PATTERN = re.compile(
    r"\\def\s*(\\[a-zA-Z]+)"
    r"((?:#\d)*)"
    r"\s*\{",
    re.MULTILINE,
)

_DECLARE_MATH_OP_PATTERN = re.compile(
    r"\\DeclareMathOperator\*?"
    r"\s*\{(\\[a-zA-Z]+)\}"
    r"\s*\{([^}]*)\}",
    re.MULTILINE,
)


@dataclass
class Macro:
    name: str
    nargs: int
    body: str


def _find_matching_brace(text: str, start: int) -> int:
    """Find the index of the closing brace matching the opening brace at `start`."""
    if start >= len(text) or text[start] != "{":
        return -1
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        elif text[i] == "\\":
            i += 1  # skip escaped char
        i += 1
    return -1


def _extract_braced_body(text: str, brace_start: int) -> str | None:
    """Extract content between matching braces starting at brace_start."""
    end = _find_matching_brace(text, brace_start)
    if end == -1:
        return None
    return text[brace_start + 1 : end]


def extract_macros(tex_source: str) -> list[Macro]:
    """Extract all macro definitions from .tex source."""
    macros: list[Macro] = []

    for match in _NEWCOMMAND_PATTERN.finditer(tex_source):
        name = match.group(1)
        nargs = int(match.group(2)) if match.group(2) else 0
        brace_start = match.end() - 1
        body = _extract_braced_body(tex_source, brace_start)
        if body is not None:
            macros.append(Macro(name=name, nargs=nargs, body=body))

    for match in _DEF_PATTERN.finditer(tex_source):
        name = match.group(1)
        param_text = match.group(2)
        nargs = param_text.count("#") if param_text else 0
        brace_start = match.end() - 1
        body = _extract_braced_body(tex_source, brace_start)
        if body is not None:
            macros.append(Macro(name=name, nargs=nargs, body=body))

    for match in _DECLARE_MATH_OP_PATTERN.finditer(tex_source):
        name = match.group(1)
        op_text = match.group(2)
        body = f"\\operatorname{{{op_text}}}"
        macros.append(Macro(name=name, nargs=0, body=body))

    return macros


def _consume_argument(text: str, pos: int) -> tuple[str, int] | None:
    """Consume one macro argument starting at pos. Returns (arg_content, new_pos)."""
    while pos < len(text) and text[pos] in " \t\n":
        pos += 1
    if pos >= len(text):
        return None
    if text[pos] == "{":
        end = _find_matching_brace(text, pos)
        if end == -1:
            return None
        return text[pos + 1 : end], end + 1
    else:
        return text[pos], pos + 1


def expand_macros(latex: str, macros: list[Macro], max_iterations: int = 20) -> str:
    """Expand all macros in a LaTeX string until no more substitutions are possible."""
    if not macros:
        return latex

    macro_map = {m.name: m for m in macros}

    macro_name_pattern = re.compile(
        r"(" + "|".join(re.escape(m.name) for m in macros) + r")(?![a-zA-Z])"
    )

    for _ in range(max_iterations):
        match = macro_name_pattern.search(latex)
        if not match:
            break

        macro_name = match.group(1)
        macro = macro_map[macro_name]
        start = match.start()
        end = match.end()

        if macro.nargs == 0:
            latex = latex[:start] + macro.body + latex[end:]
        else:
            args: list[str] = []
            pos = end
            for _ in range(macro.nargs):
                result = _consume_argument(latex, pos)
                if result is None:
                    break
                arg_content, pos = result
                args.append(arg_content)

            if len(args) == macro.nargs:
                expanded = macro.body
                for i, arg in enumerate(args, 1):
                    expanded = expanded.replace(f"#{i}", arg)
                latex = latex[:start] + expanded + latex[pos:]
            else:
                latex = latex[:start] + macro.body + latex[end:]

    return latex
