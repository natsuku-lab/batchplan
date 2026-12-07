#!/usr/bin/env python3
"""Holds the library's size and complexity counts to the budgets in scripts/budgets.toml.

    scripts/budgets.py          # fail where a count differs from its budget
    scripts/budgets.py --write  # set every budget to its count

The counts are of the library, `src/`: of its code but what only tests compile (as clippy's `--lib`
sees it), of its files whole, and of docs/api.md; and of the words of the guides and AGENTS.md. A
count over its budget fails: lower the count, or raise the budget in the same change, where a
reviewer sees it. A count under its budget fails too, so that no budget leaves room a later change
could fill unseen: lower the budget in the same change. After a rebase onto changes that moved
counts, or a new toolchain in rust-toolchain.toml (the clippy counts are its lints' findings),
--write recounts: read its diff before committing it. The clippy counts check the library with every
feature where scripts/check.sh checks it, the same target directory, flags and dependencies, the
library alone built apart.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = ROOT / "scripts" / "budgets.toml"
# The clippy lints counted, at these thresholds (clippy.toml's names).
THRESHOLDS = {
    "too-many-lines-threshold": 70,
    "excessive-nesting-threshold": 4,
    "too-many-arguments-threshold": 5,
    "cognitive-complexity-threshold": 15,
}
COUNTED = ["too_many_lines", "excessive_nesting", "too_many_arguments", "cognitive_complexity"]
LOSSY = ["cast_possible_truncation", "cast_sign_loss", "cast_possible_wrap"]
# Each budget, in budgets.toml's order, with what it counts.
RULES = {
    "api_rows": "rows of docs/api.md",
    "public_fields": "`pub` fields of structs",
    "options_fields": "fields docs/api.md lists of the `*Options` structs and `GripperCalibration`",
    "code_lines": "lines of code: not blank once comments and strings' contents are left out",
    "branches": "`if`s, match arms, `while` and `for` loops",
    "too_many_lines": "functions over 70 lines (clippy::too_many_lines)",
    "excessive_nesting": "blocks nested deeper than 4 (clippy::excessive_nesting)",
    "too_many_arguments": "functions of more than 5 arguments (clippy::too_many_arguments)",
    "cognitive_complexity": "functions of a cognitive complexity over 15 (clippy's lint of it)",
    "lossy_casts": "findings of clippy's three lints of casts that truncate, lose a sign or wrap",
    "inline_attributes": "`inline(always)` and `inline(never)`",
    "feature_cfgs": "`cfg`, `cfg!` and `cfg_attr` whose condition names a feature",
    "non_exhaustive": "`#[non_exhaustive]` attributes",
    "long_files": "files over 1,000 lines",
    "guide_words": "words of README.md and docs/ but api, architecture, benchmarks, verification",
    "agents_words": "words of AGENTS.md",
}
# The pages under docs/ that are not guides: generated from the rustdoc, or for contributors.
# Words are counted as `words` counts them.
NOT_GUIDES = ["api.md", "architecture.md", "benchmarks.md", "verification.md"]
# What `strip` blanks: a line comment, a block comment's start, a raw string's start, a string, a
# char literal (not a lifetime).
LITERAL = re.compile(
    r"""//[^\n]*|/\*|(?<!\w)b?r(#*)"|b?"(?:[^"\\]|\\.)*"|'(?:\\.[^']*|[^\\'])'""", re.S
)


def strip(src):
    """Rust source without comments, string and char literals blanked, its newlines kept."""
    out, at = [], 0
    while found := LITERAL.search(src, at):
        out.append(src[at : found.start()])
        token, end = found.group(), found.end()
        if token == "/*":
            depth = 1
            while depth and end < len(src):
                step = src[end : end + 2]
                depth += {"/*": 1, "*/": -1}.get(step, 0)
                end += 2 if step in ("/*", "*/") else 1
        elif found.group(1) is not None:
            close = src.find('"' + found.group(1), end)
            end = len(src) if close < 0 else close + 1 + len(found.group(1))
        lines = "\n" * src.count("\n", found.start(), end)
        if token.startswith("/"):
            out.append(lines)
        elif token.startswith("'"):
            out.append("' '")
        else:
            out.append('""' + lines)
        at = end
    out.append(src[at:])
    return "".join(out)


def closing(text, at):
    """The index past the bracket that closes the one at `at`."""
    pair, depth = {"(": ")", "[": "]", "{": "}"}[text[at]], 0
    for end in range(at, len(text)):
        depth += {text[at]: 1, pair: -1}.get(text[end], 0)
        if depth == 0:
            return end + 1
    return len(text)


def split(text):
    """`text`'s comma-separated parts at bracket depth 0."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [p for p in [*parts, text[start:]] if p.strip()]


def holds(condition):
    """Whether a `cfg` condition holds in the library: False where only tests compile, True where
    it always holds, None where it depends on the build."""
    m = re.fullmatch(r"\s*(all|any|not)\s*\((.*)\)\s*", condition, re.S)
    if not m:
        return False if condition.strip() in ("test", "doctest") else None
    parts = [holds(p) for p in split(m.group(2))]
    if m.group(1) == "not":
        return None if parts[0] is None else not parts[0]
    if m.group(1) == "all":
        return False if False in parts else (True if all(parts) else None)
    return True if True in parts else (False if parts.count(False) == len(parts) else None)


def library(path):
    """A source file stripped, without the items only tests compile (a `cfg` that needs `test`)."""
    code, out, at = strip(path.read_text()), [], 0
    for m in re.finditer(r"#(!?)\[cfg\(", code):
        if m.start() < at or holds(code[m.end() : closing(code, m.end() - 1) - 1]) is not False:
            continue
        if m.group(1):
            return ""
        # The item: past its attributes, to its `;` or through its braces.
        end = closing(code, m.start() + 1 + len(m.group(1)))
        while attribute := re.match(r"\s*#\[", code[end:]):
            end = closing(code, end + attribute.end() - 1)
        depth = 0
        while end < len(code) and not (depth == 0 and code[end] in ";{"):
            depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(code[end], 0)
            end += 1
        end = closing(code, end) if code[end : end + 1] == "{" else end + 1
        out.append(code[at : m.start()] + "\n" * code.count("\n", m.start(), end))
        at = end
    return "".join(out) + code[at:]


def words(path):
    """The words a reader reads on a Markdown page: outside its fenced code blocks, its tables'
    cells included but not their pipes or separator rows, and no HTML tag or its attributes."""
    count, fenced = 0, False
    for line in path.read_text().splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and not re.fullmatch(r"\s*\|[\s|:-]*", line):
            count += len(re.sub(r"<[^>]*>|\|", " ", line).split())
    return count


def guide_counts():
    pages = [ROOT / "README.md"]
    pages.extend(p for p in sorted((ROOT / "docs").glob("*.md")) if p.name not in NOT_GUIDES)
    per_page = {p.relative_to(ROOT).as_posix(): words(p) for p in pages}
    return {
        "guide_words": sum(per_page.values()),
        "agents_words": words(ROOT / "AGENTS.md"),
        "page_words": per_page,
    }


def feature_conditions(code):
    """`cfg(..)`, `cfg!(..)` and `cfg_attr(..)` whose condition names a feature."""
    found = 0
    for m in re.finditer(r"\bcfg(?:_attr)?!?\(", code):
        depth, end = 1, m.end()
        while end < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[end], 0)
            end += 1
        found += bool(re.search(r"\bfeature\b", code[m.end() : end]))
    return found


def static_counts():
    files = sorted((ROOT / "src").rglob("*.rs"))
    code = [library(f) for f in files]
    every = "\n".join(code)
    rows = re.findall(r"(?m)^\| `([^`]+)` \| (.*) \|$", (ROOT / "docs" / "api.md").read_text())
    options = 0
    for name, text in rows:
        if re.fullmatch(r"(?:\w+::)*(?:\w+Options|GripperCalibration)", name):
            listed = re.search(r"Fields: ((?:`\w+`(?:, )?)+)", text)
            options += len(re.findall(r"`\w+`", listed.group(1))) if listed else 0
    branches = (r"\bif\b", r"=>", r"\bwhile\b", r"\bfor\b[^;{]*?\bin\b")
    return {
        "api_rows": len(rows),
        "public_fields": len(re.findall(r"(?m)^\s*pub \w+\s*:\s", every)),
        "options_fields": options,
        "code_lines": sum(1 for line in every.split("\n") if line.strip()),
        "branches": sum(len(re.findall(b, every)) for b in branches),
        "inline_attributes": len(re.findall(r"\binline\((?:always|never)\)", every)),
        "feature_cfgs": sum(map(feature_conditions, code)),
        "non_exhaustive": len(re.findall(r"#\[non_exhaustive\]", every)),
        "long_files": sum(1 for f in files if len(f.read_text().splitlines()) > 1000),
    }


def clippy_counts():
    # The repository's clippy.toml with the thresholds, written only when it changes, so that a
    # library that did not change is not checked again.
    conf = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "budgets" / "clippy.toml"
    conf.parent.mkdir(parents=True, exist_ok=True)
    settings = (ROOT / "clippy.toml").read_text()
    settings += "".join(f"{k} = {v}\n" for k, v in THRESHOLDS.items())
    if not conf.exists() or conf.read_text() != settings:
        conf.write_text(settings)
    # --force-warn counts a finding whatever an `expect` or `allow` on it says.
    lints = [arg for lint in COUNTED + LOSSY for arg in ("--force-warn", f"clippy::{lint}")]
    # A profile setting no lint reads builds this check of the library apart from check.sh's, so
    # that neither makes the other check it again; the dependencies are check.sh's.
    apart = ["--config", "profile.dev.package.batchplan.opt-level=1"]
    check = ["cargo", "clippy", "--lib", "--all-features", *apart, "--message-format=json"]
    run = subprocess.run(
        [*check, "--quiet", "--", *lints],
        cwd=ROOT,
        env=dict(os.environ, CLIPPY_CONF_DIR=str(conf.parent)),
        capture_output=True,
        text=True,
    )
    found, errors, finished = set(), [], False
    for line in run.stdout.splitlines():
        message = json.loads(line)
        finished |= message.get("reason") == "build-finished" and message["success"]
        if message.get("reason") == "compiler-message":
            code = (message["message"].get("code") or {}).get("code", "")
            spans = [s for s in message["message"]["spans"] if s["is_primary"]]
            found |= {(code, s["file_name"], s["line_start"], s["column_start"]) for s in spans}
            if message["message"]["level"] == "error":
                errors.append(message["message"]["rendered"])
    if run.returncode or not finished:
        sys.exit("budgets: the library's clippy check failed:\n" + "".join(errors) + run.stderr)

    def findings(lint):
        return sum(1 for code, *_ in found if code == f"clippy::{lint}")

    return {lint: findings(lint) for lint in COUNTED} | {"lossy_casts": sum(map(findings, LOSSY))}


def write(counts):
    lines = [
        "# The library's size and complexity budgets, and the guides' words: scripts/budgets.py",
        "# counts them on every check and fails where a count differs from its number. A change",
        "# that lowers a count lowers its number; one that raises a count raises it here, where",
        "# review sees it. `scripts/budgets.py --write` sets each to its count.",
    ]
    for name, what in RULES.items():
        lines += ["", f"# {what}", f"{name} = {counts[name]}"]
    lines += ["", "[page_words]"]
    lines.extend(f'"{page}" = {count}' for page, count in counts["page_words"].items())
    BUDGETS.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="store_true", help="count only Markdown words")
    parser.add_argument("--write", action="store_true", help="set budgets to the measured counts")
    args = parser.parse_args()
    budgets = tomllib.loads(BUDGETS.read_text())
    counts = guide_counts()
    if not args.text:
        counts.update(static_counts() | clippy_counts())
    if args.write:
        write(budgets | counts)
        return
    pages = counts.pop("page_words")
    expected = budgets.pop("page_words", {})
    failed = False
    for page in sorted(pages.keys() | expected.keys()):
        if pages.get(page) != expected.get(page):
            print(f"budgets: {page}: counted {pages.get(page)}, budget {expected.get(page)}")
            failed = True
    for name in counts:
        what = RULES[name]
        count, budget = counts[name], budgets.get(name)
        if count == budget:
            continue
        failed = True
        if budget is None:
            print(f"budgets: {name} ({what}) has no budget: run scripts/budgets.py --write")
        elif count > budget:
            print(
                f"budgets: {name} ({what}) is {count}, over its budget of {budget}: lower the "
                f"count, or raise `{name}` to {count} in scripts/budgets.toml in this change"
            )
        else:
            print(
                f"budgets: {name} ({what}) is {count}, under its budget of {budget}: lower "
                f"`{name}` to {count} in scripts/budgets.toml in this change"
            )
    sys.exit(failed)


if __name__ == "__main__":
    main()
