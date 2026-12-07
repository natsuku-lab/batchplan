#!/usr/bin/env python3
"""Checks what the repository's Markdown pages point at: every link between them reaches its file
and the heading it names, and every test or function a page names in code (a `snake_case` name of
four words or more, as `plans_do_not_depend_on_the_batch`) is still named in the source.

    scripts/links.py

Anchors are GitHub's: a heading's text without its Markdown, lower case, with everything but
letters, digits, spaces, hyphens and underscores dropped and each space a hyphen; a repeated
heading takes `-1`, `-2` on. Links to the web, and the changelog (which keeps the releases' text
as it was), are not checked, nor are linked files, whose relative links read from their target's
folder.
"""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
# A Markdown link's target, `[text](target)`, or an HTML link's, `href="target"`.
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|href=\"([^\"]+)\"")
FENCE = re.compile(r"^\s*(```|~~~)")
# A name in code of four words or more: a test's or a function's.
NAME = re.compile(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+){3,})`")
SOURCE = (".rs", ".py", ".wgsl", ".sh")


def unfenced(text):
    """`text` with its fenced code blocks blanked, its lines kept."""
    lines, fenced = [], False
    for line in text.splitlines():
        fence = bool(FENCE.match(line))
        fenced ^= fence
        lines.append("" if fenced or fence else line)
    return "\n".join(lines)


def without_code(text):
    """`text` without fenced code or code spans, a span across lines included, its lines kept."""

    def blank(span):
        return "\n" * span.group().count("\n")

    return re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", blank, unfenced(text), flags=re.S)


def anchors(path):
    """The anchors a Markdown page's headings and `id`/`name` attributes give."""
    text = path.read_text()
    found, seen = set(re.findall(r"<a\s+(?:id|name)=\"([^\"]+)\"", text)), {}
    for line in unfenced(text).splitlines():
        heading = re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not heading:
            continue
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.group(1))
        title = re.sub(r"<[^>]+>", "", title).replace("`", "").replace("*", "")
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        found.add(slug if count == 0 else f"{slug}-{count}")
    return found


def main():
    files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    pages = [f for f in files if f.endswith(".md") and f != "CHANGELOG.md"]
    pages = [f for f in pages if not (ROOT / f).is_symlink()]
    named = set()
    for f in files:
        if f.endswith(SOURCE) and (ROOT / f).is_file():
            named |= set(re.findall(r"\b[a-z_][a-z0-9_]*\b", (ROOT / f).read_text()))
    cache, broken = {}, []
    for page in pages:
        source = ROOT / page
        text = source.read_text()
        for number, line in enumerate(without_code(text).splitlines(), 1):
            for match in LINK.finditer(line):
                target = match.group(1) or match.group(2)
                if re.match(r"[a-z][a-z0-9+.-]*:", target):
                    continue
                file, _, anchor = unquote(target).partition("#")
                path = (source.parent / file).resolve() if file else source
                if not path.exists():
                    broken.append(f"{page}:{number}: {target}: no such file")
                elif anchor and path.suffix == ".md":
                    if path not in cache:
                        cache[path] = anchors(path)
                    if anchor not in cache[path]:
                        broken.append(f"{page}:{number}: {target}: no such heading")
        for number, line in enumerate(unfenced(text).splitlines(), 1):
            for name in NAME.findall(line):
                if name not in named:
                    broken.append(f"{page}:{number}: `{name}`: named nowhere in the source")
    for line in broken:
        print(f"links: {line}")
    sys.exit(bool(broken))


if __name__ == "__main__":
    main()
