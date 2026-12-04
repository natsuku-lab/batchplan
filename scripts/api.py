#!/usr/bin/env python3
"""Writes docs/api.md from the library's rustdoc, in the sections scripts/api.toml names.

    scripts/api.py            # rewrite docs/api.md
    scripts/api.py --check    # fail where docs/api.md differs from what it would write
    scripts/api.py --nightly  # print the nightly toolchain it builds the rustdoc JSON with

Each public item, and each public method or constant of a public type, is a row with the first
sentence of its doc comment. The rustdoc JSON is built with the pinned NIGHTLY, under
$CARGO_TARGET_DIR (default target/).
"""

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

# Rustdoc's JSON format changes between nightlies: the script reads the format NIGHTLY writes.
# Bump the two together.
NIGHTLY = "nightly-2026-10-21"
FORMAT_VERSION = 61
ROOT = Path(__file__).resolve().parent.parent


def sentence(docs):
    """The first sentence of a doc comment, its intra-doc links as plain code."""
    text = " ".join((docs or "").split("\n\n")[0].split())
    text = re.sub(r"\[(`[^`]+`)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[(`[^`]+`)\]", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((?!https?:)[^)]*\)", r"\1", text)
    end = re.search(r"(?<!\be\.g)(?<!\bi\.e)[.!?](?=\s+[A-Z`(\[])", text)
    text = text[: end.end()] if end else text
    return text.replace("|", "\\|")


def params(item):
    """A function's argument names, `self` left out: `(path, options)`; nothing for other items."""
    function = item["inner"].get("function")
    if function is None:
        return ""
    names = [name for name, _ in function["sig"]["inputs"] if name != "self"]
    return f"({', '.join(names)})"


def rustdoc():
    """The library's rustdoc as JSON, every feature on but the GPU's absence."""
    command = ["cargo", f"+{NIGHTLY}", "rustdoc", "--quiet", "-p", "batchplan", "--lib"]
    command += ["--features", "lerobot,usd", "--", "-Z", "unstable-options", "--output-format", "json"]
    subprocess.run(command, cwd=ROOT, check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    doc = json.loads((target / "doc/batchplan.json").read_text())
    if doc["format_version"] != FORMAT_VERSION:
        sys.exit(f"{NIGHTLY} wrote rustdoc JSON format {doc['format_version']}, not {FORMAT_VERSION}")
    return doc


def parts(index, item):
    """An enum's variants, or a struct's public fields, as a list after the sentence."""
    inner = item["inner"]
    if "enum" in inner:
        ids, label = inner["enum"]["variants"], "Variants"
    elif "plain" in (inner.get("struct", {}).get("kind") or {}):
        ids, label = inner["struct"]["kind"]["plain"]["fields"], "Fields"
    else:
        return ""
    members = [index[str(i)] for i in ids if str(i) in index]
    names = [m["name"] for m in members if label == "Variants" or m["visibility"] == "public"]
    return f" {label}: {', '.join(f'`{n}`' for n in names)}." if names else ""


def main():
    if "--nightly" in sys.argv:
        print(NIGHTLY)
        return
    doc = rustdoc()
    index, paths = doc["index"], doc["paths"]
    config = tomllib.loads((ROOT / "scripts/api.toml").read_text())

    # Every public item by id, under the shortest path a caller writes.
    names = {}

    def walk(module, prefix):
        for child in index[str(module)]["inner"]["module"]["items"]:
            item = index.get(str(child))
            if item is None or item["visibility"] != "public":
                continue
            kind = next(iter(item["inner"]))
            if kind == "module":
                walk(child, prefix + [item["name"]])
                continue
            if kind == "use":
                target = item["inner"]["use"]["id"]
                if target is None or str(target) not in index:
                    continue
                if next(iter(index[str(target)]["inner"])) == "module":
                    continue
                child, name = target, item["inner"]["use"]["name"]
            else:
                name = item["name"]
            path = "::".join(prefix + [name])
            if str(child) not in names or len(path) < len(names[str(child)]):
                names[str(child)] = path

    walk(doc["root"], [])

    sections = {s["title"]: [] for s in config["section"]}
    by_module = {m: s["title"] for s in config["section"] for m in s.get("modules", [])}
    by_name = {n: s["title"] for s in config["section"] for n in s.get("items", [])}
    module_order = {
        (s["title"], m): i for s in config["section"] for i, m in enumerate(s.get("modules", []))
    }
    unplaced = []
    for id_, name in names.items():
        item = index[id_]
        module = paths[id_]["path"][1] if len(paths[id_]["path"]) > 2 else ""
        title = by_name.get(name) or by_module.get(module)
        if title is None:
            unplaced.append(f"{name} (module `{module}`)")
            continue
        span = item["span"] or {"filename": "", "begin": [0, 0]}
        order = module_order.get((title, module), len(module_order))
        sections[title].append((order, span["filename"], span["begin"][0], id_, name))
    if unplaced:
        sys.exit("public items in no section of scripts/api.toml:\n  " + "\n  ".join(sorted(unplaced)))

    out = [config["header"].strip(), ""]
    for s in config["section"]:
        out += [f"## {s['title']}", "", f"Guide: {s['guide']}.", "", "| | |", "|---|---|"]
        for *_, id_, name in sorted(sections[s["title"]]):
            item = index[id_]
            out.append(f"| `{name}{params(item)}` | {sentence(item['docs'])}{parts(index, item)} |")
            kind = next(iter(item["inner"]))
            if kind not in ("struct", "enum"):
                continue
            members = []
            for impl in item["inner"][kind]["impls"]:
                inner = index[str(impl)]["inner"]["impl"]
                if inner["trait"] is not None:
                    continue
                for m in inner["items"]:
                    member = index.get(str(m))
                    if member and member["visibility"] == "public":
                        members.append((member["span"]["begin"][0], member))
            for _, member in sorted(members, key=lambda x: x[0]):
                row = f"`{name}::{member['name']}{params(member)}`"
                out.append(f"| {row} | {sentence(member['docs'])} |")
        out.append("")
    text = "\n".join(out)
    target = ROOT / "docs/api.md"
    if "--check" in sys.argv:
        if target.read_text() != text:
            sys.exit("docs/api.md differs from the rustdoc: run scripts/api.py and commit it")
        return
    target.write_text(text)


if __name__ == "__main__":
    main()
