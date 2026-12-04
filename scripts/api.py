#!/usr/bin/env python3
"""Writes docs/api.md from the library's rustdoc, in the sections scripts/api.toml names.

    scripts/api.py            # rewrite docs/api.md
    scripts/api.py --check    # fail where docs/api.md differs from what it would write
    scripts/api.py --nightly  # print the nightly toolchain it builds the rustdoc JSON with

Each public item, and each public method or constant of a public type, is a row with the first
sentence of its doc comment, the features it needs beyond the default ones, and the guide sections
scripts/api.toml links it to. The rustdoc JSON is built with the pinned NIGHTLY, under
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
# A link target with one level of parentheses inside, as `(crate::handover())`.
TARGET = r"\((?:[^()]|\([^()]*\))*\)"


def plain(code):
    """A path as a caller writes it: `crate::timing::Trajectory::try_new` as `Trajectory::try_new`."""
    if not code.startswith("crate::"):
        return code
    segments = code.removeprefix("crate::").split("::")
    first_type = next((i for i, s in enumerate(segments) if s[:1].isupper()), len(segments) - 1)
    return "::".join(segments[first_type:])


def sentence(docs):
    """The first sentence of a doc comment, its intra-doc links as plain code."""
    lines = []
    for line in (docs or "").split("\n"):
        if not line.strip() or re.match(r"\s*([-*]|\d+\.)\s", line):
            break
        lines.append(line)
    text = " ".join(" ".join(lines).split())
    text = re.sub(r"\[(`[^`]+`)\]" + TARGET, r"\1", text)
    text = re.sub(r"\[(`[^`]+`)\](?!\()", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((?!https?:)(?:[^()]|\([^()]*\))*\)", r"\1", text)
    text = re.sub(r"`(crate::[^`]+)`", lambda m: f"`{plain(m.group(1))}`", text)
    end = re.search(r"(?<!\be\.g)(?<!\bi\.e)[.!?](?=\s+[A-Z`(\[])", text)
    text = text[: end.end()] if end else text
    if text.endswith(":"):
        text = text[:-1] + "."
    return text.replace("|", "\\|")


def features(item):
    """The cargo features an item's `cfg` names."""
    found = []
    for attr in item.get("attrs", []):
        text = " ".join(str(v) for v in attr.values()) if isinstance(attr, dict) else str(attr)
        found += re.findall(r'name: "feature", value: Some\("([\w-]+)"\)', text)
    return found


def slug(heading):
    """GitHub's anchor for a markdown heading."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def anchors(guide):
    """Each anchor of docs/<guide> with its heading's text."""
    headings = re.findall(r"(?m)^#{1,6} (.+)$", (ROOT / "docs" / guide).read_text())
    return {slug(h): h.strip() for h in headings}


def params(item):
    """A function's argument names, `self` left out: `(path, options)`; nothing for other items."""
    function = item["inner"].get("function")
    if function is None:
        return ""
    names = [name for name, _ in function["sig"]["inputs"] if name != "self"]
    return f"({', '.join(names)})"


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


def main():
    if "--nightly" in sys.argv:
        print(NIGHTLY)
        return
    doc = rustdoc()
    index, paths = doc["index"], doc["paths"]
    config = tomllib.loads((ROOT / "scripts/api.toml").read_text())
    default = set(tomllib.loads((ROOT / "Cargo.toml").read_text())["features"]["default"])
    errors = []

    # Every public item by id, under the shortest path a caller writes, with the features the
    # modules and re-exports it is reached through need; and every re-export of another crate.
    names, needs, external = {}, {}, {}

    def walk(module, prefix, gated):
        for child in index[str(module)]["inner"]["module"]["items"]:
            item = index.get(str(child))
            if item is None or item["visibility"] != "public":
                continue
            kind = next(iter(item["inner"]))
            here = gated | set(features(item))
            if kind == "module":
                walk(child, prefix + [item["name"]], here)
                continue
            if kind == "use":
                use = item["inner"]["use"]
                path = "::".join(prefix + [use["name"]])
                if use["is_glob"]:
                    errors.append(f"glob re-export `{use['source']}::*` at `{path}`: name its items")
                    continue
                target = use["id"]
                if target is None or str(target) not in index:
                    external[path] = (item, here)
                    continue
                if next(iter(index[str(target)]["inner"])) == "module":
                    continue
                child, name = target, use["name"]
            else:
                name = item["name"]
            path = "::".join(prefix + [name])
            if str(child) not in names or len(path) < len(names[str(child)]):
                names[str(child)] = path
                needs[str(child)] = here | set(features(index[str(child)]))

    walk(doc["root"], [], set())

    sections = {s["title"]: [] for s in config["section"]}
    by_module = {m: s["title"] for s in config["section"] for m in s.get("modules", [])}
    by_name = {n: s["title"] for s in config["section"] for n in s.get("items", [])}
    module_order = {
        (s["title"], m): i for s in config["section"] for i, m in enumerate(s.get("modules", []))
    }
    for id_, name in names.items():
        item = index[id_]
        module = paths[id_]["path"][1] if len(paths[id_]["path"]) > 2 else ""
        title = by_name.get(name) or by_module.get(module)
        if title is None:
            errors.append(f"`{name}` (module `{module}`) is in no section of scripts/api.toml")
            continue
        span = item["span"] or {"filename": "", "begin": [0, 0]}
        order = module_order.get((title, module), len(module_order))
        sections[title].append((order, span["filename"], span["begin"][0], name, id_))
    for name, (item, gated) in external.items():
        title = by_name.get(name)
        if title is None:
            errors.append(f"`{name}`, a re-export of `{item['inner']['use']['source']}`, is in no section")
            continue
        sections[title].append((len(module_order), "", 0, name, None))

    guides = {}
    links = config.get("links", {})
    rows = []

    def row(name, text, gated):
        note = sorted(set(gated) - default)
        if note:
            text += f" Feature {', '.join(f'`{f}`' for f in note)}."
        found = []
        for link in links.get(name, []):
            guide, _, anchor = link.partition("#")
            heading = guides.setdefault(guide, anchors(guide)).get(anchor)
            if heading is None:
                errors.append(f"link of `{name}`: no heading `#{anchor}` in docs/{guide}")
                continue
            found.append(f"[{heading.lower()}]({link})")
        if found:
            text += f" Guide: {', '.join(found)}."
        rows.append(name)
        return f"| `{name}{{params}}` | {text} |"

    out = [config["header"].strip(), ""]
    for s in config["section"]:
        out += [f"## {s['title']}", "", f"Guide: {s['guide']}.", "", "| | |", "|---|---|"]
        for *_, name, id_ in sorted(sections[s["title"]]):
            if id_ is None:
                item, gated = external[name]
                text = sentence(item["docs"]) or f"`{item['inner']['use']['source']}`, re-exported."
                out.append(row(name, text, gated).replace("{params}", ""))
                continue
            item = index[id_]
            text = sentence(item["docs"]) + parts(index, item)
            out.append(row(name, text, needs[id_]).replace("{params}", params(item)))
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
                gated = needs[id_] | set(features(member))
                line = row(f"{name}::{member['name']}", sentence(member["docs"]), gated)
                out.append(line.replace("{params}", params(member)))
        out.append("")
    errors += [f"`{name}` in [links] has no row" for name in links if name not in rows]
    if errors:
        sys.exit("scripts/api.py:\n  " + "\n  ".join(errors))
    text = "\n".join(out)
    target = ROOT / "docs/api.md"
    if "--check" in sys.argv:
        if target.read_text() != text:
            sys.exit("docs/api.md differs from the rustdoc: run scripts/api.py and commit it")
        return
    target.write_text(text)


if __name__ == "__main__":
    main()
