#!/usr/bin/env python3
"""Writes the app's page of licences: whose work is in it, and on what terms.

    android/licences.py OUT.txt

The Rust libraries are those cargo builds in for the phone, each with the
licence files in its own folder. The Android ones are all under Apache-2.0.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = "aarch64-linux-android"
# What build.gradle.kts asks for brings these.
ANDROID = "AndroidX and Jetpack Compose, CameraX (The Android Open Source Project); Kotlin and its coroutines (JetBrains); ZXing; Guava's ListenableFuture (Google); JSpecify; JNA"


def out(*cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def main(to):
    # Which are built in, and not only used to build: cargo tree knows.
    tree = out("cargo", "tree", "-q", "--locked", "-p", "fsc-phone", "--target", TARGET, "-e", "normal", "--prefix", "none", "-f", "{p}")
    built = {tuple(line.split()[:2]) for line in tree.splitlines() if line.strip()}
    meta = json.loads(out("cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", TARGET))
    texts, apache = {}, ""
    for p in meta["packages"]:
        if (p["name"], f"v{p['version']}") not in built or p["name"].startswith("fsc-"):
            continue
        folder = Path(p["manifest_path"]).parent
        files = sorted(f for f in folder.rglob("*") if f.is_file() and re.match(r"(?i)(un)?(licen[cs]e|copying|notice)", f.name) and f.suffix in ("", ".md", ".txt", ".MIT", ".APACHE"))
        files = [f for f in files if not {"tests", "examples", "benches", "target"} & set(f.relative_to(folder).parts)]
        found = []
        for f in files:
            text = f.read_text(errors="replace").strip().replace("\r\n", "\n")
            if "Apache License" in text[:200] and "Version 2.0" in text[:300]:
                apache = apache or text
                text = "Apache License, Version 2.0 (below)"
            found.append(text)
        found = sorted(set(found)) or [f"{p['license']}. By {', '.join(re.sub(r' *<.*?>', '', a) for a in p['authors']) or 'its authors'}: {p['repository'] or ''}"]
        # Where there's a choice, one is enough: the short one, not Apache's.
        if len(found) > 1 and " OR " in (p["license"] or "").replace("/", " OR ") and " AND " not in p["license"]:
            found = [t for t in found if not t.startswith("Apache License")]
        texts.setdefault("\n\n".join(found), []).append(f"{p['name']} {p['version']}")
    if not apache:
        sys.exit("no text of the Apache licence among them")
    parts = [
        "Custard Fish\n\nGNU Affero General Public License, version 3 only. Its source code and the licence's text:\nhttps://github.com/ManofJELLO/custard-fish\n\nIt's built on the work of others:",
        f"{ANDROID}\n\nApache License, Version 2.0 (below)",
        "0xProto with Nerd Fonts icons\n\n" + (ROOT / "crates/fsc-app/fonts/OFL.txt").read_text().strip(),
    ]
    parts += [", ".join(sorted(names)) + "\n\n" + text for text, names in sorted(texts.items(), key=lambda t: sorted(t[1])[0].lower())]
    Path(to).parent.mkdir(parents=True, exist_ok=True)
    Path(to).write_text("\n\n\n".join([*parts, apache]) + "\n")
    print(f"{to}: {len(built)} Rust libraries, {len(texts)} texts, {Path(to).stat().st_size // 1024} KB")


main(sys.argv[1])
