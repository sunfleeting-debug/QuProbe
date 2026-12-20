"""Pack the local ACM TOSEM LaTeX workspace into an Overleaf-ready zip archive."""
from __future__ import annotations

import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
OUT_ZIP = PAPER_DIR.parent / "tosem_paper_overleaf.zip"

KEEP_FILES = [
    "main.tex",
    "refs.bib",
    "acmart.cls",
    "ACM-Reference-Format.bst",
    "LICENSE",
]
KEEP_DIRS = ["sections", "tables", "figures"]
SKIP_SUFFIXES = {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".fdb_latexmk", ".fls", ".synctex.gz"}


def main() -> None:
    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in KEEP_FILES:
            p = PAPER_DIR / fname
            if p.is_file():
                zf.write(p, arcname=fname)
                count += 1
        for dname in KEEP_DIRS:
            dpath = PAPER_DIR / dname
            if not dpath.is_dir():
                continue
            files = sorted(f for f in dpath.rglob("*") if f.is_file() and f.suffix not in SKIP_SUFFIXES)
            if not files:
                # Preserve empty directory in Overleaf zip
                zf.writestr(f"{dname}/", "")
            for f in files:
                rel = f.relative_to(PAPER_DIR).as_posix()
                zf.write(f, arcname=rel)
                count += 1
    print(f"Packed {count} files -> {OUT_ZIP}")


if __name__ == "__main__":
    main()
