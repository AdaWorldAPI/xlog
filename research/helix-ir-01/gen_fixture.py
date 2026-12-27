#!/usr/bin/env python3
"""Materialize the adversarial fixture into gitignored fixtures/adversarial/."""
import pathlib
from fixture_sources import FILES

HERE = pathlib.Path(__file__).resolve().parent


def ensure():
    root = HERE / "fixtures" / "adversarial"
    for rel, text in FILES.items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.read_text() != text:
            dst.write_text(text)
    return root


if __name__ == "__main__":
    out = ensure()
    print(f"wrote {len(FILES)} fixture files under {out}")
