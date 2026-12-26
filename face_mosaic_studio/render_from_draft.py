"""Rerender a corrected Face Mosaic Studio draft annotation file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .draft import render_from_draft
except ImportError:
    from draft import render_from_draft


def main() -> int:
    parser = argparse.ArgumentParser(description="Render edited Face Mosaic Studio tracks.jsonl")
    parser.add_argument("--draft", required=True, help="draft.json or the draft package directory")
    parser.add_argument("--output", required=True, help="corrected output video")
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    draft_path = Path(args.draft)
    if draft_path.suffix.lower() == ".json":
        root = draft_path.parent
        metadata = json.loads(draft_path.read_text(encoding="utf-8"))
    else:
        root = draft_path
        metadata = json.loads((root / "draft.json").read_text(encoding="utf-8"))
    source = root / metadata["assets"]["original"]
    tracks = root / metadata["assets"]["tracks"]
    written = render_from_draft(str(source), str(tracks), args.output, max(6, min(40, args.block_size)))
    print(f"Rendered {written} frames to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
