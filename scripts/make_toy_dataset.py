"""Thin wrapper: python scripts/make_toy_dataset.py data/raw/toy  (same as `vf toy-data`)."""

import sys

from vf.toy import make_toy_corpus

if __name__ == "__main__":
    out = make_toy_corpus(sys.argv[1] if len(sys.argv) > 1 else "data/raw/toy",
                          inject_silence_shortcut="--inject-silence-shortcut" in sys.argv)
    print(f"toy corpus -> {out} (procedural audio, no human speech)")
