"""Merge the expert adapter into the pinned BF16 model before either second stage."""

import argparse
from pathlib import Path

from evaluate import load, merge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, tok = load()
    merged = merge(model, [args.adapter])
    merged.save_pretrained(args.output)
    tok.save_pretrained(args.output)


if __name__ == "__main__":
    main()
