"""Command-line interface: ``urdu-clean``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from urdutextclean.normalize import normalize
from urdutextclean.segment import split_sentences, tokenize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="urdu-clean",
        description=(
            "Normalize Urdu text from a file or stdin. "
            "Pure-Python core; Roman Urdu conversion needs the [translit] extra."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="UTF-8 text file. Reads stdin when omitted.",
    )
    parser.add_argument(
        "--strip-diacritics",
        action="store_true",
        help="Remove aerab (zabar, zer, pesh, shadda, sukun, tanween).",
    )
    parser.add_argument(
        "--digits",
        choices=("keep", "ascii", "urdu"),
        default="keep",
        help="Leave digits as typed, or convert to ASCII / Urdu digits.",
    )
    parser.add_argument(
        "--sentences",
        action="store_true",
        help="Print one sentence per line.",
    )
    parser.add_argument(
        "--tokens",
        action="store_true",
        help="Print one token per line.",
    )
    parser.add_argument(
        "--translit",
        action="store_true",
        help="Convert Roman Urdu to Urdu script via the public Space API.",
    )
    parser.add_argument(
        "--beam",
        type=int,
        default=4,
        help="Beam size for --translit (1-8, default 4).",
    )
    parser.add_argument(
        "--no-punct",
        action="store_true",
        help="Skip Urdu punctuation normalization.",
    )
    return parser


def _read_input(path: str | None) -> str:
    if path:
        return Path(path).read_text(encoding="utf-8")
    return sys.stdin.read()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        text = _read_input(args.path)
    except OSError as exc:
        parser.error(str(exc))

    if args.translit:
        from urdutextclean.translit import roman_to_urdu

        text = roman_to_urdu(text, beam=args.beam)

    digits = None if args.digits == "keep" else args.digits
    text = normalize(
        text,
        strip_aerab=args.strip_diacritics,
        digits=digits,
        punctuation=not args.no_punct,
    )

    if args.sentences or args.tokens:
        lines: list[str] = []
        units = split_sentences(text) if args.sentences else [text]
        for unit in units:
            if args.tokens:
                lines.extend(tokenize(unit))
            else:
                lines.append(unit)
        output = "\n".join(lines)
    else:
        output = text

    if output:
        sys.stdout.write(output + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
