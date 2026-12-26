"""CLI tests for urdu-clean."""

from pathlib import Path

from urdutextclean.cli import main


def test_cli_normalizes_file(tmp_path: Path, capsys):
    src = tmp_path / "in.txt"
    src.write_text("يه كتاب ہے?\n", encoding="utf-8")
    assert main([str(src)]) == 0
    out = capsys.readouterr().out
    assert out == "یہ کتاب ہے؟\n"


def test_cli_strip_diacritics_and_ascii_digits(tmp_path: Path, capsys):
    src = tmp_path / "in.txt"
    src.write_text("عِلم ۱۲\n", encoding="utf-8")
    assert main(["--strip-diacritics", "--digits", "ascii", str(src)]) == 0
    assert capsys.readouterr().out == "علم 12\n"


def test_cli_sentences_and_tokens(tmp_path: Path, capsys):
    src = tmp_path / "in.txt"
    src.write_text("آج اچھا دن ہے۔ کل ملیں گے؟\n", encoding="utf-8")
    assert main(["--sentences", str(src)]) == 0
    assert capsys.readouterr().out == "آج اچھا دن ہے۔\nکل ملیں گے؟\n"
    assert main(["--tokens", str(src)]) == 0
    tokens = capsys.readouterr().out.splitlines()
    assert tokens[0] == "آج"
    assert "۔" in tokens
    assert "؟" in tokens
    assert "ہے" in tokens


def test_cli_stdin(monkeypatch, capsys):
    import io
    import sys

    monkeypatch.setattr(sys, "stdin", io.StringIO("كيا حال ہے\n"))
    assert main([]) == 0
    assert capsys.readouterr().out == "کیا حال ہے\n"
