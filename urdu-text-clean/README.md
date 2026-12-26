# urdu-text-clean

Pure-Python Urdu text cleaning for the [Urdu Open NLP Suite](https://github.com/qmmughal/urdu-open-nlp).

By **Qaiser Mehmood** / **92 Logics**. MIT license.

The core package has no third-party dependencies. Optional Roman Urdu → Urdu script conversion calls our public Space for [`qmmughal/roman-urdu-transliterator`](https://huggingface.co/qmmughal/roman-urdu-transliterator).

## Install

```bash
pip install "git+https://github.com/qmmughal/urdu-open-nlp#subdirectory=urdu-text-clean"
```

Optional transliteration extra (`gradio_client` only; the core still works without it):

```bash
pip install "urdu-text-clean[translit] @ git+https://github.com/qmmughal/urdu-open-nlp#subdirectory=urdu-text-clean"
```

Python 3.9 or newer.

## Python usage

```python
from urdutextclean import normalize, split_sentences, tokenize, to_ascii_digits, to_urdu_digits

raw = "يه كتاب ہے? قيمت ۱۲ روپے, آج موسم اچھا ہے."
clean = normalize(raw)
# یہ کتاب ہے؟ قیمت ۱۲ روپے، آج موسم اچھا ہے۔

print(to_ascii_digits(clean))   # Urdu / Arabic-Indic digits → 0-9
print(to_urdu_digits("باب 12"))  # 0-9 → Urdu digits

print(split_sentences(clean))
print(tokenize(clean))

plain = normalize("عِلْمٌ", strip_aerab=True)  # علم
```

`normalize()`:

- maps Arabic yeh / kaf / heh (and related forms) to Urdu `ی` `ک` `ہ`
- composes hamza sequences (`یٔ` → `ئ`, `ۂ` → `ۂ`)
- removes tatweel / kashida and stray zero-width characters
- keeps ZWNJ when it sits between two letters
- normalizes whitespace and Urdu punctuation (`۔` `؟` `،`)
- optionally strips aerab and converts digits

Roman Urdu (needs the `[translit]` extra and network access to the Space):

```python
from urdutextclean import roman_to_urdu

print(roman_to_urdu("mujhe kal office jana hai"))
```

The Hub model is a custom PyTorch character transformer, not a Transformers checkpoint. This package therefore calls the public Gradio Space [`qmmughal/roman-urdu-transliterator`](https://huggingface.co/spaces/qmmughal/roman-urdu-transliterator) (`api_name="/convert"`) instead of downloading weights.

## CLI

```bash
echo "يه كتاب ہے?" | urdu-clean
urdu-clean --strip-diacritics --digits ascii input.txt
urdu-clean --sentences input.txt
urdu-clean --tokens input.txt
urdu-clean --translit roman.txt
```

`urdu-clean` reads a UTF-8 file or stdin and writes UTF-8 to stdout.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
