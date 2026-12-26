"""Roman Urdu transliteration tests (Space client mocked)."""

import urdutextclean
from urdutextclean.translit import extract_urdu_from_space_html, roman_to_urdu


class _FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def predict(self, text, beam, api_name):
        self.calls.append({"text": text, "beam": beam, "api_name": api_name})
        return (self.payload, "ok")


def test_extract_urdu_lines_from_space_html():
    html = (
        "<div class='ur-out' dir='rtl' lang='ur'>"
        "<div class='ur-line'>مجھے کل دفتر جانا ہے</div>"
        "<div class='ur-line'>آپ کیسے ہیں؟</div>"
        "</div>"
    )
    assert extract_urdu_from_space_html(html) == "مجھے کل دفتر جانا ہے\nآپ کیسے ہیں؟"


def test_placeholder_html_is_empty():
    html = "<div class='ur-line'>یہاں اردو نتیجہ آئے گا</div>"
    assert extract_urdu_from_space_html(html) == ""


def test_roman_to_urdu_uses_convert_endpoint():
    client = _FakeClient("<div class='ur-line'>مجھے کل دفتر جانا ہے</div>")
    out = roman_to_urdu("mujhe kal office jana hai", beam=4, client=client)
    assert out == "مجھے کل دفتر جانا ہے"
    assert client.calls == [
        {"text": "mujhe kal office jana hai", "beam": 4, "api_name": "/convert"}
    ]


def test_package_lazy_wrapper():
    client = _FakeClient("<div class='ur-line'>سلام</div>")
    assert urdutextclean.roman_to_urdu("salam", client=client) == "سلام"


def test_empty_roman_input():
    assert roman_to_urdu("") == ""
    assert roman_to_urdu(None) == ""


def test_core_import_does_not_require_gradio():
    import importlib

    normalize_mod = importlib.import_module("urdutextclean.normalize")
    assert normalize_mod.normalize("کتاب") == "کتاب"
