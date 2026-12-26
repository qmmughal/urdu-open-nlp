"""Convert Urdu and Eastern Arabic-Indic digits to ASCII and back."""

from __future__ import annotations

_ASCII = "0123456789"
_URDU = "۰۱۲۳۴۵۶۷۸۹"  # U+06F0..U+06F9 EXTENDED ARABIC-INDIC
_ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"  # U+0660..U+0669 ARABIC-INDIC

_TO_ASCII = str.maketrans(_URDU + _ARABIC_INDIC, _ASCII + _ASCII)
_TO_URDU = str.maketrans(_ASCII + _ARABIC_INDIC, _URDU + _URDU)
_ASCII_TO_ARABIC_INDIC = str.maketrans(_ASCII, _ARABIC_INDIC)


def to_ascii_digits(text: str | None) -> str:
    """Map Urdu (۰-۹) and Arabic-Indic (٠-٩) digits to ASCII 0-9."""
    if not text:
        return ""
    return text.translate(_TO_ASCII)


def to_urdu_digits(text: str | None) -> str:
    """Map ASCII 0-9 and Arabic-Indic ٠-٩ digits to Urdu ۰-۹."""
    if not text:
        return ""
    return text.translate(_TO_URDU)


def to_arabic_indic_digits(text: str | None) -> str:
    """Map ASCII 0-9 to Arabic-Indic ٠-٩. Urdu digits are converted via ASCII."""
    if not text:
        return ""
    return to_ascii_digits(text).translate(_ASCII_TO_ARABIC_INDIC)
