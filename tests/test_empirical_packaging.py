from __future__ import annotations

from pathlib import Path


def test_third_party_notices_excluded_from_wheel_config():
    root = Path(__file__).resolve().parents[1]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "exclude = [" in text
    block = text.split("exclude = [", 1)[1].split("]", 1)[0]
    assert "THIRD_PARTY_NOTICES.md" in block
    assert (root / "THIRD_PARTY_NOTICES.md").is_file()