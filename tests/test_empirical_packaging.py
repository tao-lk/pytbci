from __future__ import annotations

from pathlib import Path


def test_license_and_third_party_notices_included_in_package_config():
    root = Path(__file__).resolve().parents[1]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "exclude = [" not in text
    include_block = text.split("include = [", 1)[1].split("]", 1)[0]
    assert "LICENSE" in include_block
    assert "THIRD_PARTY_NOTICES.md" in include_block
    assert "python/tbci/skills/**" in include_block
    assert (root / "LICENSE").is_file()
    assert (root / "THIRD_PARTY_NOTICES.md").is_file()
    notices = (root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "排除出 wheel" not in notices
    assert "F:\\" not in notices
    assert "D:\\" not in notices