"""Skill 随包安装与版本同步检查。"""

from __future__ import annotations

from pathlib import Path

import pytest

import tbci
from tbci import _skill_install


@pytest.fixture(autouse=True)
def _clear_opt_out(monkeypatch):
    monkeypatch.delenv("TBCI_NO_SKILL", raising=False)


def test_skill_source_contains_entry_and_references():
    src = Path(_skill_install.skill_source())
    assert (src / "SKILL.md").is_file()
    refs = src / "references"
    assert (refs / "models.md").is_file()
    assert (refs / "causal-empirical.md").is_file()
    assert (refs / "viz-export.md").is_file()
    assert (refs / "pitfalls.md").is_file()


def test_install_writes_skill_and_version_stamp(tmp_path):
    dest = _skill_install.install("9.9.9", dest_root=str(tmp_path))
    assert dest is not None
    dest_path = Path(dest)
    assert (dest_path / "SKILL.md").is_file()
    assert (dest_path / ".tbci-version").read_text(encoding="utf-8") == "9.9.9"
    assert (dest_path / "references" / "models.md").is_file()


def test_same_version_skips_without_overwriting_user_file(tmp_path):
    _skill_install.install("9.9.9", dest_root=str(tmp_path))
    marker = tmp_path / "tbci" / "user-note.md"
    marker.write_text("keep", encoding="utf-8")
    assert _skill_install.install("9.9.9", dest_root=str(tmp_path)) is None
    assert marker.read_text(encoding="utf-8") == "keep"


def test_version_change_updates_skill_and_preserves_user_file(tmp_path):
    _skill_install.install("1.0.0", dest_root=str(tmp_path))
    marker = tmp_path / "tbci" / "user-note.md"
    marker.write_text("keep", encoding="utf-8")
    dest = _skill_install.install("1.0.1", dest_root=str(tmp_path))
    assert dest is not None
    assert (Path(dest) / ".tbci-version").read_text(encoding="utf-8") == "1.0.1"
    assert marker.read_text(encoding="utf-8") == "keep"


def test_env_opt_out_and_force(tmp_path, monkeypatch):
    monkeypatch.setenv("TBCI_NO_SKILL", "1")
    assert _skill_install.install("2.0.0", dest_root=str(tmp_path)) is None
    monkeypatch.delenv("TBCI_NO_SKILL")
    first = _skill_install.install("2.0.0", dest_root=str(tmp_path))
    assert first is not None
    assert _skill_install.install("2.0.0", dest_root=str(tmp_path)) is None
    forced = _skill_install.install("2.0.0", dest_root=str(tmp_path), force=True)
    assert forced is not None


def test_skill_frontmatter_is_complete():
    import re

    text = (Path(_skill_install.skill_source()) / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "\nname: tbci\n" in text
    assert re.search(r"\nversion: \d+\.\d+\.\d+\n", text)