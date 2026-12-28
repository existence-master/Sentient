"""Renaming the user rewrites SOUL.md (#552). A write that fails halfway must leave the user's file as it was."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sentient.app import SentientApp
from tests.conftest import FakeProvider


@pytest.mark.parametrize("broken", ["write_bytes", "exists"])
async def test_a_failed_rename_keeps_the_persona_and_the_settings(config, isolated_home, monkeypatch, broken):
    config.assistant.user_name = "Maya"
    app = SentientApp(config, llm=FakeProvider(), enable_background=False)
    app.workspace.root.mkdir(parents=True, exist_ok=True)
    app.workspace.write("soul", "You are Sentient, Maya's assistant.")
    real = getattr(Path, broken)

    def fail(self, *args, **kwargs):
        if self.name.startswith("SOUL.md"):
            if broken == "write_bytes":
                real(self, b"You are")  # the disk fills up halfway
            raise PermissionError("no")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, broken, fail)
    renamed = app.config.model_copy(deep=True)
    renamed.assistant.user_name = "Sam"
    app.save_config(renamed)
    monkeypatch.undo()
    assert app.config.assistant.user_name == "Sam"
    assert app.workspace.soul.read_text(encoding="utf-8") == "You are Sentient, Maya's assistant."
    assert [p.name for p in app.workspace.soul.parent.glob("*.part")] == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such file modes")
async def test_a_rename_keeps_who_may_read_the_persona(config, isolated_home):
    config.assistant.user_name = "Maya"
    app = SentientApp(config, llm=FakeProvider(), enable_background=False)
    app.workspace.root.mkdir(parents=True, exist_ok=True)
    app.workspace.write("soul", "You are Sentient, Maya's assistant.")
    app.workspace.soul.chmod(0o600)
    renamed = app.config.model_copy(deep=True)
    renamed.assistant.user_name = "Sam"
    app.save_config(renamed)
    assert "Sam's assistant" in app.workspace.soul.read_text(encoding="utf-8")
    assert app.workspace.soul.stat().st_mode & 0o777 == 0o600
