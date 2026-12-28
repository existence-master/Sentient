"""User-facing task notes must stay plain without leaking tool or function names (#583)."""

from __future__ import annotations

import asyncio
import logging
import re

import pytest

from sentient.llm.events import ToolCallEvent, ToolResultEvent
from sentient.tasks import ask, executor, limits, service, stuck

_TOOL_NAME_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


def _assert_plain_note(text: str, *, forbidden: tuple[str, ...] = ()) -> None:
    assert text.strip()
    assert not _TOOL_NAME_RE.search(text), f"unexpected tool/function name in note: {text!r}"
    for name in forbidden:
        assert name not in text, f"raw tool name {name!r} leaked into note: {text!r}"


def test_missing_tools_note_hides_tool_names_and_keeps_detail(monkeypatch, caplog):
    recorded: list[dict] = []

    async def fake_progress(task_id: str, run_id: str, message: dict) -> None:
        recorded.append(message)

    class _StopAfterNote(RuntimeError):
        pass

    class _FakeAgent:
        def tool_context(self, *args, **kwargs):
            raise _StopAfterNote()

    class _FakeRegistry:
        def get(self, name: str):
            return None

        def plugins(self):
            return []

    class _FakeTasks:
        stuck_after_minutes = 5
        stuck_after_repeated_errors = 3
        max_tool_rounds = 5
        run_timeout_minutes = 5
        max_tokens_per_run = 0
        max_cost_per_run_usd = 0.0

    class _FakeConfig:
        tasks = _FakeTasks()

    class _FakeApp:
        registry = _FakeRegistry()
        config = _FakeConfig()
        agent = _FakeAgent()

    class _FakeSvc:
        app = _FakeApp()
        progress = staticmethod(fake_progress)

        def holding(self, run_id: str) -> bool:
            return False

        async def heartbeat(self, task_id: str, run_id: str) -> None:
            return None

    monkeypatch.setattr(
        executor, "select_tools", lambda registry, requested: ([], {}, ["user_model_reply", "fake_tool"])
    )

    with caplog.at_level(logging.WARNING, logger="sentient.tasks.executor"), pytest.raises(_StopAfterNote):
        asyncio.run(
            executor.execute_single(
                _FakeSvc(),
                {"id": "task-1", "plan": [{"tool": "user_model_reply"}]},
                {"id": "run-1", "plan": [{"tool": "user_model_reply"}]},
            )
        )

    info_events = [m for m in recorded if m.get("type") == "info"]
    assert info_events, "expected an info event when plan tools are unavailable"
    event = info_events[0]
    _assert_plain_note(event["content"], forbidden=("user_model_reply", "fake_tool"))
    assert "user_model_reply" in event["detail"]
    assert "fake_tool" in event["detail"]
    assert "The plan mentions tools that are not available: user_model_reply, fake_tool." in caplog.text


def test_stuck_notes_never_leak_unknown_tool_names():
    class _EmptyRegistry:
        def get(self, name: str):
            return None

        def plugins(self):
            return []

    watch = stuck.Watch(_EmptyRegistry(), stall_s=300, error_limit=2)
    watch.see(ToolCallEvent(call_id="c1", name="user_model_reply", arguments={}))
    watch.stalled()
    _assert_plain_note(watch.reason or "", forbidden=("user_model_reply",))
    _assert_plain_note(stuck.question(watch.reason or ""), forbidden=("user_model_reply",))
    _assert_plain_note(stuck.notice("Morning check", watch.reason or ""), forbidden=("user_model_reply",))

    watch2 = stuck.Watch(_EmptyRegistry(), stall_s=300, error_limit=2)
    for idx in range(2):
        watch2.see(
            ToolResultEvent(call_id=f"c{idx}", name="browser_secret_op", result={"error": "timed out"}, is_error=True)
        )
    _assert_plain_note(watch2.reason or "", forbidden=("browser_secret_op",))
    _assert_plain_note(stuck.question(watch2.reason or ""), forbidden=("browser_secret_op",))
    _assert_plain_note(stuck.notice("Morning check", watch2.reason or ""), forbidden=("browser_secret_op",))

    watch3 = stuck.Watch(_EmptyRegistry(), stall_s=300, error_limit=2)
    for idx in range(2):
        watch3.see(
            ToolResultEvent(
                call_id=f"u{idx}",
                name="browser_secret_op",
                result={"error": "unknown tool browser_secret_op"},
                is_error=True,
            )
        )
    _assert_plain_note(watch3.reason or "", forbidden=("browser_secret_op",))
    _assert_plain_note(stuck.question(watch3.reason or ""), forbidden=("browser_secret_op",))
    _assert_plain_note(stuck.notice("Morning check", watch3.reason or ""), forbidden=("browser_secret_op",))


def test_other_waiting_task_notes_contain_no_tool_names():
    notes = [
        executor.MISSING_TOOLS_NOTE,
        ask.WAITING_NOTE,
        ask.DECLINED_STOP,
        ask.EXPIRED_STOP,
        ask.EXPIRED_LATE,
        service.WAITING_CONFLICT,
        service.STALE_ANSWER,
        service.PROVIDER_DOWN,
        service.STOPPED_NOTE,
    ]
    state = {
        "base": {"steps": 10, "seconds": 300, "tokens": 1000, "cost_usd": 1.0},
        "max": {"steps": 10, "seconds": 300, "tokens": 1000, "cost_usd": 1.0},
        "used": {"steps": 10, "seconds": 300, "tokens": 1000, "cost_usd": 1.0},
    }
    for kind in limits.KINDS:
        notes.append(limits.question(state, kind))
        notes.append(limits.stop_message(state, kind))
    for note in notes:
        _assert_plain_note(note)


def test_a_repeated_error_that_names_another_tool_stays_plain():
    class _Registry:
        def get(self, name: str):
            return object() if name == "folder_search" else None

        def plugins(self):
            return []

    watch = object.__new__(stuck.Watch)
    watch.registry = _Registry()
    watch.last_error = ("folder_read", "No such file. Use folder_search to find it.")
    _assert_plain_note(watch._errors_reason(), forbidden=("folder_search", "folder_read"))
    watch.last_error = ("folder_read", "The disk is full.")
    assert watch._errors_reason().endswith("with the same error: The disk is full")
