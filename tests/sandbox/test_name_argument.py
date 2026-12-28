"""A tool with an argument called ``name`` (files, skills, Drive, Trello) works from a script like any other."""

from __future__ import annotations

from sentient.app import SentientApp
from tests.conftest import FakeProvider


async def test_a_script_writes_and_reads_a_file_by_name(config, isolated_home):
    config.sandbox.backend = "process"  # no Docker image to download
    app = SentientApp(config, llm=FakeProvider(), enable_background=False)
    await app.start()
    try:
        res = await app.sandbox.run(
            "from sentient_tools import call_tool\n"
            "tools.file_write(name='notes.txt', content='milk and rice')\n"
            "result([tools.file_read(name='notes.txt'), call_tool('file_read', name='notes.txt')])\n"
        )
    finally:
        await app.stop()
    assert res["ok"], res
    assert all("milk and rice" in str(r) for r in res["result"])
