"""The speech pack: only the exact file is used, a download can stop and go on, and removing it leaves nothing (#605)."""

import asyncio
import hashlib
import json
import threading

import httpx
import pytest

from sentient.speech import files, models, pack
from sentient.speech.errors import SpeechCancelled, SpeechError
from sentient.speech.pack import SpeechPack
from tests.speech.conftest import Release, good_entries, info_for, make_zip


async def finish(p: SpeechPack) -> dict:
    p.start_download()
    await asyncio.wait({p._job})
    return p.status()


async def test_download_check_unpack_and_remove(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    Release(router, info, data)
    events: list[dict] = []
    p = SpeechPack(info, root=tmp_path / "speech", on_change=events.append)
    assert p.status() == {"state": "absent", "version": "3.1.0", "size": len(data), "unpacked": info.unpacked,
                          "downloaded": 0, "update": False}
    with pytest.raises(SpeechError, match="needs the speech pack"):
        p.argv()
    status = await finish(p)
    assert status["state"] == "installed" and "error" not in status and status["disk"] > 0
    assert p.argv() == [str(tmp_path / "speech" / info.folder / pack.PROGRAM)]
    assert p.has_whisper("base") and not p.has_whisper("small")
    assert events[0]["state"] == "downloading" and events[-1]["state"] == "installed"
    assert not list((tmp_path / "speech" / "download").iterdir())
    stopped = []

    async def before():
        stopped.append(p.installed)  # no request may start the program again while it goes

    p.before_remove = before
    assert (await p.remove())["state"] == "absent"
    assert stopped == [False] and not (tmp_path / "speech").exists()


async def test_nothing_is_downloaded_until_asked(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    release = Release(router, info, data)
    p = SpeechPack(info, root=tmp_path / "speech")
    p.clean_up()
    p.status()
    assert release.ranges == [] and not router.calls


@pytest.mark.parametrize("change", ["one byte", "longer", "another pack"])
async def test_a_tampered_pack_is_refused_and_thrown_away(router, tmp_path, change):
    data = make_zip(good_entries())
    info = info_for(data)
    bad = {"one byte": data[:500] + bytes([data[500] ^ 1]) + data[501:], "longer": data + b"x" * 3000,
           "another pack": make_zip({**good_entries(), pack.PROGRAM: b"evil" * 5000})}[change]
    if change == "another pack":
        bad = bad[: len(data)].ljust(len(data), b"\0")
    Release(router, info, bad)
    p = SpeechPack(info, root=tmp_path / "speech")
    status = await finish(p)
    assert status["state"] == "absent" and "thrown away" in status["error"] and status["downloaded"] == 0
    assert not [f for f in (tmp_path / "speech").rglob("*") if f.is_file()]


async def test_a_cancelled_download_continues_where_it_stopped(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    release = Release(router, info, data)
    p = SpeechPack(info, root=tmp_path / "speech")
    far_enough = asyncio.Event()
    real = p._progress
    p._progress = lambda done, total: (real(done, total), far_enough.set() if done >= 3000 else None)
    p.start_download()
    await far_enough.wait()
    status = await p.cancel()
    assert status["state"] == "absent" and 3000 <= status["downloaded"] < len(data) and "error" not in status
    kept = status["downloaded"]
    # also after a restart of Sentient: another object, the same folder
    again = SpeechPack(info, root=tmp_path / "speech")
    again.clean_up()
    assert (await finish(again))["state"] == "installed"
    assert release.ranges == [None, f"bytes={kept}-"]


async def test_a_dropped_connection_goes_on_by_itself_and_a_dead_one_says_so(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    release = Release(router, info, data)
    release.cut = [2000, 2000]
    p = SpeechPack(info, root=tmp_path / "speech")
    assert (await finish(p))["state"] == "installed"
    assert release.ranges == [None, "bytes=2000-", "bytes=4000-"]
    await p.remove()
    release.cut = [2000, *[0] * 20]
    status = await finish(p)
    assert status["state"] == "absent" and "connection was lost" in status["error"] and status["downloaded"] == 2000


async def test_a_server_that_cannot_continue_starts_over(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    release = Release(router, info, data)
    release.ignore_range, release.cut = True, [2000]
    assert (await finish(SpeechPack(info, root=tmp_path / "speech")))["state"] == "installed"


@pytest.mark.parametrize("where", [
    "http://release-assets.githubusercontent.com/file", "https://evil.example/file",
    "https://githubusercontent.com.evil.example/file", "https://evilgithubusercontent.com/file",
    "https://github.com@evil.example/file", "https://github.com:8443/file",
])
async def test_a_redirect_elsewhere_is_not_followed(router, tmp_path, where):
    data = make_zip(good_entries())
    info = info_for(data)
    Release(router, info, data).where = where
    other = router.get(where).mock(return_value=httpx.Response(200, content=data))
    status = await finish(SpeechPack(info, root=tmp_path / "speech"))
    assert "doesn't trust" in status["error"] and not other.called


async def test_a_version_that_is_not_published_yet(router, tmp_path):
    info = info_for(b"x" * 100)
    router.get(info.url).mock(return_value=httpx.Response(404))
    assert "may not be published yet" in (await finish(SpeechPack(info, root=tmp_path / "speech")))["error"]


async def test_too_little_room_is_said_before_downloading(router, tmp_path, monkeypatch):
    info = info_for(b"x" * 100)
    monkeypatch.setattr(files.shutil, "disk_usage", lambda _p: type("U", (), {"free": 5_000_000}))
    assert "enough free space" in (await finish(SpeechPack(info, root=tmp_path / "speech")))["error"]
    assert not router.calls


# ---------------------------------------------------------------------------- unpacking
@pytest.mark.parametrize("name", [
    "../outside.txt", "a/../../outside.txt", "/outside.txt", "C:/outside.txt", "..\\outside.txt", "a\\b.txt", "a//b",
    "./a", "con", "lib/NUL.txt", "trailing.", "a:stream", "bad\x01name",
])
async def test_an_archive_that_escapes_its_folder_is_refused(router, tmp_path, name):
    data = make_zip({**good_entries(), name: b"evil"})
    info = info_for(data)
    Release(router, info, data)
    status = await finish(SpeechPack(info, root=tmp_path / "home" / "speech"))
    assert status["state"] == "absent" and "wasn't unpacked" in status["error"]
    assert not [f for f in tmp_path.rglob("*") if f.name.startswith("outside") or f.name == pack.PROGRAM]


def test_links_doubles_and_bombs_are_refused(tmp_path):
    archive = tmp_path / "a.zip"
    for case, (entries, links, limit, says) in {
        "link": ({"a": b"1"}, {"b": "/etc/passwd"}, 100, "a link"),
        "double": ({"Lib/a": b"1", "lib/A": b"2"}, {}, 100, "twice"),
        "bomb": ({"a": b"0" * 5000}, {}, 4999, "larger"),
    }.items():
        archive.write_bytes(make_zip(entries, links))
        with pytest.raises(SpeechError, match=says):
            files.unpack(archive, tmp_path / case, limit=limit)
        assert not (tmp_path / case).exists()
    archive.write_bytes(b"not a zip")
    with pytest.raises(SpeechError, match="damaged"):
        files.unpack(archive, tmp_path / "x", limit=10)


# ---------------------------------------------------------------------------- updates
async def test_an_update_drops_the_old_pack_and_offers_the_matching_one(router, tmp_path):
    root = tmp_path / "speech"
    old_data = make_zip(good_entries())
    old = info_for(old_data)
    Release(router, old, old_data)
    assert (await finish(SpeechPack(old, root=root)))["state"] == "installed"
    kept = root / "models" / "kokoro" / "voices.bin"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"voice")
    (root / "download" / "0123456789ab.part").write_bytes(b"half of an older pack")
    (root / ".new-1234").mkdir()  # an install the power cut short

    new_data = make_zip({**good_entries(), "new": b"1"})
    new = info_for(new_data, "3.2.0")
    p = SpeechPack(new, root=root)
    assert not p.installed  # never the old program, also before the clean-up
    p.clean_up()
    status = p.status()
    assert status["state"] == "absent" and status["update"] is True and status["version"] == "3.2.0"
    assert sorted(x.name for x in root.iterdir()) == ["download", "models", "replaced"]
    assert kept.exists() and not list((root / "download").iterdir())
    p.clean_up()
    assert p.status()["update"] is True  # still offered after the next start
    Release(router, new, new_data)
    status = await finish(p)
    assert status["state"] == "installed" and status["update"] is False


async def test_a_half_removed_pack_does_not_count_as_installed(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    Release(router, info, data)
    p = SpeechPack(info, root=tmp_path / "speech")
    await finish(p)
    (p.folder / pack.PROGRAM).unlink()
    assert p.status()["state"] == "absent"
    assert (await finish(p))["state"] == "installed"  # downloading again repairs it


# ---------------------------------------------------------------------------- what the build puts in
def test_the_manifest_only_names_this_versions_release(tmp_path, monkeypatch):
    info = info_for(b"x")
    raw = {k: getattr(info, k) for k in info.__dataclass_fields__}
    monkeypatch.setattr(pack, "MANIFEST", tmp_path / "pack.json")
    assert pack.shipped_pack() is None
    pack.MANIFEST.write_text(json.dumps(raw), encoding="utf-8")
    assert pack.shipped_pack() == info
    assert info.url == "https://github.com/existence-master/Sentient/releases/download/v3.1.0/Sentient-Speech-3.1.0-windows-x64.zip"
    for bad in ({"file": "../../../other/repo/x.zip"}, {"tag": "v1/../../x"}, {"sha256": "0"}, {"version": "../x"}, {"size": 0}):
        pack.MANIFEST.write_text(json.dumps({**raw, **bad}), encoding="utf-8")
        assert pack.shipped_pack() is None


def test_a_build_without_a_pack_says_why():
    p = SpeechPack(None)
    assert p.status() == {"state": "unavailable", "reason": pack.NOT_IN_THIS_BUILD}
    with pytest.raises(SpeechError):
        p.start_download()


def test_every_model_is_pinned():
    every = [f for n in models.whisper_names() for f in models.whisper_files(n)]
    every += [f for v in ("int8", "fp16", "fp32") for f in models.kokoro_files(v)]
    for f in every:
        assert len(f.sha256) == 64 and int(f.sha256, 16) and f.size > 0
        assert files._allowed(f.url, pack.MODEL_HOSTS) and "/main/" not in f.url


def model_file(name: str, data: bytes, size: int | None = None) -> models.ModelFile:
    return models.ModelFile(name=name, url=f"https://huggingface.co/m/{name}", size=size or len(data),
                            sha256=hashlib.sha256(data).hexdigest())


async def test_removing_the_pack_stops_a_model_download_first(router, tmp_path):
    data = make_zip(good_entries())
    p = SpeechPack(info_for(data), root=tmp_path / "speech")
    begun = asyncio.Event()

    async def slow():
        yield b"half"
        begun.set()
        await asyncio.sleep(30)

    router.get("https://huggingface.co/m/big.bin").mock(return_value=httpx.Response(200, content=slow()))
    job = asyncio.create_task(p.get_models([model_file("big.bin", b"x" * 100)], p.kokoro_folder, lambda *_: None))
    await begun.wait()
    assert (await p.remove())["state"] == "absent" and not p.root.exists()
    with pytest.raises(SpeechCancelled):
        await job
    assert not p.root.exists()


async def test_two_models_with_the_same_file_do_not_share_a_download(router, tmp_path):
    p = SpeechPack(info_for(make_zip(good_entries())), root=tmp_path / "speech")
    data = bytes(range(256)) * 20
    file = model_file("tokenizer.json", data)
    parts = set()

    async def slowly():
        for i in range(0, len(data), 512):
            parts.update(x.name for x in (p.root / "download").glob("*.part"))
            await asyncio.sleep(0.01)
            yield data[i : i + 512]

    router.get(file.url).mock(side_effect=lambda _r: httpx.Response(200, content=slowly()))
    folders = [p.whisper_folder("small"), p.whisper_folder("tiny")]
    await asyncio.gather(*(p.get_models([file], f, lambda *_: None) for f in folders))
    assert [(f / file.name).read_bytes() for f in folders] == [data, data] and len(parts) == 2


async def test_removing_while_a_download_is_being_stopped_waits_for_it(router, tmp_path):
    data = make_zip(good_entries())
    info = info_for(data)
    Release(router, info, data)
    p = SpeechPack(info, root=tmp_path / "speech")
    states, unpacking, go_on = [], threading.Event(), threading.Event()
    p.on_change = lambda status: states.append(status["state"])

    def slow(_info):
        unpacking.set()
        go_on.wait(10)
        raise SpeechCancelled("Stopped.")

    p._put_in_place = slow
    p.start_download()
    await asyncio.to_thread(unpacking.wait, 10)
    cancelled = asyncio.create_task(p.cancel())
    await asyncio.sleep(0)
    removed = asyncio.create_task(p.remove())
    await asyncio.sleep(0.1)
    assert p._stage == "installing" and not removed.done()  # it can't delete the folder under a download
    go_on.set()
    assert (await removed)["state"] == "absent" and not p.root.exists()
    await cancelled


async def test_what_could_not_be_deleted_can_be_deleted_later(router, tmp_path, monkeypatch):
    data = make_zip(good_entries())
    info = info_for(data)
    Release(router, info, data)
    p = SpeechPack(info, root=tmp_path / "speech")
    assert (await finish(p))["state"] == "installed"
    voice = p.kokoro_folder / "voice.onnx"
    voice.parent.mkdir(parents=True)
    voice.write_bytes(b"x" * 5000)
    real = files.delete_tree

    def one_is_locked(path):
        real(p.folder)
        return False

    monkeypatch.setattr(files, "delete_tree", one_is_locked)
    status = await p.remove()
    assert status["state"] == "absent" and "still in use" in status["error"] and status["disk"] == 5000
    monkeypatch.setattr(files, "delete_tree", real)
    p = SpeechPack(info, root=tmp_path / "speech")  # Sentient was restarted
    p.clean_up()
    assert p.status()["disk"] == 5000
    status = await p.remove()
    assert "disk" not in status and not p.root.exists()


async def test_a_stopped_download_is_not_counted_as_something_left_behind(tmp_path):
    p = SpeechPack(info_for(make_zip(good_entries())), root=tmp_path / "speech")
    p._part.parent.mkdir(parents=True)
    p._part.write_bytes(b"x" * 100)
    status = p.status()
    assert status["downloaded"] == 100 and "disk" not in status


async def test_a_partly_downloaded_model_needs_only_the_rest_of_the_room(router, tmp_path, monkeypatch):
    data = b"m" * 100_000
    file = model_file("big.bin", data)
    p = SpeechPack(info_for(make_zip(good_entries())), root=tmp_path / "speech")
    router.get(file.url).mock(side_effect=[
        httpx.Response(200, content=_cut(data[:90_000])),
        httpx.Response(206, headers={"content-range": f"bytes 90000-99999/{len(data)}"}, content=data[90_000:]),
    ])
    monkeypatch.setattr(files, "TRIES", 1)
    with pytest.raises(SpeechError, match="connection was lost"):
        await p.get_models([file], p.kokoro_folder, lambda *_: None)
    monkeypatch.setattr(files, "need_space", lambda _folder, needed: asked.append(needed))
    asked: list[int] = []
    await p.get_models([file], p.kokoro_folder, lambda *_: None)
    assert asked == [10_000] and (p.kokoro_folder / "big.bin").read_bytes() == data


async def _cut(data: bytes):
    yield data
    raise httpx.ReadError("connection reset")
