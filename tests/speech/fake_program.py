"""Stands in for the speech program: speaks the real protocol, needs no model. Run as a script by the tests."""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # started without PYTHONPATH, like the real one

from sentient.speech.protocol import read_frame, write_frame

out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr
log = open(sys.argv[1], "a", encoding="utf-8")  # noqa: SIM115
log.write(json.dumps({"start": os.getpid(), "env": dict(os.environ)}) + "\n")
log.flush()
while (frame := read_frame(sys.stdin.buffer)) is not None:
    req, body = frame
    if req["op"] == "hello":
        time.sleep(float(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else:
        log.write(json.dumps({**req, "bytes": len(body)}) + "\n")
        log.flush()
    answer, sound = {}, b""
    if req["op"] == "hear":
        if body.startswith(b"CR"):
            os._exit(3)
        if body.startswith(b"HA"):
            time.sleep(60)
        if body.startswith(b"NO"):
            out.write(b"a library printed this to the wrong place\n")
            out.flush()
            continue
        if body.startswith(b"BA"):
            write_frame(out, {"id": req["id"], "ok": False, "error": "bad container", "module": "av", "kind": "X"})
            continue
        answer = {"text": f"heard {len(body)} bytes"}
    elif req["op"] == "speak":
        answer, sound = {"rate": 24000}, b"\x01\x00" * 480
    write_frame(out, {**answer, "id": req["id"], "ok": True, "loaded": [req.get("model")]}, sound)
log.write(json.dumps({"end": os.getpid()}) + "\n")
