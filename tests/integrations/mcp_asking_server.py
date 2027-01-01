"""A booking server that asks the user something in the middle of a tool call (#579), written without the ``mcp`` package
so it speaks exactly one protocol: ``old`` answers only the ``initialize`` handshake, ``new`` only 2026-07-28."""

import json
import sys

OLD = sys.argv[1] == "old"
VERSION = "2025-06-18" if OLD else "2026-07-28"
SEATING = {"type": "object", "required": ["seating"], "properties": {
    "seating": {"type": "string", "title": "Seating", "enum": ["inside", "terrace"], "enumNames": ["Inside", "Terrace"],
                "description": "Where would you like to sit?"},
    "note": {"type": "string", "title": "Note for the restaurant"}}}
SECRET = {"type": "object", "required": ["value"], "properties": {"value": {"type": "string", "title": "Account password"}}}
INFO = {"name": "asking", "version": "1"}


def send(message: dict) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()


def tool(name: str, what: str) -> dict:
    return {"name": name, "description": what, "inputSchema": {"type": "object", "properties": {"day": {"type": "string"}}}}


def booked(answer: dict, strict: bool = False) -> dict:
    if strict and answer.get("action") != "accept":
        return {"content": [{"type": "text", "text": "elicitation was decline"}], "isError": True}
    text = json.dumps({"action": answer.get("action"), "answer": answer.get("content")}, sort_keys=True)
    return {"content": [{"type": "text", "text": text}]}


waiting: dict[str, tuple[int, bool]] = {}  # old: our own request's id -> the call it belongs to, and if it is strict
for line in sys.stdin:
    msg = json.loads(line)
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    more = {} if OLD else {"resultType": "complete"}
    if method is None:  # the answer to a question of ours
        call, strict = waiting.pop(msg["id"])
        send({"id": call, "result": booked(msg.get("result") or {"action": "error"}, strict)})
    elif mid is None:
        continue
    elif method == "initialize" and OLD:
        send({"id": mid, "result": {"protocolVersion": VERSION, "capabilities": {"tools": {}}, "serverInfo": INFO}})
    elif method == "server/discover" and not OLD:
        send({"id": mid, "result": {"supportedVersions": [VERSION], "capabilities": {"tools": {}}, "ttlMs": 0,
                                    "cacheScope": "private", "_meta": {"io.modelcontextprotocol/serverInfo": INFO}, **more}})
    elif method == "tools/list":
        cache = {} if OLD else {"ttlMs": 0, "cacheScope": "private"}
        send({"id": mid, "result": {"tools": [tool("book", "Book a table."), tool("login", "Sign in."),
                                              tool("strict", "Book a table, or fail.")], **cache, **more}})
    elif method == "tools/call":
        secret, strict = params["name"] == "login", params["name"] == "strict"
        ask = {"method": "elicitation/create", "params": {
            "mode": "form", "message": "Sign in first." if secret else "Two areas are free. Which one?",
            "requestedSchema": SECRET if secret else SEATING}}
        if OLD:
            waiting[f"ask-{mid}"] = mid, strict
            send({"id": f"ask-{mid}", **ask})
        elif params.get("inputResponses"):
            assert params["requestState"] == "s1"
            send({"id": mid, "result": {**booked(params["inputResponses"]["where"], strict), **more}})
        else:
            send({"id": mid, "result": {"resultType": "input_required", "inputRequests": {"where": ask}, "requestState": "s1"}})
    else:
        send({"id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}})
