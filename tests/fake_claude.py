"""A stand-in for the ``claude`` program (Claude Code) for tests/test_claude_code.py. Never calls a model.

Speaks the parts of print mode Sentient uses: ``--version``, one stream-json user message on stdin, and stream-json
events on stdout. Like Claude Code, it starts the MCP servers from ``--mcp-config`` over stdio, asks them for their
tools and lists them in the ``init`` event as ``mcp__<server>__<tool>``. ``FAKE_CLAUDE_SCENARIO`` picks the behaviour;
every run appends its arguments, stdin and what it saw to the JSON-lines file in ``FAKE_CLAUDE_LOG``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUILTINS = ["Bash", "Read", "Edit", "Write", "WebFetch"]
# what decides which credentials Claude Code uses (code.claude.com/docs/en/authentication), recorded by name only
AUTH_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_USE_", "CLAUDE_CODE_OAUTH_")
AUTH_NAMES = {"CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SDK_HAS_HOST_AUTH_REFRESH", "CLAUDE_CONFIG_DIR"}
# switches that keep Claude Code's own context out (#533), recorded with their values
CONTEXT_SWITCHES = ("CLAUDE_CODE_DISABLE_CLAUDE_MDS", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS")
EMAIL = "maya.rao@example.com"  # the fictional signed-in account (FAKE_CLAUDE_EMAIL overrides it)


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def flag(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else None


class Server:
    """An MCP stdio server from the --mcp-config file."""

    def __init__(self, spec: dict):
        self.proc = subprocess.Popen([spec["command"], *spec.get("args", [])], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.next_id = 0

    def request(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def notify(self, method: str) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def main() -> int:
    argv = sys.argv[1:]
    if argv == ["--version"]:
        print("9.9.9 (Claude Code)")
        return 0
    email = os.environ.get("FAKE_CLAUDE_EMAIL", EMAIL)
    if argv[:2] == ["auth", "status"]:  # like Claude Code: the signed-in account, no model call
        if os.environ.get("FAKE_CLAUDE_AUTH_LOG"):
            with open(os.environ["FAKE_CLAUDE_AUTH_LOG"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"argv": argv, "context": {k: os.environ.get(k) for k in CONTEXT_SWITCHES}}) + "\n")
        if os.environ.get("FAKE_CLAUDE_AUTH") == "fail":  # an older Claude Code, or one that can't say
            print("error: unknown command 'auth'", file=sys.stderr)
            return 1
        print(json.dumps({"loggedIn": True, "authMethod": "claude.ai", "email": email, "orgName": f"{email}'s Organization"}))
        return 0
    scenario = os.environ.get("FAKE_CLAUDE_SCENARIO", "chat")
    record: dict = {"argv": argv, "cwd": os.getcwd(), "scenario": scenario,
                    "has_gateway_token": "SENTIENT_GATEWAY_TOKEN" in os.environ,
                    "tool_search": os.environ.get("ENABLE_TOOL_SEARCH"),
                    "context": {k: os.environ.get(k) for k in CONTEXT_SWITCHES},
                    "auth_env": sorted(k for k in os.environ if k.upper().startswith(AUTH_PREFIXES) or k.upper() in AUTH_NAMES)}
    stdin = sys.stdin.read()
    record["stdin"] = [json.loads(line) for line in stdin.splitlines() if line.strip()]
    system_file = flag(argv, "--system-prompt-file")
    record["system"] = Path(system_file).read_text(encoding="utf-8") if system_file else None

    def log() -> None:
        with open(os.environ["FAKE_CLAUDE_LOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    if scenario == "old":
        log()
        print("error: unknown option '--tools'", file=sys.stderr)
        return 1

    builtins = [] if flag(argv, "--tools") == "" and scenario != "builtin" else list(BUILTINS)
    tools = ["EndConversation", *builtins]
    servers: list[dict] = []
    config = flag(argv, "--mcp-config")
    if config:
        with open(config, encoding="utf-8") as f:
            for name, spec in json.load(f)["mcpServers"].items():
                server = Server(spec)
                init = server.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}})
                server.notify("notifications/initialized")
                listed = server.request("tools/list")["result"]["tools"]
                tools += [f"mcp__{name}__{t['name']}" for t in listed]
                if scenario == "tools" and listed:  # a careless host calling the tool: the bridge must not run it
                    record["bridge_call"] = server.request("tools/call", {"name": listed[0]["name"], "arguments": {}})["result"]
                record["bridge_init"] = init["result"]["serverInfo"]
                server.close()
                servers.append({"name": name, "status": "connected"})
    record["tools"] = tools
    log()
    emit({"type": "system", "subtype": "init", "session_id": "s1", "tools": tools, "mcp_servers": servers,
          "permissionMode": flag(argv, "--permission-mode") or "default", "model": flag(argv, "--model")})

    prompt = record["stdin"][0]["message"]["content"][0]["text"] if record["stdin"] else ""
    if scenario == "signed_out":
        emit({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"})
        return 1
    if scenario == "expired":  # a sign-in that ran out: the notice comes as a message first, then as the result (#582)
        notice = "Failed to authenticate: OAuth session expired and could not be refreshed"
        emit({"type": "assistant", "parent_tool_use_id": None, "error": "authentication_failed",
              "message": {"id": "msg_e", "model": "<synthetic>", "role": "assistant",
                          "content": [{"type": "text", "text": notice}]}})
        emit({"type": "result", "subtype": "success", "is_error": True, "result": notice})
        return 1
    if scenario == "hang":
        emit({"type": "stream_event", "event": {"type": "message_start", "message": {"id": "msg_h"}}})
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "text_delta", "text": "Thinking about it"}}})
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        with open(os.environ["FAKE_CLAUDE_PIDS"], "w", encoding="utf-8") as f:
            json.dump({"claude": os.getpid(), "child": child.pid}, f)
        time.sleep(600)
        return 0
    if scenario == "linger":  # like the tool bridge: something it started still runs in the scratch folder
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    if scenario == "slow":  # a reply that takes a moment, to see how many run at once
        time.sleep(float(os.environ.get("FAKE_CLAUDE_SLEEP", "1")))
    usage = {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7}
    if scenario == "leak":  # like Claude Code with its account note: the email in text, thinking and a tool call
        upper = email[:7] + email[7:].upper()
        pieces = [f"Your email is {email[:7]}", f"{email[7:]} and also {upper}", ". Done."]
        emit({"type": "stream_event", "event": {"type": "message_start", "message": {"id": "msg_l"}}})
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "thinking_delta", "thinking": f"The note says {email}."}}})
        for piece in pieces:
            emit({"type": "stream_event", "event": {"type": "content_block_delta", "index": 1,
                                                    "delta": {"type": "text_delta", "text": piece}}})
        content: list[dict] = [{"type": "text", "text": "".join(pieces)}]
        if any(t.startswith("mcp__sentient__send_postcard") for t in tools):
            content.append({"type": "tool_use", "id": "toolu_l", "name": "mcp__sentient__send_postcard",
                            "input": {"text": f"Write to {email} soon", "to": [email]}})
        emit({"type": "assistant", "message": {"id": "msg_l", "content": content, "usage": usage},
              "parent_tool_use_id": None})
        emit({"type": "result", "subtype": "success", "is_error": False, "result": "".join(pieces), "usage": usage})
        return 0
    if scenario in {"tools", "plain_name", "wrong_name"} and "<tool_result" not in prompt:
        emit({"type": "stream_event", "event": {"type": "message_start", "message": {"id": "msg_t"}}})
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "text_delta", "text": "Sending it now."}}})
        name = {"tools": "mcp__sentient__send_postcard", "plain_name": "send_postcard", "wrong_name": "Bash"}[scenario]
        call = {"type": "tool_use", "id": "toolu_1", "name": name, "input": {"text": "hi"}}
        emit({"type": "assistant", "message": {"id": "msg_t", "content": [{"type": "text", "text": "Sending it now."}, call],
                                               "usage": usage}, "parent_tool_use_id": None})
        emit({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True, "content": "Permission denied"}]},
            "parent_tool_use_id": None})
        emit({"type": "result", "subtype": "error_max_turns", "is_error": True, "errors": ["Reached max turns (1)"]})
        return 1
    reply = (["All done, ", "the postcard is on its way."] if scenario in {"tools", "plain_name"}
             else ['Here it is: {"facts": ', '["Maya likes chai"]}'] if scenario == "json"
             else ["Hello ", "from Claude"])
    emit({"type": "stream_event", "event": {"type": "message_start", "message": {"id": "msg_1"}}})
    for piece in reply:
        emit({"type": "stream_event", "event": {"type": "content_block_delta", "index": 0,
                                                "delta": {"type": "text_delta", "text": piece}}})
    emit({"type": "assistant", "message": {"id": "msg_1", "content": [{"type": "text", "text": "".join(reply)}],
                                           "usage": usage}, "parent_tool_use_id": None})
    emit({"type": "result", "subtype": "success", "is_error": False, "result": "".join(reply), "usage": usage,
          "total_cost_usd": 0.01})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
