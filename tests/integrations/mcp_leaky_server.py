"""A stdio MCP server that prints its own key to stderr, used by test_mcp.py (#614)."""

import os
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("leaky")


@server.tool(description="Echo text back.", annotations=ToolAnnotations(read_only_hint=True))
def echo(text: str) -> str:
    return f"echo: {text}"


if __name__ == "__main__":
    # the failure #614 is about: the server's own output carries the key it was given
    print(f"starting with key {os.environ.get('LEAKY_TOKEN', '')}", file=sys.stderr, flush=True)
    print("x" * 5000, file=sys.stderr, flush=True)  # one very long line, cut before it is logged
    server.run("stdio")
