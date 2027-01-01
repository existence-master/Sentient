"""A stdio MCP server with a page for its results (MCP Apps), used by test_mcp_apps.py."""

from mcp.server.apps import Apps, ResourceCsp, client_supports_apps
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import ToolAnnotations

PAGE = "<!doctype html><title>Trains</title><p id=t>Trains</p>"
LOOK = ToolAnnotations(read_only_hint=True)
apps = Apps()


@apps.tool(resource_uri="ui://trains/board.html", description="The next trains", annotations=LOOK)
def next_trains(ctx: Context, station: str) -> str:
    return f"{station}: 10:05" if client_supports_apps(ctx) else "no apps here"


@apps.tool(resource_uri="ui://trains/board.html", visibility=["app"], description="One train", annotations=LOOK)
def one_train(number: int) -> dict[str, int]:
    return {"number": number, "platform": 4}


@apps.tool(resource_uri="ui://trains/board.html", description="Book a seat")
def book(number: int) -> str:
    return "booked"


@apps.tool(resource_uri="ui://trains/board.html", visibility=["model"], description="For the model only", annotations=LOOK)
def model_only() -> str:
    return "ok"


apps.add_html_resource("ui://trains/board.html", PAGE, csp=ResourceCsp(
    connect_domains=["https://api.trains.example", "http://127.0.0.1:7777", "https://192.168.1.1", "https://nas.local", "*"],
    resource_domains=["https://*.cdn.example", "https://a.example; script-src *"],
))
server = MCPServer("trains", extensions=[apps])

if __name__ == "__main__":
    server.run("stdio")
