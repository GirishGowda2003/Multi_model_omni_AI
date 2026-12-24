from mcp.server.fastmcp import FastMCP

mcp = FastMCP("test-server")


@mcp.tool()
def shout(text: str) -> str:
    """Return the text upper-cased."""
    return text.upper()


if __name__ == "__main__":
    mcp.run(transport="stdio")
