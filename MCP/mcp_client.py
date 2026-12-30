import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "MCP.mcp_server"],
        cwd=str(Path(__file__).resolve().parents[1]),
    )

    async with (
        stdio_client(server) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()

        tools = await session.list_tools()
        print("Tools:", [tool.name for tool in tools.tools])

        result = await session.call_tool(
            "search_guide",
            {"query": "چطور سفارش را لغو کنم؟"},
        )
        if result.isError:
            raise RuntimeError(result.content)

        for item in result.content:
            if item.type == "text":
                print(item.text)


if __name__ == "__main__":
    asyncio.run(main())
