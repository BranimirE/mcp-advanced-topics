from mcp.server.fastmcp import FastMCP, Context
from mcp.types import SamplingMessage, TextContent
import asyncio

mcp = FastMCP(name="Demo Server")


@mcp.tool()
async def summarize(text_to_summarize: str, ctx: Context):
    prompt = f"""
        Please summarize the following text:
        {text_to_summarize}
    """

    await ctx.info("About to summarize...")
    await ctx.report_progress(1, 10)
    result = await ctx.session.create_message(
        messages=[
            SamplingMessage(
                role="user", content=TextContent(type="text", text=prompt)
            )
        ],
        max_tokens=4000,
        system_prompt="You are a helpful research assistant.",
    )

    await ctx.info("Parsing response...")
    await ctx.report_progress(7, 10)

    await asyncio.sleep(2)

    await ctx.info("Summarize completed...")
    await ctx.report_progress(10, 10)

    if result.content.type == "text":
        return result.content.text
    else:
        raise ValueError("Sampling failed")


if __name__ == "__main__":
    mcp.run(transport="stdio")
