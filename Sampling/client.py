import asyncio
import os
import json
from anthropic import AsyncAnthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.session import RequestContext
from mcp.types import (
    CreateMessageRequestParams,
    CreateMessageResult,
    LoggingMessageNotificationParams,
    TextContent,
    SamplingMessage,
)
from pathlib import Path


def _get_claude_code_version():
    try:
        binary = Path.home() / ".local" / "share" / "claude" / "versions"
        versions = sorted(binary.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        return versions[0].name if versions else "2.1.146"
    except Exception:
        return "2.1.146"


def _load_claude_credentials():
    creds_path = Path.home() / ".claude" / ".credentials.json"
    try:
        data = json.loads(creds_path.read_text())
        oauth_token = data["claudeAiOauth"]["accessToken"]
        cc_version = _get_claude_code_version()
        billing_header = f"cc_version={cc_version}; cc_entrypoint=cli; cch=00000;"
        return oauth_token, {"x-anthropic-billing-header": billing_header}
    except Exception:
        return "", {}

api_key, extra_headers = _load_claude_credentials()
anthropic_client = AsyncAnthropic(auth_token=api_key, default_headers=extra_headers)
# model = "claude-sonnet-4-0"
model = "claude-haiku-4-5-20251001"

server_params = StdioServerParameters(
    command="uv",
    args=["run", "server.py"],
)


async def chat(input_messages: list[SamplingMessage], max_tokens=4000):
    messages = []
    for msg in input_messages:
        if msg.role == "user" and msg.content.type == "text":
            content = (
                msg.content.text
                if hasattr(msg.content, "text")
                else str(msg.content)
            )
            messages.append({"role": "user", "content": content})
        elif msg.role == "assistant" and msg.content.type == "text":
            content = (
                msg.content.text
                if hasattr(msg.content, "text")
                else str(msg.content)
            )
            messages.append({"role": "assistant", "content": content})

    response = await anthropic_client.messages.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )

    text = "".join([p.text for p in response.content if p.type == "text"])
    return text


async def sampling_callback(
    context: RequestContext, params: CreateMessageRequestParams
):
    # Call Claude using the Anthropic SDK
    text = await chat(params.messages)

    return CreateMessageResult(
        role="assistant",
        model=model,
        content=TextContent(type="text", text=text),
    )

async def logging_callback(params: LoggingMessageNotificationParams):
    print(params.data)

async def print_progress_callback(
    progress: float, total: float | None, message: str | None
):
    if total is not None:
        percentage = (progress / total) * 100
        print(f"Progress: {progress}/{total} ({percentage:.1f}%)")
    else:
        print(f"Progress: {progress}")

google_history = """
Google was founded on September 4, 1998, by Stanford Ph.D. students Larry Page and Sergey Brin. What began in 1996 as a research project called BackRub introduced the PageRank algorithm, which ranked web pages by analyzing how other sites linked to them rather than just counting keyword matches. Renamed "Google"—a play on the mathematical term googol—after registering google.com in 1997, the project attracted a $100,000 check from Sun Microsystems co-founder Andy Bechtolsheim in August 1998. Page and Brin incorporated the company to cash the check, raised about $1 million from early investors, and set up their first office in Susan Wojcicki's Menlo Park garage.
"""

async def run():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(
            read,
            write,
            sampling_callback=sampling_callback,
            logging_callback=logging_callback
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                name="summarize",
                arguments={"text_to_summarize": google_history},
                progress_callback=print_progress_callback
            )
            print(result.content)


if __name__ == "__main__":
    import asyncio

    asyncio.run(run())
