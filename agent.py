import asyncio
import os
import uuid

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_gigachat import GigaChat, GigaChatEmbeddings
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.store.memory import InMemoryStore
from langgraph_bigtool import create_agent

load_dotenv()

llm = GigaChat(
    model="GigaChat-2-Max",
    verify_ssl_certs=False,
    profanity_check=False,
    timeout=600,
)

embeddings = GigaChatEmbeddings(
    verify_ssl_certs=False,
    model="EmbeddingsGigaR"
)

servers_config = {
    "hf-mcp-server": {
      "url": "https://huggingface.co/mcp",
      "headers": {
        "Authorization": f"Bearer {os.environ.get('HF_TOKEN')}"
      },
      "transport": "streamable_http",
    }
}

client = MultiServerMCPClient(servers_config)


@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"


async def get_server_tools():
    server_tools = await client.get_tools()
    return server_tools


async def main():
    server_tools = await get_server_tools()
    tools = server_tools + [think_tool]
    tool_registry = {
        str(uuid.uuid4()): tool
        for tool in tools
    }

    def get_inmem_store():
        store = InMemoryStore(
            index={
                "embed": embeddings,
                "dims": 1536,
                "fields": ["description"],
            }
        )

        for tool_id, tool in tool_registry.items():
            store.put(
                ("tools",),
                tool_id,
                {
                    "description": f"{tool.name}: {tool.description}",
                    "name": tool.name
                },
            )
        return store

    ALWAYS_AVAILABLE_TOOLS = []
    for tool_id, tool in tool_registry.items():
        if tool.name == "think_tool":
            ALWAYS_AVAILABLE_TOOLS.append({tool_id: tool})

    def retrieve_tools(
        query: str,
        exclude_tools: list[str] = [],
        # store: Annotated[BaseStore, InjectedStore] = None,
    ) -> list[str]:
        """Retrieve a tool to use, given a search query."""
        store = get_inmem_store()
        for tool_dict in ALWAYS_AVAILABLE_TOOLS:
            store.delete(("tools",), list(tool_dict.keys())[0])

        results = store.search(("tools",), query=query, limit=5)
        tool_ids = [result.key for result in results]

        always_available_tool_ids = [
            tool_id for tool_dict in ALWAYS_AVAILABLE_TOOLS
            for tool_id in tool_dict.keys()
            if tool_registry[tool_id].name not in exclude_tools
        ]

        combined_tools = tool_ids + always_available_tool_ids
        return combined_tools

    builder = create_agent(
        llm=llm,
        retrieve_tools_function=retrieve_tools,
        tool_registry=tool_registry,
    )

    agent = builder.compile()

    return agent

agent = asyncio.run(main())


# async def run__():
#     async for step in agent.astream(
#         {"messages": "Найди на HF модель microsoft/DialoGPT-large"},
#         stream_mode="updates",
#     ):
#         for _, update in step.items():
#             for message in update.get("messages", []):
#                 message.pretty_print()
# asyncio.run(run__())