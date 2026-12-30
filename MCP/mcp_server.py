from mcp.server.fastmcp import FastMCP

mcp = FastMCP("persian-guide")
from RAG.rag_service import RagService


@mcp.tool()
def search_guide(query: str) -> dict:
    """Search the Persian guide and return relevant passages with sources."""
    service = RagService()
    try:
        hits = service.retrieve(query)
        return {
            "query": query,
            "results": [
                {
                    "chunk_id": hit.id,
                    "text": hit.payload["text"],
                    "source": hit.payload["source"],
                }
                for hit in hits
            ],
        }
    finally:
        service.close()


if __name__ == "__main__":
    mcp.run(transport="stdio")
