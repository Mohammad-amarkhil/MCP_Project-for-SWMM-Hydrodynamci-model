import os
import base64
from mcp.server.fastmcp import FastMCP

mcp = FastMCP(name="SWMM Resource Server")
BASE_DIR = "D:\\MCP_Server\\Results"

@mcp.resource("file://documents/{name}")
def read_document(name: str) -> dict:
    """Read a document (text or PDF) from the Results folder."""
    file_path = os.path.join(BASE_DIR, name)
    
    if not os.path.exists(file_path):
        return {"status": "error", "message": f"File '{name}' not found"}

    try:
        # Check if it's a PDF
        if name.lower().endswith(".pdf"):
            with open(file_path, "rb") as file:
                encoded = base64.b64encode(file.read()).decode("utf-8")
            return {
                "status": "success",
                "type": "pdf",
                "encoding": "base64",
                "content": encoded
            }
        else:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read()
            return {
                "status": "success",
                "type": "text",
                "content": content
            }

    except Exception as e:
        return {"status": "error", "message": str(e)}

