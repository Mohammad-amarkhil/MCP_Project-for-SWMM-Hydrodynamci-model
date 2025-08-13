import sys
from pathlib import Path

# Fix import path (add this FIRST)
sys.path.append(str(Path(__file__).parent))

# Now import your module
from mcp.client import MCPClient

# Use the client
client = MCPClient("http://localhost:6277")
result = client.call_tool("run_swmm_simulation")
print(result)