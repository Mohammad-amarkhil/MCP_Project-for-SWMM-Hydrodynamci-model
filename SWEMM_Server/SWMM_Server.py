import os
import pandas as pd
from pyswmm import Simulation, Nodes
from mcp.server.fastmcp import FastMCP
import anyio

# ──── CONFIG ────────────────────────────────────────────────────────────────────
SWMM_INP_PATH = r"D:\MCP_Server\Pyswmm_project\SWMM_Folder\Valencia_SWMM_MODEL.inp"
OUTPUT_DIR    = r"D:\MCP_Server\Results"          # Folder for CSV outputs
PORT          = 6274                              # Port for MCP stdio transport
# ────────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Helper to auto‑increment file names
def get_next_run_number() -> int:
    existing = [
        int(f[len("SWMM_results_"):-4])
        for f in os.listdir(OUTPUT_DIR)
        if f.startswith("SWMM_results_") and f.endswith(".csv")
           and f[len("SWMM_results_"):-4].isdigit()
    ]
    return max(existing) + 1 if existing else 1

# MCP server
mcp = FastMCP(name="SWMM Simulation App", transport="stdio")
mcp._port = PORT

@mcp.tool()
def run_swmm_simulation() -> dict:
    """Execute SWMM simulation and save results as CSV."""
    print(">>> SWMM tool invoked from client")

    results = []
    with Simulation(SWMM_INP_PATH) as sim:
        nodes = Nodes(sim)
        for _ in sim:                       # iterate simulation timesteps
            ts = sim.current_time.isoformat()
            for node in nodes:
                results.append(
                    {
                        "datetime"   : ts,
                        "node_id"    : node.nodeid,
                        "depth_m"    : node.depth,
                        "flooding_m3": node.flooding,
                        "inflow_cms" : node.total_inflow,
                    }
                )

    # Save results
    run_number = get_next_run_number()
    base_name  = f"SWMM_results_{run_number}"
    out_path   = os.path.join(OUTPUT_DIR, f"{base_name}.csv")
    pd.DataFrame(results).to_csv(out_path, index=False)

    return {
        "status"     : "success",
        "message"    : "Simulation completed",
        "output_file": out_path,
    }

# ──── ENTRYPOINT ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Starting SWMM Simulation App (STDIO transport) on port {PORT} …")
    anyio.run(mcp.run_stdio_async)
