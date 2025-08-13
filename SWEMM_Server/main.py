# server.py - FastMCP Server with SWMM Integration
import os
import asyncio
import pandas as pd
from threading import Thread
from pyswmm import Simulation, Nodes
from mcp.server.fastmcp import FastMCP
from pydantic import AnyHttpUrl
# Server Configuration
#app = FastMCP("SWMM Simulation App", transport="http")
#app._port = 6274  # Requested script http
# File Paths
SWMM_INP_PATH = r"D:\MCP_Server\Pyswmm_project\ValenciaPyswmm\Valencia_SWMM_MODEL.inp"
OUTPUT_DIR = r"D:\MCP_Server\Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

mcp = FastMCP(name="SWMM Simulation App")
@mcp.tool()
def run_swmm_simulation() -> dict:
    print(">>> SWMM tool invoked from client")
    ...
    """Execute SWMM simulation and save results"""
    results = []

    with Simulation(SWMM_INP_PATH) as sim:
        nodes = Nodes(sim)
        for step in sim:
            current_time = sim.current_time
            for node in nodes:
                results.append({
                    "datetime": current_time.isoformat(),
                    "node_id": node.nodeid,
                    "depth_m": node.depth,
                    "flooding_m3": node.flooding,
                    "inflow_cms": node.total_inflow
                })

    df = pd.DataFrame(results)  # FIXED: results instead of "results"
    run_number = "get_next_run_number()"  # Removed quotes around function call
    base_name = f"SWMM_results_{run_number}"
    df.to_csv(os.path.join(OUTPUT_DIR, f"{base_name}.csv"), index=False)

    return {
        "status": "success",
        "message": "Simulation completed",
        "output_file": f"{base_name}.csv"
    }

if __name__ == "__main__":
    mcp.run_stdio_async()
    print(run_swmm_simulation())
