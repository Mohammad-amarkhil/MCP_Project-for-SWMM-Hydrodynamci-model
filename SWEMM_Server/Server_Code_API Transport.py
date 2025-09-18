# GServer.py
"""
MCP Server for PySWMM Flood Analysis with specific INP file path.
Access the API documentation at: http://127.0.0.1:8000/docs
"""

import os
import pandas as pd
from collections import defaultdict
import time
from datetime import datetime
from pyswmm import Simulation, Nodes, Links
from pathlib import Path
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from typing import Optional # IMPORTANT: Import Optional for type hinting
#from fastmcp import FastMCP # Still imported, but not directly used for server running

# --- GLOBAL CONFIGURATION ---
inp_path_full = r"D:\MCP_Server\Pyswmm_project\SWMM_Folder\Valencia_SWMM_MODEL.inp"
default_output_folder = r"D:\MCP_Server\Results"

# Global variable to store paths of the latest saved simulation results
# This will be updated after each successful simulation that saves results.
latest_simulation_results_paths = {
    "summary_csv": None,
    "node_timeseries_csv": None,
    "link_timeseries_csv": None,
    "timestamp": None # To track when it was last updated
}

# Basic check for the INP file existence at startup
if not os.path.exists(inp_path_full):
    print(f"ERROR: SWMM INP file not found at {inp_path_full}")
    print("Please ensure your 'Valencia_SWMM_MODEL.inp' is at the specified path, or update the 'inp_path_full' variable.")
    pass 

# Ensure default output folder exists
os.makedirs(default_output_folder, exist_ok=True)


# --- PySWMM Simulation Core Logic ---

def safe_get_attr(obj, attr, default=0):
    """Safely get an attribute from a PySWMM object, returning a default if it fails."""
    try:
        return getattr(obj, attr, default)
    except AttributeError:
        return default
    except Exception as e:
        # Log the specific error for debugging
        print(f"Warning: Could not get attribute '{attr}' from object {obj.objectid if hasattr(obj, 'objectid') else 'unknown'}: {e}")
        return default

def run_swmm_simulation_and_get_data(inp_model_path: str):
    """
    Runs a SWMM simulation and extracts time-series data and flood statistics.

    Args:
        inp_model_path (str): Absolute path to the SWMM INP model file.

    Returns:
        tuple: (link_data, node_data, flood_stats)
               - link_data (list of dict): Time-series data for links.
               - node_data (list of dict): Time-series data for nodes.
               - flood_stats (defaultdict): Aggregated flood statistics for each node.
    """
    link_data = []
    node_data = []
    flood_stats = defaultdict(lambda: {
        'max_depth': 0.0,
        'total_flooding': 0.0,
        'duration_min': 0.0,
        'start_time': None,
        'timesteps_flooded': 0
    })

    try:
        with Simulation(inp_model_path) as sim:
            print(f"Starting SWMM simulation for model: {inp_model_path}")
            print(f"Simulation Start Time: {sim.start_time}, End Time: {sim.end_time}")

            nodes = list(Nodes(sim))
            links = list(Links(sim))

            for step in sim:
                current_time = sim.current_time

                # Collect Link Data
                for link in links:
                    link_data.append({
                        'Time': current_time.isoformat(),
                        'LinkID': link.linkid,
                        'Depth': safe_get_attr(link, 'depth'),
                        'Flow': safe_get_attr(link, 'flow'),
                        'Status': safe_get_attr(link, 'status', '')
                    })

                # Collect Node Data and Flood Statistics
                for node in nodes:
                    node_depth = safe_get_attr(node, 'depth')
                    node_flooding = safe_get_attr(node, 'flooding')

                    node_data.append({
                        'Time': current_time.isoformat(),
                        'NodeID': node.nodeid,
                        'Depth': node_depth,
                        'Flooding': node_flooding,
                        'Inflow': safe_get_attr(node, 'total_inflow'),
                        'Head': safe_get_attr(node, 'head')
                    })

                    stats = flood_stats[node.nodeid]
                    if node_flooding > 0:
                        stats['total_flooding'] += node_flooding 
                        stats['timesteps_flooded'] += 1 
                        if stats['start_time'] is None:
                            stats['start_time'] = current_time 
                        if node_depth > stats['max_depth']:
                            stats['max_depth'] = node_depth 
                        else:
                            if stats['start_time'] is not None:
                                flood_duration_min = (current_time - stats['start_time']).total_seconds() / 60
                                stats['duration_min'] += flood_duration_min
                                stats['start_time'] = None 
            
            for stats in flood_stats.values():
                if stats['start_time'] is not None:
                    final_flood_min = (sim.end_time - stats['start_time']).total_seconds() / 60
                    stats['duration_min'] += final_flood_min

            print(f"SWMM simulation completed for {inp_model_path}.")
    except Exception as e:
        print(f"Error during SWMM simulation: {e}")
        raise

    return link_data, node_data, flood_stats

# --- FastAPI Application ---

# Initialize FastAPI app. This will be the main ASGI application Uvicorn runs.
app = FastAPI(
    title="PySWMM Flood Analysis Server",
    description="A server for running SWMM flood simulations and analyzing results.",
    version="1.0.0",
)

# --- Request Body Models for FastAPI Endpoints ---
class RunSimulationRequest(BaseModel):
    # IMPORTANT FIX: Use Optional[str] to allow None (JSON null) for this field
    inp_file_override_path: Optional[str] = Field(
        None,
        description=f"An alternative absolute path to the SWMM INP model file. "
                    f"If provided, this path will be used instead of the default: "
                    f"'{inp_path_full}'."
    )
    save_results_to_default_folder: bool = Field(
        True, # Changed default to True
        description=f"If True, simulation results (summary, node, link data) will be saved to "
                    f"the pre-configured output folder: '{default_output_folder}'. "
                    f"Defaults to True."
    )

class AnalyzeFloodStatsRequest(BaseModel):
    node_id: Optional[str] = Field( # Also make this Optional[str] for consistency
        None,
        description="The ID of a specific node to get flood statistics for. "
                    "If None, returns statistics for all nodes that flooded."
    )
    min_duration_minutes: float = Field(
        0.0,
        ge=0,
        description="Filter results to only include nodes that flooded for at least this duration (in minutes)."
    )

# --- Define FastAPI Endpoints ---

@app.post("/run_swmm_flood_analysis", summary="Run a SWMM Flood Simulation")
async def run_swmm_flood_analysis_endpoint(request: RunSimulationRequest):
    """
    Runs a SWMM simulation for flood analysis and returns key results.
    If `save_results_to_default_folder` is True, results are saved and their paths are cached
    for retrieval by the /latest_nodes_data and /latest_links_data endpoints.
    """
    actual_inp_path = request.inp_file_override_path if request.inp_file_override_path else inp_path_full

    if not os.path.exists(actual_inp_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"SWMM INP file not found at '{actual_inp_path}'. Please provide a valid path."
        )

    try:
        print(f"API Endpoint: Initiating SWMM simulation using model: {actual_inp_path}")
        links, nodes, flood_stats_result = run_swmm_simulation_and_get_data(actual_inp_path)

        flood_summary_list = []
        for node_id_key, stats in flood_stats_result.items():
            if stats['timesteps_flooded'] > 0: 
                flood_summary_list.append({
                    'NodeID': node_id_key,
                    'MaxDepth_m': round(stats['max_depth'], 3),
                    'TotalFlood_m3': round(stats['total_flooding'], 3),
                    'FloodDuration_min': round(stats['duration_min'], 1),
                    'FloodedTimesteps': stats['timesteps_flooded'],
                    'AvgFloodRate_m3_per_min': round(stats['total_flooding'] / max(1, stats['timesteps_flooded']), 3)
                })
        
        flood_summary_list.sort(key=lambda x: x['FloodDuration_min'], reverse=True)

        message = f"SWMM simulation completed successfully for '{os.path.basename(actual_inp_path)}'."
        if not flood_summary_list:
            message += " No flooding occurred at any node."
        else:
            message += f" Found flooding events at {len(flood_summary_list)} nodes."

        saved_files = {}
        if request.save_results_to_default_folder:
            try:
                os.makedirs(default_output_folder, exist_ok=True) 
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                model_name = os.path.splitext(os.path.basename(actual_inp_path))[0]

                # Generate file paths
                summary_filepath = os.path.join(default_output_folder, f"{model_name}_flood_summary_{timestamp}.csv")
                node_filepath = os.path.join(default_output_folder, f"{model_name}_node_timeseries_{timestamp}.csv")
                link_filepath = os.path.join(default_output_folder, f"{model_name}_link_timeseries_{timestamp}.csv")

                # Save files
                if flood_summary_list:
                    df_summary = pd.DataFrame(flood_summary_list)
                    df_summary.to_csv(summary_filepath, index=False)
                    saved_files['summary_csv'] = summary_filepath
                    message += f" Flood summary saved to {summary_filepath}"

                if nodes:
                    df_nodes = pd.DataFrame(nodes)
                    df_nodes.to_csv(node_filepath, index=False)
                    saved_files['node_timeseries_csv'] = node_filepath
                    message += f" Node time-series saved to {node_filepath}"

                if links:
                    df_links = pd.DataFrame(links)
                    df_links.to_csv(link_filepath, index=False)
                    saved_files['link_timeseries_csv'] = link_filepath
                    message += f" Link time-series saved to {link_filepath}"

                # --- Update the global cache with the latest saved file paths ---
                global latest_simulation_results_paths
                latest_simulation_results_paths["summary_csv"] = saved_files.get('summary_csv')
                latest_simulation_results_paths["node_timeseries_csv"] = saved_files.get('node_timeseries_csv')
                latest_simulation_results_paths["link_timeseries_csv"] = saved_files.get('link_timeseries_csv')
                latest_simulation_results_paths["timestamp"] = timestamp
                print(f"Cached latest simulation results: {latest_simulation_results_paths['timestamp']}")
                # --- End update to global cache ---

            except Exception as save_e:
                message += f" Warning: Could not save results to '{default_output_folder}'. Error: {save_e}"
                print(f"Error saving files: {save_e}")

        response = {
            "message": message,
            "summary_stats": flood_summary_list,
            "all_node_data": nodes,
            "all_link_data": links
        }
        if saved_files:
            response["output_files"] = saved_files

        return response
    except Exception as e:
        print(f"API Endpoint Error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during SWMM simulation: {str(e)}. Please check the model file or server logs."
        )

@app.post("/analyze_flood_statistics", summary="Analyze Flood Statistics from Simulation")
async def analyze_flood_statistics_endpoint(request: AnalyzeFloodStatsRequest):
    """
    Analyzes and retrieves flood statistics from the most recent simulation results.
    This tool implicitly re-runs the simulation to get up-to-date flood data.
    """
    try:
        _, _, simulation_flood_stats = run_swmm_simulation_and_get_data(inp_path_full)
        
        flood_summary_list = []
        for node_id_key, stats in simulation_flood_stats.items():
            if stats['timesteps_flooded'] > 0:
                flood_summary_list.append({
                    'NodeID': node_id_key,
                    'MaxDepth_m': round(stats['max_depth'], 3),
                    'TotalFlood_m3': round(stats['total_flooding'], 3),
                    'FloodDuration_min': round(stats['duration_min'], 1),
                    'FloodedTimesteps': stats['timesteps_flooded'],
                    'AvgFloodRate_m3_per_min': round(stats['total_flooding'] / max(1, stats['timesteps_flooded']), 3)
                })

        filtered_stats = []
        for stats in flood_summary_list:
            if (request.node_id is None or stats['NodeID'].lower() == request.node_id.lower()) and \
               (stats['FloodDuration_min'] >= request.min_duration_minutes):
                filtered_stats.append(stats)

        filtered_stats.sort(key=lambda x: x['FloodDuration_min'], reverse=True)
        return filtered_stats
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving flood statistics: {str(e)}. Ensure the SWMM model is valid."
        )

@app.get("/latest_node_timeseries", summary="Get Latest Node Time-Series Data")
async def get_latest_node_timeseries_data_endpoint():
    """
    Retrieves the full node time-series data from the latest simulation that was run and saved.
    Requires `run_swmm_flood_analysis` to have been executed with `save_results_to_default_folder` set to True previously.
    """
    node_file_path = latest_simulation_results_paths.get("node_timeseries_csv")
    if not node_file_path or not os.path.exists(node_file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No latest node time-series data found. Please run a simulation with 'save_results_to_default_folder' set to True first."
        )
    try:
        df_nodes = pd.read_csv(node_file_path)
        return df_nodes.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading latest node time-series data from '{node_file_path}': {str(e)}"
        )

@app.get("/latest_link_timeseries", summary="Get Latest Link Time-Series Data")
async def get_latest_link_timeseries_data_endpoint():
    """
    Retrieves the full link time-series data from the latest simulation that was run and saved.
    Requires `run_swmm_flood_analysis` to have been executed with `save_results_to_default_folder` set to True previously.
    """
    link_file_path = latest_simulation_results_paths.get("link_timeseries_csv")
    if not link_file_path or not os.path.exists(link_file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No latest link time-series data found. Please run a simulation with 'save_results_to_default_folder' set to True first."
        )
    try:
        df_links = pd.read_csv(link_file_path)
        return df_links.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading latest link time-series data from '{link_file_path}': {str(e)}"
        )


# --- Direct Script Execution / Uvicorn Server Launch ---
# This block runs the FastAPI app using Uvicorn.

if __name__ == "__main__":
    print(f"Starting PySWMM Flood Analysis Server (FastAPI)...")
    print("Access the API documentation at: http://127.0.0.1:8000/docs")
    print("-" * 80)
    
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
