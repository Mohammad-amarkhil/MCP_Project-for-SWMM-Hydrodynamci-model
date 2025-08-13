"""
MCP Server for PySWMM Flood Analysis, with geospatial data extraction.
"""

import os
import pandas as pd
from collections import defaultdict
from datetime import datetime, timedelta
import sys
from mcp.server.fastmcp.server import FastMCP
from pyswmm import Simulation, Nodes, Links
from pathlib import Path
from fastapi import HTTPException, status
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

# --- Import libraries for geospatial processing and mapping 
import geopandas as gpd
import xarray as xr
from shapely.geometry import Point
import folium
from folium.plugins import MarkerCluster
import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from pyproj import Transformer

# --- File Path 
inp_path_full = r"D:\MCP_Server\Pyswmm_project\SWMM_Folder\Valencia_SWMM_MODEL.inp"
default_output_folder = r"D:\MCP_Server\Results"

default_dem_path = r"D:\MCP_Server\DEM\Valencia_DEM.tif"


# Basic check for the INP file existence at startup
if not os.path.exists(inp_path_full):
    print(f"ERROR: SWMM INP file not found at {inp_path_full}", file=sys.stderr)
    pass

# Ensure default output folder exists
os.makedirs(default_output_folder, exist_ok=True)


# --- PySWMM Simulation Core Logic and Geospatial Functions

def safe_get_attr(obj, attr, default=0):
    try:
        return getattr(obj, attr, default)
    except AttributeError:
        return default
    except Exception as e:
        print(f"Warning: Could not get attribute '{attr}' from object {obj.objectid if hasattr(obj, 'objectid') else 'unknown'}: {e}", file=sys.stderr)
        return default

def get_node_coordinates_as_df(inp_model_path: str, crs_epsg_code: str) -> gpd.GeoDataFrame:
    node_coords_list = []
    in_coordinates_section = False
    try:
        with open(inp_model_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('[COORDINATES]'):
                    in_coordinates_section = True
                    continue
                if line.startswith('[') and in_coordinates_section:
                    in_coordinates_section = False
                    break
                if in_coordinates_section and line and not line.startswith(';'):
                    parts = line.split()
                    if len(parts) >= 3:
                        node_id = parts[0]
                        try:
                            x_coord = float(parts[1])
                            y_coord = float(parts[2])
                            node_coords_list.append({
                                'NodeID': node_id,
                                'X_Coord': x_coord,
                                'Y_Coord': y_coord,
                                'geometry': Point(x_coord, y_coord)
                            })
                        except ValueError:
                            print(f"Warning: Skipping invalid coordinate line: {line}", file=sys.stderr)
                            continue
    except FileNotFoundError:
        print(f"Error: INP file not found at {inp_model_path}", file=sys.stderr)
        raise
    except Exception as e:
        print(f"Error reading coordinates from INP file: {e}", file=sys.stderr)
        raise

    if not node_coords_list:
        return gpd.GeoDataFrame(columns=['NodeID', 'X_Coord', 'Y_Coord', 'geometry'], geometry='geometry', crs=crs_epsg_code)
    
    gdf = gpd.GeoDataFrame(node_coords_list, geometry='geometry', crs=crs_epsg_code)
    return gdf


# --- Refactored FastMCP Application with Caching 

class FloodStat(BaseModel):
    NodeID: str
    MaxDepth_m: float
    TotalFlood_m3: float
    FloodDuration_min: float
    FloodedTimesteps: int
    AvgFloodRate_m3_per_min: float
    X_Coord: Optional[float] = None
    Y_Coord: Optional[float] = None
    Lat: Optional[float] = None
    Lon: Optional[float] = None

class SimulationSummary(BaseModel):
    message: str
    flooded_nodes_summary: List[FloodStat]
    safe_nodes_count: int
    total_nodes_count: int
    crs_epsg_code: str
    output_files: Optional[Dict[str, str]] = None

class MapResponse(BaseModel):
    message: str
    map_filepath: str

class FloodAdviceResponse(BaseModel):
    message: str
    location_lat: float
    location_lon: float
    nearby_status: str
    advice: str

# FastMCP application setup
mcp = FastMCP("PySWMMFloodSimulation")
app = mcp

class EnhancedFloodAnalysisServer:
    def __init__(self):
        self.inp_path = inp_path_full
        self.output_folder = default_output_folder
        self.simulation_results = None
        self.simulation_metadata = None

    def _run_swmm_simulation_and_get_data(self, output_filepath: str):
        """
        Runs the SWMM simulation and extracts all data.
        """
        # --- CORRECTED: Initialize all variables before the try block 
        link_data = []
        node_data = []
        flood_stats = defaultdict(lambda: {
            'max_depth': 0.0,
            'total_flooding': 0.0,
            'timesteps_flooded': 0
        })
        all_node_ids = []
        simulation_duration_seconds = 0.0

        try:
            print(f"DEBUG: Running simulation for {self.inp_path} with output file: {output_filepath}", file=sys.stderr)
            sim = Simulation(self.inp_path, outputfile=output_filepath)
            
            with sim as sim_context:
                print(f"DEBUG: Simulation context entered. Start Time: {sim_context.start_time}, End Time: {sim_context.end_time}", file=sys.stderr)
                all_node_ids = [node.nodeid for node in Nodes(sim_context)]
                nodes = list(Nodes(sim_context))
                links = list(Links(sim_context))

                duration_time_unit_seconds = 60
                
                start_time = sim_context.start_time
                step_count = 0
                for step in sim_context:
                    step_count += 1
                    current_time = sim_context.current_time

                    for node in nodes:
                        node_depth = safe_get_attr(node, 'depth')
                        node_flooding = safe_get_attr(node, 'flooding')
                        stats = flood_stats[node.nodeid]
                        if node_flooding > 0:
                            stats['total_flooding'] += node_flooding
                            stats['timesteps_flooded'] += 1
                            if node_depth > stats['max_depth']:
                                stats['max_depth'] = node_depth

                simulation_duration_seconds = (sim_context.end_time - start_time).total_seconds()

            for node_id_key, stats in flood_stats.items():
                if stats['timesteps_flooded'] > 0:
                    stats['duration_min'] = (stats['timesteps_flooded'] * duration_time_unit_seconds) / 60.0
                else:
                    stats['duration_min'] = 0.0

            print(f"DEBUG: SWMM simulation loop finished after {step_count} internal steps.", file=sys.stderr)
        except Exception as e:
            print(f"ERROR: Error during SWMM simulation: {e}", file=sys.stderr)
            raise

        return link_data, node_data, flood_stats, all_node_ids, simulation_duration_seconds
    
    _server_instance = None
    @staticmethod
    def get_instance():
        if EnhancedFloodAnalysisServer._server_instance is None:
            EnhancedFloodAnalysisServer._server_instance = EnhancedFloodAnalysisServer()
        return EnhancedFloodAnalysisServer._server_instance


@mcp.tool()
def run_and_cache_simulation(
    save_results_to_default_folder: bool = True,
    crs_epsg_code: str = Field("EPSG:25830", description="The EPSG code for the CRS of the model's coordinates."),
    elevation_model_path: Optional[str] = Field(default_dem_path, description="Path to an optional Digital Elevation Model (DEM) file (e.g., GeoTIFF) for map visualization.")
) -> SimulationSummary:
    server = EnhancedFloodAnalysisServer.get_instance()
    actual_inp_path = server.inp_path
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = os.path.splitext(os.path.basename(actual_inp_path))[0]
    output_filepath = os.path.join(server.output_folder, f"{model_name}_{timestamp}.out")

    if not os.path.exists(actual_inp_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"SWMM INP file not found at '{actual_inp_path}'."
        )

    try:
        links, nodes_timeseries, flood_stats_result, all_node_ids, sim_duration = server._run_swmm_simulation_and_get_data(output_filepath)
        
        node_gdf = get_node_coordinates_as_df(actual_inp_path, crs_epsg_code)
        
        stats_df = pd.DataFrame.from_dict(flood_stats_result, orient='index')
        stats_df.index.name = 'NodeID'
        stats_df.reset_index(inplace=True)
        
        node_gdf_with_stats = node_gdf.merge(stats_df, on='NodeID', how='left')
        node_gdf_with_stats = node_gdf_with_stats.fillna(0.0)
        
        node_gdf_wgs84 = node_gdf_with_stats.to_crs("EPSG:4326")
        node_gdf_wgs84['Lat'] = node_gdf_wgs84.geometry.y
        node_gdf_wgs84['Lon'] = node_gdf_wgs84.geometry.x
        
        elevation_model = None
        flood_depth_raster = None
        if elevation_model_path and os.path.exists(elevation_model_path):
            try:
                elevation_model = xr.open_dataarray(elevation_model_path)
                flooded_points = node_gdf_with_stats[node_gdf_with_stats['timesteps_flooded'] > 0]
                
                if not flooded_points.empty:
                    points = flooded_points[['X_Coord', 'Y_Coord']].values
                    values = flooded_points['max_depth'].values
                    
                    xi = elevation_model.x.values
                    yi = elevation_model.y.values
                    X_grid, Y_grid = np.meshgrid(xi, yi)
                    
                    flood_depth_interp = griddata(points, values, (X_grid, Y_grid), method='nearest')
                    
                    flood_depth_raster = xr.DataArray(
                        flood_depth_interp,
                        coords=[('y', yi), ('x', xi)],
                        dims=['y', 'x'],
                        attrs=elevation_model.attrs
                    )
                    flood_depth_raster = flood_depth_raster.where(flood_depth_raster > 0.01, 0)
            except Exception as e:
                print(f"Warning: Could not open elevation model or generate flood raster: {e}", file=sys.stderr)
                elevation_model = None
        
        flood_summary_list = []
        flooded_node_ids_set = set()
        for idx, row in node_gdf_wgs84.iterrows():
            if row['timesteps_flooded'] > 0:
                summary_data = {
                    'NodeID': row['NodeID'],
                    'MaxDepth_m': round(row['max_depth'], 3),
                    'TotalFlood_m3': round(row['total_flooding'], 3),
                    'FloodDuration_min': round(row.get('duration_min', 0.0), 1),
                    'FloodedTimesteps': int(row['timesteps_flooded']),
                    'AvgFloodRate_m3_per_min': round(row['total_flooding'] / max(1, row['timesteps_flooded']), 3),
                    'X_Coord': row['X_Coord'],
                    'Y_Coord': row['Y_Coord'],
                    'Lat': row['Lat'],
                    'Lon': row['Lon']
                }
                flood_summary_list.append(summary_data)
                flooded_node_ids_set.add(row['NodeID'])
        
        flood_summary_list.sort(key=lambda x: x['FloodDuration_min'], reverse=True)
        safe_nodes_count = len(all_node_ids) - len(flooded_node_ids_set)
        
        server.simulation_results = {
            "flood_summary_list": flood_summary_list,
            "node_gdf_wgs84": node_gdf_wgs84,
            "nodes_timeseries": nodes_timeseries,
            "links_timeseries": links,
            "elevation_model": elevation_model,
            "flood_depth_raster": flood_depth_raster
        }
        server.simulation_metadata = {
            "crs_epsg_code": crs_epsg_code,
            "total_nodes_count": len(all_node_ids),
            "timestamp": timestamp
        }

        # --- Store flooded and safe nodes separately for quick lookup 
        server.simulation_results['flooded_nodes'] = node_gdf_wgs84[node_gdf_wgs84['timesteps_flooded'] > 0]
        server.simulation_results['safe_nodes'] = node_gdf_wgs84[node_gdf_wgs84['timesteps_flooded'] == 0]
        
        # --- Build a KD-Tree for fast nearest-node lookups 
        if not server.simulation_results['node_gdf_wgs84'].empty:
            node_coords = server.simulation_results['node_gdf_wgs84'][['Lat', 'Lon']].values
            server.simulation_results['node_kdtree'] = cKDTree(node_coords)


        saved_files = {}
        if save_results_to_default_folder:
            try:
                summary_filepath = os.path.join(server.output_folder, f"{model_name}_flood_summary_{timestamp}.csv")
                
                if flood_summary_list:
                    pd.DataFrame(flood_summary_list).to_csv(summary_filepath, index=False)
                    saved_files['summary_csv'] = summary_filepath
            except Exception as save_e:
                print(f"Warning: Could not save files. Error: {save_e}", file=sys.stderr)

        message = f"SWMM simulation completed and results cached successfully."
        if not flood_summary_list:
            message += " No flooding occurred at any node."
        else:
            message += f" Found flooding events at {len(flood_summary_list)} nodes."
        
        return SimulationSummary(
            message=message,
            flooded_nodes_summary=flood_summary_list,
            safe_nodes_count=safe_nodes_count,
            total_nodes_count=len(all_node_ids),
            crs_epsg_code=crs_epsg_code,
            output_files=saved_files
        )

    except Exception as e:
        print(f"ERROR: MCP Tool Error in run_and_cache_simulation: {e}", file=sys.stderr)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during SWMM simulation: {str(e)}. Please check the model file or server logs."
        )


@mcp.tool()
def analyze_flood_statistics(
    node_id: Optional[str] = None,
    min_duration_minutes: float = 0.0
) -> SimulationSummary:
    server = EnhancedFloodAnalysisServer.get_instance()
    if not server.simulation_results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No simulation results found. Please run `run_and_cache_simulation` first."
        )

    try:
        flood_summary_list = server.simulation_results['flood_summary_list']
        total_nodes_count = server.simulation_metadata['total_nodes_count']
        crs_epsg_code = server.simulation_metadata['crs_epsg_code']
        safe_nodes_count = total_nodes_count - len(flood_summary_list)

        filtered_stats = []
        for stats in flood_summary_list:
            if (node_id is None or stats['NodeID'].lower() == node_id.lower()) and \
               (stats['FloodDuration_min'] >= min_duration_minutes):
                filtered_stats.append(stats)

        filtered_stats.sort(key=lambda x: x['FloodDuration_min'], reverse=True)

        message = "Analysis completed based on cached simulation results."
        if node_id:
            message = f"Found statistics for node '{node_id}'."
        elif not filtered_stats:
            message += " No nodes met the filtering criteria."
        else:
            message += f" Found {len(filtered_stats)} nodes matching the criteria."

        return SimulationSummary(
            message=message,
            flooded_nodes_summary=filtered_stats,
            safe_nodes_count=safe_nodes_count,
            total_nodes_count=total_nodes_count,
            crs_epsg_code=crs_epsg_code
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving flood statistics: {str(e)}."
        )

@mcp.tool()
def create_flood_map(
    map_tiles: str = Field("CartoDB positron", description="The map tile set to use. E.g., 'OpenStreetMap', 'CartoDB positron', 'Stamen Terrain', 'Stamen Toner'.")
) -> MapResponse:
    server = EnhancedFloodAnalysisServer.get_instance()
    if not server.simulation_results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No simulation results found. Please run `run_and_cache_simulation` first."
        )

    try:
        node_gdf_wgs84 = server.simulation_results['node_gdf_wgs84']
        elevation_model = server.simulation_results.get('elevation_model')
        flood_depth_raster = server.simulation_results.get('flood_depth_raster')

        center_lat = node_gdf_wgs84.geometry.y.mean()
        center_lon = node_gdf_wgs84.geometry.x.mean()
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=13,
            tiles=map_tiles
        )

        if elevation_model is not None:
            if elevation_model.rio.crs != "EPSG:4326":
                elevation_model_wgs84 = elevation_model.rio.reproject("EPSG:4326")
            else:
                elevation_model_wgs84 = elevation_model

            bounds = [[elevation_model_wgs84.y.min(), elevation_model_wgs84.x.min()],
                      [elevation_model_wgs84.y.max(), elevation_model_wgs84.x.max()]]
            
            folium.raster_layers.ImageOverlay(
                image=elevation_model_wgs84.values,
                bounds=bounds,
                colormap='terrain',
                opacity=0.6,
                name="Elevation Model"
            ).add_to(m)

        if flood_depth_raster is not None:
            if flood_depth_raster.rio.crs != "EPSG:4326":
                flood_depth_raster_wgs84 = flood_depth_raster.rio.reproject("EPSG:4326")
            else:
                flood_depth_raster_wgs84 = flood_depth_raster

            bounds = [[flood_depth_raster_wgs84.y.min(), flood_depth_raster_wgs84.x.min()],
                      [flood_depth_raster_wgs84.y.max(), flood_depth_raster_wgs84.x.max()]]

            folium.raster_layers.ImageOverlay(
                image=flood_depth_raster_wgs84.values,
                bounds=bounds,
                colormap='Blues',
                opacity=0.8,
                name="Flood Extent"
            ).add_to(m)

        flooded_nodes_gdf = node_gdf_wgs84[node_gdf_wgs84['timesteps_flooded'] > 0]
        safe_nodes_gdf = node_gdf_wgs84[node_gdf_wgs84['timesteps_flooded'] == 0]
        
        folium.GeoJson(
            safe_nodes_gdf,
            name='Safe Nodes',
            tooltip=folium.GeoJsonTooltip(fields=['NodeID'], aliases=['Node ID']),
            marker=folium.Marker(icon=folium.Icon(color='blue', icon='info-sign'))
        ).add_to(m)

        folium.GeoJson(
            flooded_nodes_gdf,
            name='Flooded Nodes',
            tooltip=folium.GeoJsonTooltip(fields=['NodeID', 'max_depth', 'total_flooding', 'duration_min'], aliases=['Node ID', 'Max Depth (m)', 'Total Flood (m³)', 'Duration (min)']),
            marker=folium.Marker(icon=folium.Icon(color='red', icon='exclamation-sign'))
        ).add_to(m)
        
        folium.LayerControl().add_to(m)

        timestamp = server.simulation_metadata['timestamp']
        model_name = os.path.splitext(os.path.basename(server.inp_path))[0]
        map_filepath = os.path.join(server.output_folder, f"{model_name}_flood_map_{timestamp}.html")
        m.save(map_filepath)

        message = f"Interactive flood analysis map generated successfully and saved to '{map_filepath}'."
        return MapResponse(message=message, map_filepath=map_filepath)

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while creating the flood map: {str(e)}. Ensure a simulation was run successfully with valid coordinates."
        )


@mcp.tool()
def get_person_flood_advice(
    latitude: float = Field(..., description="The current latitude of the person's location."),
    longitude: float = Field(..., description="The current longitude of the person's location.")
) -> FloodAdviceResponse:
    """
    Analyzes a person's location relative to flood data and provides
    real-time advice on which direction to go for safety.
    Requires `run_and_cache_simulation` to have been called first.
    """
    server = EnhancedFloodAnalysisServer.get_instance()
    if not server.simulation_results or server.simulation_results.get('flood_depth_raster') is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No flood depth raster found. Please ensure `run_and_cache_simulation` was run successfully with a valid DEM file path."
        )

    try:
        flood_depth_raster = server.simulation_results['flood_depth_raster']
        
        # --- Transform user's WGS84 (lat/lon) coordinates to the DEM's CRS 
        raster_crs = str(flood_depth_raster.rio.crs)
        transformer = Transformer.from_crs("EPSG:4326", raster_crs, always_xy=True)
        x_coord, y_coord = transformer.transform(longitude, latitude)

        # Find the nearest raster pixel to the person's transformed coordinates
        flood_depth = flood_depth_raster.sel(x=x_coord, y=y_coord, method='nearest').item()
        
        advice_message = ""
        user_is_flooded = flood_depth > 0.01  # Use a small threshold to account for floating point errors

        if user_is_flooded:
            advice_message = (
                f"Your location is currently within a flooded area. The estimated flood depth is {flood_depth:.2f} meters. "
                "Do not attempt to move through the floodwaters. Awaiting further information to provide a safe direction."
            )
            nearby_status = "Flooded"
        else:
            advice_message = (
                "Your location is currently in a non-flooded area. It is safe to remain here. "
                "Be cautious of nearby flooded zones and wait for updates."
            )
            nearby_status = "Safe"
            
        return FloodAdviceResponse(
            message="Flood advice generated based on 2D surface data.",
            location_lat=latitude,
            location_lon=longitude,
            nearby_status=nearby_status,
            advice=advice_message
        )
    except Exception as e:
        print(f"ERROR: MCP Tool Error in get_person_flood_advice: {e}", file=sys.stderr)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while getting flood advice: {str(e)}."
        )


# Resource endpoints for retrieving cached data
@mcp.resource("swmm-data://latest_node_timeseries")
def get_latest_node_timeseries_data() -> list:
    server = EnhancedFloodAnalysisServer.get_instance()
    if not server.simulation_results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No cached simulation data found. Please run `run_and_cache_simulation` first."
        )
    return server.simulation_results['nodes_timeseries']


@mcp.resource("swmm-data://latest_link_timeseries")
def get_latest_link_timeseries_data() -> list:
    server = EnhancedFloodAnalysisServer.get_instance()
    if not server.simulation_results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No cached simulation data found. Please run `run_and_cache_simulation` first."
        )
    return server.simulation_results['links_timeseries']


if __name__ == "__main__":
    print(f"Starting PySWMM Flood Analysis MCP Server...", file=sys.stderr)
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)