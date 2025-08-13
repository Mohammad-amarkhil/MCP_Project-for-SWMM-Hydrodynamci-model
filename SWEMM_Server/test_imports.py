import folium

def create_flood_map(location=(48.8566, 2.3522), zoom_start=12, map_tiles='CartoDB positron', flood_areas=None):
    """
    Generates an HTML file with an interactive map of flood areas.

    Args:
        location (tuple): The starting latitude and longitude for the map.
        zoom_start (int): The initial zoom level of the map.
        map_tiles (str): The name of the tile set to use (e.g., 'OpenStreetMap', 'CartoDB positron').
        flood_areas (list): A list of dictionaries, where each dictionary
                            contains coordinates and information about a flood area.

    Returns:
        None. The function saves the map as an HTML file named 'flood_map.html'.
    """
    
    # Create the map object with the specified tiles
    m = folium.Map(location=location, zoom_start=zoom_start, tiles=map_tiles)
    
    # Add markers and popups for flood areas if provided
    if flood_areas:
        for area in flood_areas:
            popup_text = f"<b>Location:</b> {area['name']}<br><b>Status:</b> {area['status']}"
            folium.Marker(
                location=area['coordinates'],
                popup=popup_text,
                tooltip=area['name']
            ).add_to(m)

    # Save the map to an HTML file
    m.save("flood_map.html")
    print("Map saved to 'flood_map.html'")

# Example usage with CartoDB Positron tiles
# This will generate a map file that should work in most network environments.
flood_data = [
    {
        'name': 'Seine River Bank',
        'coordinates': (48.8584, 2.3414),
        'status': 'Minor Flooding'
    },
    {
        'name': 'Marne River',
        'coordinates': (48.8354, 2.5053),
        'status': 'Alert'
    }
]

create_flood_map(location=(48.8566, 2.3522), flood_areas=flood_data, map_tiles='CartoDB positron')

