"""Interactive GIS helpers for selecting regions and exporting geometries."""

import json
import os
from typing import Dict, List, Optional, Tuple

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pygame
from PIL import Image
from pyproj import Transformer
from shapely import wkt
from shapely.geometry import LineString
from tqdm import tqdm


def interactive_map_with_polygon(
    config: Dict[str, str],
    file_name: str = "selections.json",
    area: Optional[str] = None,
) -> pd.DataFrame:
    """
    Display an interactive map for geospatial selections and manage user interactions.

    This function initializes a Pygame window to display a map, allowing users to
    interactively draw lines and squares on the map. It supports saving and loading
    these selections to and from a JSON file. The map is based on a basemap fetched
    using Contextily and transformed to the appropriate coordinate system.

    Parameters:
    - config (dict): Configuration dictionary containing 'polygon_area' in WKT format.
    - file_name (str, optional): Name of the JSON file to save selections. Defaults to "selections.json".
    - area (str, optional): Area identifier to customize basemap file naming. Defaults to None.

    Returns:
    - pd.DataFrame: DataFrame containing saved lines and squares with their pixel and geographic coordinates.
    """
    area_str = f"_{area}" if area is not None else ""
    # --- Setup Directories ---
    SAVE_DIR = "./config"
    os.makedirs(SAVE_DIR, exist_ok=True)
    SAVE_PATH = os.path.join(SAVE_DIR, file_name)
    BASEMAP_PATH = f"./basemap_osm{area_str}.png"  # Basemap image path

    WIDTH, HEIGHT = 800, 1000  # Pygame window resolution
    # aspect_ratio = WIDTH / HEIGHT

    # --- Transformers ---
    transformer_to_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    transformer_to_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

    # --- Fetch Basemap Using Contextily ---
    def _fetch_basemap(bounds: Tuple[float, float, float, float], output_path: str) -> None:
        """
        Fetch and save a basemap using OpenStreetMap tiles with Contextily.

        Parameters:
        - bounds (tuple): A tuple containing the minimum and maximum x and y coordinates
        (minx, miny, maxx, maxy) defining the geographic area to fetch.
        - output_path (str): The file path where the fetched basemap image will be saved.

        Returns:
        - None
        """
        _, ax = plt.subplots(figsize=(WIDTH / 100, HEIGHT / 100))  # Convert to inches for figsize
        minx, miny, maxx, maxy = bounds
        # polygon_gdf = gpd.GeoDataFrame(
        #     geometry=[Polygon([(minx, miny), (minx, maxy), (maxx, maxy), (maxx, miny), (minx, miny)])],
        #     crs="EPSG:3857",
        # )
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)
        ax.axis("off")  # Remove axes
        fig = ax.get_figure()
        fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
        # print(f"Basemap saved to {output_path}")

    # --- Convert Geospatial Data ---
    def _geo_to_pixel(
        lon: float, lat: float, bounds: Tuple[float, float, float, float], width: int, height: int
    ) -> Tuple[int, int]:
        """
        Convert geographic coordinates to pixel coordinates within a specified bounding box.

        Parameters:
        - lon (float): Longitude of the geographic point.
        - lat (float): Latitude of the geographic point.
        - bounds (tuple): A tuple containing the minimum and maximum x and y coordinates
        (minx, miny, maxx, maxy) defining the geographic bounding box.
        - width (int): The width of the target image or map in pixels.
        - height (int): The height of the target image or map in pixels.

        Returns:
        - tuple: A tuple (x, y) representing the pixel coordinates corresponding to the
        given geographic coordinates.
        """
        minx, miny, maxx, maxy = bounds
        x = int((lon - minx) / (maxx - minx) * width)
        y = int((maxy - lat) / (maxy - miny) * height)  # Flip Y-axis
        return x, y

    def _pixel_to_geo(
        x: int, y: int, width: int, height: int, bounds: Tuple[float, float, float, float]
    ) -> Tuple[float, float]:
        """
        Convert pixel coordinates to geographic coordinates using the specified bounds.

        Parameters:
        x (int): The x-coordinate in pixel space.
        y (int): The y-coordinate in pixel space.
        width (int): The width of the image in pixels.
        height (int): The height of the image in pixels.
        bounds (tuple): A tuple containing the geographic bounds (minx, miny, maxx, maxy).

        Returns:
        tuple: A tuple containing the geographic coordinates (longitude, latitude) in EPSG:4326.
        """
        minx, miny, maxx, maxy = bounds
        lon = minx + (x / width) * (maxx - minx)
        lat = maxy - (y / height) * (maxy - miny)
        return transformer_to_4326.transform(lon, lat)

    # --- Load Data ---
    polygon_wkt = config["polygon_area"]
    polygon = wkt.loads(polygon_wkt)

    # Convert to EPSG:3857
    polygon_gdf = gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:4326").to_crs(epsg=3857)
    all_bounds = polygon_gdf.total_bounds
    minx, miny, maxx, maxy = all_bounds

    # Fetch and save basemap if not already available
    if not os.path.exists(BASEMAP_PATH):
        _fetch_basemap((minx, miny, maxx, maxy), BASEMAP_PATH)

    # Load basemap
    basemap = Image.open(BASEMAP_PATH).convert("RGB")
    basemap = basemap.resize((WIDTH, HEIGHT))  # Scale to match Pygame window

    # --- Saved Data ---
    saved_lines = []  # Persistent lines loaded from the file
    saved_squares = []  # Persistent squares loaded from the file

    # --- Temporary Data ---
    current_line = []  # Temporary in-progress line
    current_square = []  # Temporary in-progress square (2 points max)

    # --- Save and Load Data ---
    def _save_to_file(
        lines: List[Dict[str, List[List[int]]]],
        squares: List[Dict[str, List[List[int]]]],
        path: str,
        overwrite: bool = False,
    ) -> None:
        """
        Save lines and squares data to a JSON file.

        Parameters:
        lines (list): A list of line geometries to be saved.
        squares (list): A list of square geometries to be saved.
        path (str): The file path where the JSON data will be saved.
        overwrite (bool, optional): If True, overwrite the existing file.
                                    If False, append to the existing data. Defaults to False.

        The function checks if the file at the specified path exists and whether
        overwriting is allowed. If the file exists and overwriting is not allowed,
        it appends the new data to the existing data. Otherwise, it writes the
        new data to the file.
        """

        if os.path.exists(path) and not overwrite:
            with open(path) as f:
                existing_data = json.load(f)
            # Append new data to existing data
            existing_data["lines"].extend(lines)
            existing_data["squares"].extend(squares)
            data = existing_data
        else:
            data = {"lines": lines, "squares": squares}
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
        # print(f"Selections saved to '{path}'")
        # print(json.dumps(data, indent=4))  # Print the JSON content for verification

    def _load_from_file(path: str) -> Dict[str, List[Dict[str, List[List[int]]]]]:
        """
        Load geometric data from a JSON file.

        Args:
            path (str): The file path to the JSON file.

        Returns:
            dict: A dictionary containing 'lines' and 'squares' keys with their respective data.
            If the file does not exist, returns an empty dictionary with 'lines' and 'squares' keys.
        """
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"lines": [], "squares": []}

    # Load saved data
    saved_data = _load_from_file(SAVE_PATH)
    saved_lines = saved_data["lines"]
    saved_squares = saved_data["squares"]

    # --- Pygame Initialization ---
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Map with Accurate Clicks")

    # Define cables
    cable1 = LineString(
        [
            (9.7, 76.4),
            (8.8, 77.3),
            (8.7, 77.5),
            (7.85, 77.6),
            (7.6, 77.75),
            (7.9, 78.2),
            (8, 78.3),
            (8.5, 78.35),
            (9.4, 78.33),
            (10, 78.27),
            (12.0, 78.08),
            (14.0, 78.15),
        ]
    )
    cable2 = LineString(
        [
            (9.9, 76.7),
            (9.2, 77.2),
            (8.9, 77.5),
            (8.2, 77.6),
            (7.8, 77.75),
            (8.05, 78.2),
            (8.5, 78.25),
            (9.5, 78.3),
            (10, 78.25),
            (12.15, 78.02),
            (14.0, 78.12),
        ]
    )

    cable1_coords = [
        _geo_to_pixel(*transformer_to_3857.transform(x, y), all_bounds, WIDTH, HEIGHT)
        for x, y in cable1.coords
    ]
    cable2_coords = [
        _geo_to_pixel(*transformer_to_3857.transform(x, y), all_bounds, WIDTH, HEIGHT)
        for x, y in cable2.coords
    ]

    # --- Draw Function ---
    def _draw_map(screen: pygame.Surface) -> None:
        """
        Draw the basemap, lines, squares, and cables on the given screen.

        This function renders the basemap image, previously saved lines and squares,
        current in-progress line and square, and two sets of cable lines onto the
        provided Pygame screen surface.

        Args:
            screen (pygame.Surface): The Pygame surface to draw on.
        """
        # Draw basemap
        basemap_surface = pygame.image.fromstring(basemap.tobytes(), basemap.size, basemap.mode)
        screen.blit(basemap_surface, (0, 0))

        # Draw previously saved lines
        for line in saved_lines:
            pygame.draw.lines(screen, (0, 255, 0), False, line["pixels"], 4)

        # Draw previously saved squares
        for square in saved_squares:
            pygame.draw.polygon(screen, (255, 0, 0), square["pixels"], 2)

        # Draw current in-progress line
        if len(current_line) > 1:
            pygame.draw.lines(screen, (0, 255, 0), False, current_line, 2)

        # Draw current in-progress square
        if len(current_square) == 2:
            x1, y1 = current_square[0]
            x2, y2 = current_square[1]
            square_coords = [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]
            pygame.draw.polygon(screen, (255, 0, 0), square_coords, 2)

        # Draw cables
        pygame.draw.lines(screen, (0, 0, 255), False, cable1_coords, 2)
        pygame.draw.lines(screen, (255, 165, 0), False, cable2_coords, 2)

    # --- Instructions ---
    print("Instructions:")
    print("1: Left-click to add points for a line. Press `1` to switch to Line mode.")
    print("2: Click two points to create a square. Press `2` to switch to Square mode.")
    print("D: Press `D` to switch to Delete mode.")
    print("C: Press `C` to cancel the current square.")
    print("S: Save selection(s).")
    print("E: Exit the program.")

    # --- Main Loop ---
    mode = 1  # 1 = Line, 2 = Square
    running = True
    while running:
        _draw_map(screen)
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    mode = 1
                    print("Mode: Line")
                elif event.key == pygame.K_2:
                    mode = 2
                    print("Mode: Square")
                elif event.key == pygame.K_d:
                    mode = 3
                    print("Mode: Delete")
                elif event.key == pygame.K_c and mode == 2:
                    current_square = []
                    print("Current square canceled.")
                elif event.key == pygame.K_s:
                    if mode == 1 and len(current_line) > 1:  # Save the current line
                        lat_lon_line = [
                            _pixel_to_geo(x, y, WIDTH, HEIGHT, all_bounds) for x, y in current_line
                        ]
                        saved_lines.append({"pixels": current_line, "lat_lon": lat_lon_line})
                        _save_to_file(
                            [{"pixels": current_line, "lat_lon": lat_lon_line}], [], SAVE_PATH
                        )
                        current_line = []
                    if mode == 2 and len(current_square) == 2:  # Save the current square
                        x1, y1 = current_square[0]
                        x2, y2 = current_square[1]
                        square_pixels = [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]
                        lat_lon_square = [
                            _pixel_to_geo(px, py, WIDTH, HEIGHT, all_bounds)
                            for px, py in square_pixels
                        ]
                        saved_squares.append({"pixels": square_pixels, "lat_lon": lat_lon_square})
                        _save_to_file(
                            [], [{"pixels": square_pixels, "lat_lon": lat_lon_square}], SAVE_PATH
                        )
                        current_square = []
                        print("Saved square")
                elif event.key == pygame.K_e:
                    print("Exiting...")
                    running = False
                    # Save the screen to an image file
                    pygame.image.save(screen, f"filtered_areas{area_str}.png")
                    pygame.quit()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:  # Left-click
                x, y = event.pos
                if mode == 1:  # Line mode
                    current_line.append((x, y))
                elif mode == 2:  # Square mode
                    if len(current_square) == 2:
                        x1, y1 = current_square[0]
                        x2, y2 = current_square[1]
                        square_pixels = [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]
                        lat_lon_square = [
                            _pixel_to_geo(px, py, WIDTH, HEIGHT, all_bounds)
                            for px, py in square_pixels
                        ]
                        saved_squares.append({"pixels": square_pixels, "lat_lon": lat_lon_square})
                        _save_to_file(
                            [], [{"pixels": square_pixels, "lat_lon": lat_lon_square}], SAVE_PATH
                        )
                        current_square = []
                    if len(current_square) < 2:
                        current_square.append((x, y))
                elif mode == 3:  # Delete mode
                    # Find and remove the nearest line or square
                    def _distance(p1, p2):
                        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

                    # Find the nearest line
                    nearest_line = None
                    min_distance = float("inf")
                    for line in saved_lines:
                        for point in line["pixels"]:
                            dist = _distance((x, y), point)
                            if dist < min_distance:
                                min_distance = dist
                                nearest_line = line

                    # Find the nearest square
                    nearest_square = None
                    for square in saved_squares:
                        square_center = (
                            (square["pixels"][0][0] + square["pixels"][2][0]) / 2,
                            (square["pixels"][0][1] + square["pixels"][2][1]) / 2,
                        )
                        dist = _distance((x, y), square_center)
                        if dist < min_distance:
                            min_distance = dist
                            nearest_square = square
                            nearest_line = None  # Reset nearest line if square is closer

                    # Remove the nearest line or square
                    if nearest_line:
                        saved_lines.remove(nearest_line)
                        _save_to_file(saved_lines, saved_squares, SAVE_PATH, overwrite=True)
                        print("Removed nearest line.")
                    elif nearest_square:
                        saved_squares.remove(nearest_square)
                        _save_to_file(saved_lines, saved_squares, SAVE_PATH, overwrite=True)
                        print("Removed nearest square.")

    pygame.quit()

    # Combine data into a DataFrame
    line_df = pd.DataFrame(saved_lines).assign(type="line")
    square_df = pd.DataFrame(saved_squares).assign(type="square")
    intra_df = pd.concat([line_df, square_df], ignore_index=True)

    return intra_df


def filter_ais_data(combined_df, infra_df, column_names=["latitude", "longitude"]):
    """
    Filters AIS data in combined_df by excluding points that fall inside square areas in infra_df
    using bounding box logic for speed.

    Parameters:
    - combined_df: AIS DataFrame with 'longitude' and 'latitude' columns.
    - infra_df: DataFrame containing 'lat_lon' (square coordinates) and 'type' (square/line).

    Returns:
    - Filtered AIS DataFrame with points outside the square bounding boxes.
    """
    latitude_name = column_names[0]
    longitude_name = column_names[1]
    # Step 1: Extract squares and calculate their bounding boxes
    square_boxes = []
    for lat_lon in infra_df.loc[infra_df["type"] == "square", "lat_lon"]:
        lons, lats = zip(*lat_lon)  # Extract longitudes and latitudes from square coordinates
        min_lon, max_lon = min(lons), max(lons)
        min_lat, max_lat = min(lats), max(lats)
        square_boxes.append((min_lon, max_lon, min_lat, max_lat))

    # Step 2: Fast filtering using bounding box conditions
    print("Filtering AIS data using bounding box logic...")
    mask = pd.Series(True, index=combined_df.index)  # Start with all points included

    # Iterate through each square's bounding box and update the mask
    for min_lon, max_lon, min_lat, max_lat in square_boxes:
        mask &= ~(
            (combined_df[longitude_name] >= min_lon)
            & (combined_df[longitude_name] <= max_lon)
            & (combined_df[latitude_name] >= min_lat)
            & (combined_df[latitude_name] <= max_lat)
        )
        print("square done")

    # Step 3: Return filtered AIS data
    filtered_df = combined_df[mask].reset_index(drop=True)
    print("Filtering complete.")
    return filtered_df


## For preprocessing
def split_on_duration(
    group: pd.DataFrame, min_duration=pd.Timedelta(minutes=10), max_duration=pd.Timedelta(hours=12)
) -> list[pd.DataFrame]:
    """
    Split trajectories based on duration into segments.

    Parameters:
    - group (DataFrame): The input DataFrame containing trajectory data.
    - min_duration (Timedelta, optional): The minimum duration threshold for a segment. Defaults to 10 minutes.
    - max_duration (Timedelta, optional): The maximum duration threshold for a segment. Defaults to 12 hours.

    Returns:
    - List of DataFrames: Segments of trajectories split based on duration.
    """
    group["gap"] = group["date time utc"].diff() > pd.Timedelta(minutes=45)
    group["split_id"] = group["gap"].cumsum()
    segments = []

    for _, g in group.groupby("split_id"):
        # Check duration and split further if necessary
        duration = g["date time utc"].max() - g["date time utc"].min()
        if duration < min_duration:
            continue  # Skip trajectories that are too short
        while duration > max_duration:
            # Split trajectory at the maximum duration limit
            max_time = g["date time utc"].min() + max_duration
            segment = g[g["date time utc"] <= max_time]
            segments.append(segment)
            g = g[g["date time utc"] > max_time]
            duration = g["date time utc"].max() - g["date time utc"].min()
        segments.append(g)  # Append the remaining segment if any

    return segments


def process_trajectory(trajectory: pd.DataFrame, sample_rate: str) -> pd.DataFrame:
    """
    Process a trajectory by downsampling, if over given length.

    Parameters:
    - trajectory: DataFrame containing trajectory data with a 'date time utc' column.

    Returns:
    - DataFrame: Processed trajectory with resampled timestamps and interpolated values.
    """
    if len(trajectory) > 360:
        trajectory = trajectory.iloc[:: len(trajectory) // 360]
    trajectory = trajectory.set_index("date time utc").resample(sample_rate).mean().interpolate()
    return trajectory.reset_index()


def filter_trajectory_by_date(
    trajectory: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Filter the trajectory DataFrame to only include data between start_date and end_date.

    Parameters:
    trajectory (DataFrame): The input trajectory DataFrame.
    start_date (str): The start date for filtering.
    end_date (str): The end date for filtering.

    Returns:
    DataFrame: Filtered trajectory DataFrame containing data between start_date and end_date.
    """
    return trajectory[
        (trajectory["date time utc"] >= start_date) & (trajectory["date time utc"] <= end_date)
    ]


def process_df_by_mmsi(
    df: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp, sample_rate: str = "2min"
) -> dict:
    """
    Process AIS data from a DataFrame, splitting trajectories based on duration, processing each trajectory by downsampling, and filtering by date.

    Parameters:
    - df (DataFrame): DataFrame containing the AIS data.
    - start_date (pd.Timestamp): Start date for filtering trajectories.
    - end_date (pd.Timestamp): End date for filtering trajectories.

    Returns:
    - dict: Dictionary where keys are MMSI numbers and values are lists of filtered trajectories.
    """
    print("Processing AIS data - This will take some time...")

    # Convert date time column to datetime if it's not already
    df["date time utc"] = pd.to_datetime(df["date time utc"], utc=True)

    # Sort values for proper trajectory segmentation
    df.sort_values(["mmsi", "date time utc"], inplace=True)

    trajectories_by_mmsi = {}

    # Group by MMSI to process individual vessel trajectories
    for mmsi, group in tqdm(df.groupby("mmsi"), desc="Processing MMSI groups"):
        # Split trajectories based on time gaps or other criteria
        split_trajectories = split_on_duration(group)

        # Process each trajectory (e.g., downsampling)
        processed_trajectories = [
            process_trajectory(traj, sample_rate) for traj in split_trajectories
        ]

        # Filter trajectories based on the date range
        filtered_trajectories = [
            filter_trajectory_by_date(traj, start_date, end_date)
            for traj in processed_trajectories
        ]
        filtered_trajectories = [traj for traj in filtered_trajectories if not traj.empty]

        # Store in dictionary
        if mmsi in trajectories_by_mmsi:
            trajectories_by_mmsi[mmsi].extend(filtered_trajectories)
        else:
            trajectories_by_mmsi[mmsi] = filtered_trajectories

    print("Done processing AIS data!")
    return trajectories_by_mmsi


## For data prints
def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance in kilometers between two points
    on the earth (specified in decimal degrees).

    Parameters:
    lat1 (float): Latitude of the first point in decimal degrees.
    lon1 (float): Longitude of the first point in decimal degrees.
    lat2 (float): Latitude of the second point in decimal degrees.
    lon2 (float): Longitude of the second point in decimal degrees.

    Returns:
    float: The distance between the two points in kilometers.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371  # Radius of Earth in kilometers
    return c * r


def calculate_distance(trajectory: pd.DataFrame) -> float:
    """
    Calculate the total distance traveled along a trajectory represented by a series of points.

    Parameters:
    trajectory (pandas.DataFrame): A DataFrame containing 'latitude' and 'longitude' columns.

    Returns:
    float: The total distance traveled along the trajectory in kilometers.
    """
    distances = [
        haversine(lat1, lon1, lat2, lon2)
        for (lat1, lon1), (lat2, lon2) in zip(
            trajectory[["latitude", "longitude"]].values[:-1],
            trajectory[["latitude", "longitude"]].values[1:],
        )
    ]
    return sum(distances)


def calculate_duration(trajectory: pd.DataFrame) -> float:
    """
    Calculates duration of a given trajectory in hours.

    Parameters:
    - trajectory: DataFrame containing the trajectory data with a 'date time utc' column.

    Returns:
    - float: Duration of the trajectory in hours.
    """
    start_time = trajectory["date time utc"].iloc[0]
    end_time = trajectory["date time utc"].iloc[-1]
    return (end_time - start_time) / pd.Timedelta(hours=1)


def print_dataset(data: pd.DataFrame):
    """
    Iterate through the dictionary and print key details.
    """
    for key, value in data.items():
        print(f"Trajectory: {key}")
        print(f"MMSI: {value['mmsi']}")
        print(f"Track Length: {value['track_length']}")
        print(f"Latitudes: {value['lat'][:5]}")  # Print first 5 latitudes for brevity
        print(f"Longitudes: {value['lon'][:5]}")  # Print first 5 longitudes
        print(f"Speeds: {value['speed'][:5]}")
        print(f"Courses: {value['course'][:5]}")
        print(f"Timestamps: {value['timestamp'][:5]}")
        print("\n")


## For plots
def plot_ship_trajectories_within_polygon(
    excel_path: str, mmsi_list: list, polygon_wkt: str, start_date: str, end_date: str
) -> None:
    """
    Plot ship trajectories within a specified polygon on a map.

    Parameters:
    - excel_path (str): Path to the Excel file containing ship trajectories.
    - mmsi_list (list): List of MMSI numbers to plot trajectories for.
    - polygon_wkt (str): Well-known text representation of the polygon defining the area of interest.
    - start_date (str): Start date for filtering ship trajectories.
    - end_date (str): End date for filtering ship trajectories.

    Returns:
    - None

    This function reads ship trajectories from an Excel file, filters them based on the specified MMSI numbers and date range, and plots the trajectories within the given polygon on a map.
    """
    area_polygon = gpd.GeoSeries.from_wkt([polygon_wkt])
    area_polygon.crs = "EPSG:4326"

    area_polygon = area_polygon.to_crs(epsg=3857)

    minx, miny, maxx, maxy = area_polygon.total_bounds

    xl = pd.ExcelFile(excel_path)

    _, ax = plt.subplots(figsize=(15, 15))

    for mmsi in mmsi_list:
        sheets_for_mmsi = [sheet_name for sheet_name in xl.sheet_names if str(mmsi) in sheet_name]

        for sheet_name in sheets_for_mmsi:
            trajectory_df = xl.parse(sheet_name)
            trajectory_df["date time utc"] = pd.to_datetime(
                trajectory_df["date time utc"], utc=True
            )
            trajectory_df = trajectory_df[
                (trajectory_df["date time utc"] >= pd.to_datetime(start_date, utc=True))
                & (trajectory_df["date time utc"] <= pd.to_datetime(end_date, utc=True))
            ]

            if not trajectory_df.empty:
                gdf = gpd.GeoDataFrame(
                    trajectory_df,
                    geometry=gpd.points_from_xy(
                        trajectory_df["longitude"], trajectory_df["latitude"]
                    ),
                )

                gdf.crs = "EPSG:4326"

                gdf = gdf.to_crs(epsg=3857)

                gdf.plot(ax=ax, marker="o", markersize=5, label=sheet_name, linewidth=0.1)

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)

    ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)

    ax.set_axis_off()

    plt.show()
