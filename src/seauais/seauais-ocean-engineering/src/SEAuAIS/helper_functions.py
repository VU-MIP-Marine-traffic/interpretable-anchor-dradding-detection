"""Helper utilities for geospatial plotting, masking, and physical losses."""

import hashlib
import math
import os
from typing import Dict, List

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import LineCollection
from shapely.geometry import LineString, Point


def geoplot(
    plot_id: List[int], all_trajectories: Dict[int, dict], zoom: bool, color: str, label: str
) -> None:
    """
    A function for getting geoplots of trajectories.

    Parameters
    ----------
    plot_id : 'list'
        List of IDs. These are the IDs to plot from the trajectory dictionary.

    all_trajectories : 'dictionary'
        Dictionary of trajectories to plot.
        The IDs from plot_id will be indexed from the corresonding key index in this dictionary .

    zoom : 'bool'
        Decide wether to plot a zoomed ROI around the cables
        .
    color : 'string'
        Set the color of the plotted tracks.

    label : 'string
        Define the label for the plotted tracks.

    Returns
    ---------
    None
    """
    # Define the area polygon and transform it
    # Set the ROI
    if zoom is True:
        polygon_wkt = "POLYGON((14 77.6,    14 78.9,     6.9 78.9,      6.9 77.6,      14 77.6))"
    if zoom is False:
        polygon_wkt = (
            "POLYGON((17.16 76.7,    14 79.5,     6.9 79.5,      6.9 76.7,      17.16 76.7))"
        )
    area_polygon = gpd.GeoSeries.from_wkt([polygon_wkt])
    area_polygon.crs = "EPSG:4326"
    area_polygon = area_polygon.to_crs(epsg=3857)
    minx, miny, maxx, maxy = area_polygon.total_bounds

    # Prepare the plot
    fig, ax = plt.subplots(figsize=(15, 15))

    # Prepare a list for lines
    segments = []
    colors = []

    selected_entries = list(all_trajectories.items())
    for ID in plot_id:
        # Get latitude and longitude
        lat = selected_entries[ID][1]["lat"]
        lon = selected_entries[ID][1]["lon"]

        # Create GeoDataFrame for points and reproject once
        gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat))
        gdf.crs = "EPSG:4326"
        gdf = gdf.to_crs(epsg=3857)

        # Create LineString
        line = LineString(gdf.geometry.tolist())

        # Create segments
        coords = list(line.coords)
        for i in range(len(coords) - 1):
            seg = [coords[i], coords[i + 1]]
            segments.append(seg)
            colors.append((0, 0, 0, 1))  # Black color with varying alpha

            # Optionally calculate and set alpha based on position along the trajectory
            # alpha = 1 - (i / (len(coords) - 2))  # 1 at the start, 0 at the end
            # colors.append((0, 0, 0, alpha))  # Black color with varying alpha

    # Plot the tracks
    lc = LineCollection(segments, colors=color, linewidths=1.5, label=label, zorder=2)
    ax.add_collection(lc)

    # Set limits and add basemap
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron)

    cable1_coords = [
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

    cable2_coords = [
        (8.2, 77.6),
        (7.8, 77.75),
        (8.05, 78.2),
        (8.5, 78.25),
        (9.5, 78.3),
        (10, 78.25),
        (12.15, 78.02),
        (14.0, 78.12),
    ]

    # Convert the curved lines to the correct CRS (EPSG:3857)
    gdf_line1 = gpd.GeoDataFrame(geometry=[LineString(cable1_coords)], crs="EPSG:4326").to_crs(
        epsg=3857
    )
    gdf_line2 = gpd.GeoDataFrame(geometry=[LineString(cable2_coords)], crs="EPSG:4326").to_crs(
        epsg=3857
    )

    line1 = gdf_line1.geometry.iloc[0]
    line2 = gdf_line2.geometry.iloc[0]

    # Plot the curved lines
    ax.plot(
        *line1.xy,
        color="black",
        linestyle="dashed",
        linewidth=1.5,
        label="Twin Svalbard Undersea Cable System",
        alpha=0.75,
        zorder=1,
    )
    ax.plot(*line2.xy, color="black", linestyle="dashed", linewidth=1.5, alpha=0.75, zorder=1)

    ax.set_axis_off()
    ax.legend(framealpha=0.75, facecolor="lightgrey", fontsize=16)

    plt.savefig("./reports/figures/Geoplotcluster.pdf", bbox_inches="tight")


def min_len_track(all_trajectories: Dict[str, dict], min_length: int) -> Dict[str, dict]:
    """
    Function for filtering out any tracks below desired minimum length.

    Parameters
    ----------
    all_trajectories : 'dictionary'
        Dictionary of trajectories.

    min_length : 'int'
        The desired minimum track length.


    Returns
    ---------
    filtered_trajectories : 'dictionary'
        Dictionary of filtered trajectories.

    """
    # Finding trajectories with minimum length in number of points
    mask_valid = []
    len_valid = []
    for i, key in enumerate(all_trajectories.keys()):
        if len(all_trajectories[key]["lat"]) > min_length:
            mask_valid.append(i)
            len_valid.append(len(all_trajectories[key]["lat"]))
    # Convert dictionary keys to a list
    keys_list = list(all_trajectories.keys())
    # Create new dictionary with only the selected indices
    filtered_trajectories = {
        keys_list[i]: all_trajectories[keys_list[i]] for i in mask_valid if i < len(keys_list)
    }
    return filtered_trajectories


def delete_nan_ships(all_trajectories: Dict[str, dict], df_ships: pd.DataFrame) -> Dict[str, dict]:
    """
    Filter out trajectories with NaN 'General Type' from a DataFrame.

    Args:
        all_trajectories (dict): A dictionary containing ship trajectory data.
        df_ships (pd.DataFrame): A DataFrame containing ship information, including
            'mmsi' and 'General Type'.

    Returns:
        dict: A filtered dictionary of trajectories excluding those with NaN 'General Type'.
    """
    nan_ships = list(df_ships["mmsi"][df_ships["General Type"].isna()].values)
    all_trajectories_filtered = {
        key: instance
        for key, instance in all_trajectories.items()
        if instance.get("mmsi") not in nan_ships
    }
    dif = len(all_trajectories) - len(all_trajectories_filtered)
    print(
        f"Deleting {dif} NaN observations which is {dif/(dif+len(all_trajectories))*100:.02f}% of data"
    )
    return all_trajectories_filtered


def custom_mse_loss(x_hat: torch.Tensor, x_true: torch.Tensor) -> torch.Tensor:
    # Calculate MSE for each feature individually
    mse_per_feature = ((x_hat - x_true) ** 2).mean(
        dim=(0, 1)
    )  # Mean over batch and sequence length
    # Average the MSEs for all features
    loss = mse_per_feature.mean()
    return loss


class LandGridMask:
    def __init__(
        self,
        polygon_area: str,
        device: torch.device = torch.device("cpu"),
        grid_resolution: float = 0.001,
        ne_resolution: str = "10m",
        data_dir: str = os.getcwd(),
        use_cache: bool = True,
        n_decimals: int = 1,
    ):
        """
        Create a grid-based land mask for fast lookups

        Parameters
        ----------
        polygon_area : str
            WKT string of the polygon area to cover (e.g., "POLYGON((lon1 lat1, lon2 lat2, ...))")
        device : str
            Device to use for PyTorch operations (e.g., 'cpu', 'cuda')
        resolution : float
            Grid cell size in degrees (smaller = more accurate but uses more memory)
        data_dir : str
            Directory to save/load the grid cache
        use_cache : bool
            Whether to use cached grid data if available
        """

        poly = gpd.GeoSeries.from_wkt([polygon_area])
        lon_min, lat_min, lon_max, lat_max = poly.total_bounds

        # Round to one decimal
        lon_min = round(lon_min, n_decimals)
        lat_min = round(lat_min, n_decimals)
        lon_max = round(lon_max, n_decimals)
        lat_max = round(lat_max, n_decimals)
        print(f"Polygon area: {lon_min}, {lat_min}, {lon_max}, {lat_max}")

        self.lat_min = lat_min
        self.lat_max = lat_max
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.device = device
        self.grid_resolution = grid_resolution
        self.ne_resolution = ne_resolution
        self.data_dir = data_dir
        self.use_cache = use_cache

        # Calculate grid dimensions
        self.lat_cells = int((lat_max - lat_min) / self.grid_resolution) + 1
        self.lon_cells = int((lon_max - lon_min) / self.grid_resolution) + 1

        # Create the grid
        self.grid = self._load_or_create_grid()

        # Prepare the water map (smoothed version of the grid)
        self.water_map_smoothed = self._prepare_water_map().to(device)

    def _get_cache_filename(self) -> str:
        """Generate a unique cache filename based on grid parameters"""
        # Create a string representation of the grid parameters
        param_string = f"lat_{self.lat_min:.6f}_{self.lat_max:.6f}_lon_{self.lon_min:.6f}_{self.lon_max:.6f}_res_{self.grid_resolution:.6f}"

        # Create a hash for a shorter filename and to ensure uniqueness
        hash_id = hashlib.md5(param_string.encode()).hexdigest()[:12]

        # Create the full path
        os.makedirs(self.data_dir, exist_ok=True)
        return os.path.join(self.data_dir, f"land_grid_{hash_id}.npz")

    def _load_or_create_grid(self) -> np.ndarray:
        """Try to load the grid from cache, or create if not available"""
        if not self.use_cache:
            print("Cache disabled, creating new grid...")
            return self._create_grid()

        # Get the cache filename
        cache_file = self._get_cache_filename()

        # Check if the cache file exists
        if os.path.exists(cache_file):
            try:
                print(f"Loading land grid from cache: {cache_file}")
                data = np.load(cache_file)

                # Verify the grid parameters match
                if (
                    data["lat_min"] == self.lat_min
                    and data["lat_max"] == self.lat_max
                    and data["lon_min"] == self.lon_min
                    and data["lon_max"] == self.lon_max
                    and data["resolution"] == self.grid_resolution
                ):
                    print(
                        f"Grid loaded from cache: {data['grid'].shape}, {100*data['grid'].mean():.2f}% land"
                    )
                    return data["grid"]
                else:
                    print("Cache parameters don't match, creating new grid...")
            except Exception as e:
                print(f"Error loading cache: {e}, creating new grid...")
        else:
            print(f"Cache file not found: {cache_file}, creating new grid...")

        # Create new grid
        grid = self._create_grid()

        # Save to cache
        print(f"Saving grid to cache: {cache_file}")
        np.savez(
            cache_file,
            grid=grid,
            lat_min=self.lat_min,
            lat_max=self.lat_max,
            lon_min=self.lon_min,
            lon_max=self.lon_max,
            resolution=self.grid_resolution,
        )

        return grid

    # Function to load the raw land mask (used to create the grid)
    def _load_land_mask(self):
        """Load land polygon data"""
        try:
            import cartopy.io.shapereader as shpreader
            from shapely import prepare, unary_union
            from shapely.geometry import MultiPolygon, Polygon

            print(f"Loading land mask data at {self.ne_resolution} resolution...")
            land_shp = list(
                shpreader.Reader(
                    shpreader.natural_earth(
                        resolution=self.ne_resolution, category="physical", name="land"
                    )
                ).geometries()
            )

            # Extract all individual polygons
            polygons = []
            for geom in land_shp:
                if isinstance(geom, Polygon):
                    polygons.append(geom)
                elif isinstance(geom, MultiPolygon):
                    polygons.extend(list(geom.geoms))

            # Combine all polygons
            combined_land = unary_union(polygons)
            prepare(combined_land)
            print("Land mask loaded and prepared.")
            return combined_land
        except ImportError:
            print(
                "Warning: cartopy/shapely not available. Install with: pip install cartopy shapely"
            )
            return None

    def _create_grid(self):
        """Create the grid by checking if each cell center is on land"""
        # Load the land mask
        land_mask = self._load_land_mask()
        if land_mask is None:
            return np.zeros((self.lat_cells, self.lon_cells), dtype=bool)

        print(
            f"Creating land grid ({self.lat_cells}x{self.lon_cells}) for region: lat [{self.lat_min:.2f}, {self.lat_max:.2f}], lon [{self.lon_min:.2f}, {self.lon_max:.2f}]"
        )

        # Create coordinate arrays
        lat_values = np.linspace(self.lat_min, self.lat_max, self.lat_cells)
        lon_values = np.linspace(self.lon_min, self.lon_max, self.lon_cells)

        # Create empty grid
        grid = np.zeros((self.lat_cells, self.lon_cells), dtype=bool)

        # Process in batches for memory efficiency
        batch_size = 100000000

        print(f"Numer of lat: {self.lat_cells} and number of lon: {self.lon_cells}")
        # Process rows in batches
        for i in range(self.lat_cells):
            if i % 100 == 0:
                print(f"Processing row {i}/{self.lat_cells}...")

            lat = lat_values[i]

            # Process columns in batches
            for j_start in range(0, self.lon_cells, batch_size):
                j_end = min(j_start + batch_size, self.lon_cells)
                lon_batch = lon_values[j_start:j_end]

                # Create points for this batch
                points = [Point(lon, lat) for lon in lon_batch]

                # Check if points are on land
                for j_idx, point in enumerate(points):
                    j = j_start + j_idx
                    grid[i, j] = land_mask.contains(point)

        print(f"Grid created: {100*np.mean(grid):.2f}% land")
        return grid

        # --- New Methods for Differentiable Loss ---

    def _prepare_water_map(self) -> torch.Tensor:
        """
        Prepare a smoothed water map (water probability map).
        Converts the binary grid (land: True, water: False) into a torch tensor and then inverts it
        so water=1 and land=0. It then applies a fixed smoothing filter.
        """
        kernel_size = 3

        # Convert grid (numpy boolean) to a float tensor (1.0 for land, 0.0 for water)
        # Then invert: water = 1 - land.
        land_tensor = torch.tensor(self.grid.astype(float), device=self.device)
        water_map = 1.0 - land_tensor  # water: 1, land: 0

        # Add batch and channel dimensions: shape becomes (1, 1, H, W)
        water_map = water_map.unsqueeze(0).unsqueeze(0)

        # Create a fixed smoothing kernel.
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            device=self.device,
            dtype=land_tensor.dtype,
        )
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size)

        # Smooth the water map
        water_map_smoothed = torch.nn.functional.conv2d(
            water_map, kernel, padding=kernel_size // 2
        )
        return water_map_smoothed

    def calculate_land_loss(
        self, points: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Compute a differentiable loss that encourages points to be over water.

        Parameters
        ----------
        points : torch.Tensor
            Tensor of shape (B, 2) with real (lat, lon) coordinates.
        mask : torch.Tensor, optional
            A boolean tensor (shape: (B,)) indicating which points to consider.

        Returns
        -------
        loss : torch.Tensor
            Scalar loss computed via binary cross entropy between water probability and target 1.
        """
        points = points.reshape(-1, 2)
        B = points.shape[0]
        # Normalize decoded points to grid_sample coordinates (range [-1, 1])
        # x corresponds to longitude, y corresponds to latitude.
        x_norm = (points[:, 1] - self.lon_min) / (self.lon_max - self.lon_min) * 2 - 1
        y_norm = (points[:, 0] - self.lat_min) / (self.lat_max - self.lat_min) * 2 - 1
        grid = torch.stack((x_norm, y_norm), dim=-1).view(B, 1, 1, 2)

        water_map_smoothed = self.water_map_smoothed
        water_map_batch = water_map_smoothed.expand(B, -1, -1, -1)
        water_pred = torch.nn.functional.grid_sample(water_map_batch, grid, align_corners=True)

        # Target: water probability should be 1.
        target = torch.ones_like(water_pred)
        # If a mask is provided, compute loss only for selected points.
        if mask is not None:
            mask = mask.reshape(-1).bool()
            if mask.any() > 0:
                water_pred, target = water_pred[mask], target[mask]
            else:
                return torch.tensor(0.0, device=self.device)
        return torch.nn.functional.binary_cross_entropy(water_pred, target)

    def is_point_on_land(self, lat: float, lon: float) -> bool:
        """Check if a single point is on land using the grid"""
        # Convert to grid indices
        i = int((lat - self.lat_min) / self.grid_resolution)
        j = int((lon - self.lon_min) / self.grid_resolution)

        # Check if within grid bounds
        if (0 <= i < self.lat_cells) and (0 <= j < self.lon_cells):
            return self.grid[i, j]
        return False  # Points outside the grid are considered water


def pantype_kinematic_loss(
    pantypes: torch.Tensor,
    target_stds: torch.Tensor,
    LAND_GRID: LandGridMask,
    loss_weights: Dict[str, float],
    sample_interval: float = 2 * 60,
    min_speed: float = 0.514444,
    max_speed: float = 10.0,
) -> torch.Tensor:
    """
    Compute a physical consistency loss on the pantypes trajectories using torch.nn.functional.mse_loss.

    Parameters
    ----------
    pantypes : torch.Tensor
        Shape: (num_pantypes, traj_len, 4). The 4 features are
        [latitude (deg), longitude (deg), sog (m/s), cog (deg)].
    sample_interval : float
        Time delta in seconds between subsequent points.

    Returns
    -------
    torch.Tensor
        Scalar loss (mean squared error) aggregated over all pantypes and timesteps.
    """

    R = 6371000.0  # Earth's radius in meters

    # Current state: use all but the last timestep.
    curr = pantypes[:, :-1, :]  # Shape: (num_pantypes, traj_len-1, 4)

    # Ground truth for next (lat, lon): use timesteps 1: and select lat & lon.
    next_actual = pantypes[:, 1:, :2]  # Shape: (num_pantypes, traj_len-1, 2)

    lat = curr[..., 0]
    lon = curr[..., 1]
    sog = curr[..., 2] * 0.514444
    cog = curr[..., 3]

    # Compute the number of pantypes per class
    pantypes_per_class = pantypes.shape[0] // target_stds.shape[0]

    # Initialize penalty tensors with zeros
    phys_loss = torch.tensor(0.0, device=pantypes.device)
    land_loss = torch.tensor(0.0, device=pantypes.device)
    slow_loss = torch.tensor(0.0, device=pantypes.device)
    fast_loss = torch.tensor(0.0, device=pantypes.device)

    # Class-specific penalties
    class_proto_stds = []
    valid_classes = 0

    # Iterate over each class
    for c in range(target_stds.shape[0]):
        # Get pantypes for this class
        start_idx = c * pantypes_per_class
        end_idx = (c + 1) * pantypes_per_class
        class_protos = pantypes[start_idx:end_idx]
        class_lat = lat[start_idx:end_idx]
        class_lon = lon[start_idx:end_idx]
        class_sog = sog[start_idx:end_idx]
        class_cog = cog[start_idx:end_idx]

        class_next_actual = next_actual[start_idx:end_idx]

        # Check if this class has data (non-zero std)
        has_data = not torch.all(target_stds[c] == 0)

        if has_data:
            # Compute travel distance for each step.
            distance = class_sog * sample_interval  # (num_pantypes, traj_len-1)

            # Convert lat, lon, and bearing (cog) to radians.
            lat_rad = class_lat * math.pi / 180.0
            lon_rad = class_lon * math.pi / 180.0
            bearing_rad = class_cog * math.pi / 180.0

            # Compute predicted next latitude using spherical trigonometry.
            lat2 = torch.asin(
                torch.sin(lat_rad) * torch.cos(distance / R)
                + torch.cos(lat_rad) * torch.sin(distance / R) * torch.cos(bearing_rad)
            )

            # Compute predicted next longitude.
            lon2 = lon_rad + torch.atan2(
                torch.sin(bearing_rad) * torch.sin(distance / R) * torch.cos(lat_rad),
                torch.cos(distance / R) - torch.sin(lat_rad) * torch.sin(lat2),
            )

            # Convert predicted coordinates back to degrees.
            lat2_deg = lat2 * 180.0 / math.pi
            lon2_deg = lon2 * 180.0 / math.pi

            # Stack the predicted lat/lon to form a tensor with shape matching next_actual.
            pred_next = torch.stack(
                (lat2_deg, lon2_deg), dim=-1
            )  # Shape: (num_pantypes, traj_len-1, 2)

            # Use torch.nn.functional.mse_loss to compute the mean squared error.
            phys_loss += torch.nn.functional.mse_loss(
                pred_next, class_next_actual, reduction="mean"
            )  # / (pred_next != 0).sum()

            # Compute land loss using the gaussian-kernal smoothed land/water grid mask.
            land_loss += LAND_GRID.calculate_land_loss(class_protos[..., :2])

            # Only apply speed penalties for classes that have data.
            class_too_slow = torch.mean(
                torch.relu(min_speed - class_sog) ** 2
            )  # 0 if sog > min_speed
            class_too_fast = torch.mean(
                torch.relu(class_sog - max_speed) ** 2
            )  # 0 if sog < max_speed

            slow_loss += class_too_slow
            fast_loss += class_too_fast
            valid_classes += 1

        # Calculate std dev for lat/lon across these pantypes
        class_std = class_protos[:, :, :2].std(dim=(0, 1))  # Shape: (2,)
        class_proto_stds.append(class_std)

    # Normalize penalties by number of valid classes (with data)
    if valid_classes > 0:
        land_loss = land_loss / valid_classes
        phys_loss = phys_loss / valid_classes
        slow_loss = slow_loss / valid_classes
        fast_loss = fast_loss / valid_classes

    # Stack all class stds into a tensor
    proto_stds = torch.stack(class_proto_stds)  # Shape: (num_classes, 2)

    # For std matching loss, only consider classes with non-zero target_stds.
    # Create masks for valid classes (where target_stds > 0).
    valid_mask = torch.any(target_stds > 0, dim=1)

    if torch.any(valid_mask):
        # Only compute z-score loss for classes with data
        std_loss = torch.nn.functional.mse_loss(proto_stds[valid_mask], target_stds[valid_mask])
    else:
        # No classes have data, set std_loss to 0
        std_loss = torch.tensor(0.0, device=pantypes.device)

    return (
        loss_weights["L_phys"] * phys_loss
        + loss_weights["L_slow"] * slow_loss
        + loss_weights["L_fast"] * fast_loss
        + loss_weights["L_std"] * std_loss
        + loss_weights["L_land"] * land_loss
    )


# Vectorized version of the land loss function
# def pantype_kinematic_loss(pantypes, target_stds, LAND_GRID, loss_weights, sample_interval=2*60, min_speed=0.514444, max_speed=10.0):
#     """
#     Compute a physical consistency loss on the pantypes trajectories using torch.nn.functional.mse_loss.

#     Parameters
#     ----------
#     pantypes : torch.Tensor
#         Shape: (num_pantypes, traj_len, 4). The 4 features are
#         [latitude (deg), longitude (deg), sog (m/s), cog (deg)].
#     sample_interval : float
#         Time delta in seconds between subsequent points.

#     Returns
#     -------
#     torch.Tensor
#         Scalar loss (mean squared error) aggregated over all pantypes and timesteps.
#     """

#     num_classes = target_stds.size(0)
#     Protos_per_class = pantypes.size(0) // num_classes
#     # reshape to (C, Pp, T, 4)
#     protos = pantypes.view(num_classes, Protos_per_class, -1, 4)

#     # mask valid classes (non-zero std)
#     valid = target_stds.abs().sum(dim=1) > 0

#     if not valid.any():
#         return torch.tensor(0.0, device=pantypes.device)

#     # select only valid classes and drop last timestep
#     grp = protos[valid, :, :-1]        # (Cv, Pp, T-1, 4)
#     lat_rad   = grp[..., 0] * math.pi/180      # radians
#     lon_rad   = grp[..., 1] * math.pi/180      # radians
#     sog_ms = grp[..., 2] * 0.514444         # m/s
#     cog_rad  = grp[..., 3] * math.pi/180      # radians
#     next_gt   = protos[valid, :, 1:, :2]       # (Cv, Pp, T-1, 2)

#     # 1) Kinematic prediction (great‐circle)
#     dist_m = sog_ms * sample_interval
#     lat2 = torch.asin(
#         torch.sin(lat_rad) * torch.cos(dist_m/6371000) +
#         torch.cos(lat_rad) * torch.sin(dist_m/6371000) * torch.cos(cog_rad)
#     )
#     lon2 = lon_rad + torch.atan2(
#         torch.sin(cog_rad) * torch.sin(dist_m/6371000) * torch.cos(lat_rad),
#         torch.cos(dist_m/6371000) - torch.sin(lat_rad) * torch.sin(lat2)
#     )
#     pred_deg = torch.stack((lat2, lon2), dim=-1) * 180.0/math.pi
#     phys_loss = F.mse_loss(pred_deg, next_gt, reduction="mean")

#     # 2) Speed consistency
#     slow_loss = F.mse_loss(torch.relu(min_speed - sog_ms),
#                            torch.zeros_like(sog_ms),
#                            reduction="mean")
#     fast_loss = F.mse_loss(torch.relu(sog_ms - max_speed),
#                            torch.zeros_like(sog_ms),
#                            reduction="mean")

#     # 3) Std‐dev matching
#     stds = protos[..., :2].reshape(num_classes, -1, 2).std(dim=1)  # (num_classes,2)
#     std_loss = F.mse_loss(stds[valid], target_stds[valid], reduction="mean")

#     # 4) Differentiable land‐loss
#     pts = protos[valid, ..., :2].reshape(-1, 2)          # (N,2)
#     land_loss = LAND_GRID.calculate_land_loss(pts)

#     # weighted sum
#     return (
#         loss_weights['L_phys'] * phys_loss +
#         loss_weights['L_slow'] * slow_loss +
#         loss_weights['L_fast'] * fast_loss +
#         loss_weights['L_std']  * std_loss +
#         loss_weights['L_land'] * land_loss
#     )
