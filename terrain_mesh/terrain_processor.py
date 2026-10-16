"""Terrain data extraction and processing module.

This module handles extraction and preprocessing of Digital Elevation Model (DEM)
data from various formats (GeoTIFF, DAT, NetCDF) with support for rotation,
cropping, and coordinate transformations.
"""
import logging
from .config import TerrainConfig
from .utils import rotate_coordinates,smooth_terrain_for_cfd
from typing import Union, Tuple
from pathlib import Path
import numpy as np
import xarray as xr
import rasterio
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pyproj import Transformer
import warnings

# Same floor as the z0 field / inletFaceInfo (water); keeps ln(z0) finite.
Z0_MIN = 0.0002

logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)

# Constants
SQRT_2 = 1.4142135623730951  # Square root of 2 for rotation buffer calculation
NODATA_VALUE = -9999  # Standard no-data value for DAT files
UTM_ZONE_WIDTH = 6  # Width of UTM zones in degrees
WGS84_EPSG = 4326  # EPSG code for WGS84 coordinate system
UTM_NORTH_BASE = 32600  # Base EPSG for northern hemisphere UTM zones
UTM_SOUTH_BASE = 32700  # Base EPSG for southern hemisphere UTM zones


class TerrainProcessor:
    """Process and extract terrain elevation data from various raster formats.
    
    This class handles:
    - Loading DEM data from GeoTIFF, DAT, and NetCDF formats
    - Cropping terrain to specified region
    - Rotating terrain by specified angle
    - Coordinate transformations (lat/lon to UTM)
    - Terrain smoothing for CFD applications
    
    Attributes:
        centre_utm: UTM coordinates of terrain center (x, y)
        original_crs: Original coordinate reference system of input data
        expanded_bounds: Bounds of expanded region for rotation [left, bottom, right, top]
    """
    
    def __init__(self):
        self.centre_utm = None
        self.original_crs = None
        self.expanded_bounds = None
        self.utm_crs = None  # Auto-detected UTM CRS based on center coordinates
    
    def extract_rotated_terrain(
        self, dem_path: str, config: TerrainConfig
    ) -> Tuple[np.ndarray, float, object, CRS, Tuple[float, float], np.ndarray, Tuple[float, float]]:
        """Extract and process terrain elevation data.
        
        This method:
        1. Determines center coordinates (from config or metadata)
        2. Crops terrain to specified size
        3. Rotates terrain by specified angle
        4. Applies optional smoothing
        
        Args:
            dem_path: Path to DEM file (GeoTIFF, DAT, or NetCDF)
            config: TerrainConfig with extraction parameters
            
        Returns:
            Tuple containing:
            - elevation_data: 2D array of elevation values (meters)
            - min_elevation: Minimum terrain elevation across the domain (meters ASL)
            - transform: Affine transform for geospatial coordinates
            - crs: Coordinate reference system
            - pixel_res: Pixel resolution (x_res, y_res) in meters
            - crop_mask: Boolean mask indicating valid terrain region
            - center_utm: Center coordinates in UTM (x, y)
            
        Raises:
            FileNotFoundError: If DEM file doesn't exist
            ValueError: If crop region is outside raster bounds
        """
        # Resolve center lat/lon: use config values when provided, otherwise
        # auto-detect from the DEM file's own geographic extent.
        center_lat = config.center_lat
        center_lon = config.center_lon

        # For .dat files without explicit centre: derive UTM centre directly from
        # the file's x/y extents (deltax/2, deltay/2) instead of going through
        # lat/lon, since .dat files may use custom or local coordinate systems.
        _dat_centre_utm = None
        if (center_lat is None or center_lon is None) and Path(dem_path).suffix.lower() == '.dat':
            _dat_centre_utm = self._read_dat_centre_utm(dem_path)
            logger.debug(
                f"Auto-detected UTM centre from DAT extents: "
                f"x={_dat_centre_utm[0]:.1f}, y={_dat_centre_utm[1]:.1f}"
            )
        elif center_lat is None or center_lon is None:
            center_lat, center_lon = self._dem_centre_latlon(dem_path)
            logger.debug(f"Auto-detected centre from DEM: lat={center_lat:.6f}, lon={center_lon:.6f}")

        # Get center coordinates (from config or metadata)
        if config.center_coordinates:
            # User provided UTM coordinates directly
            center_utm = config.center_coordinates
        elif _dat_centre_utm is not None:
            # DAT file without lat/lon: use UTM centre read from extents
            center_utm = _dat_centre_utm
        else:
            # Load from metadata JSON if available
            metadata_path = Path(dem_path).with_suffix('.json')
            if metadata_path.exists():
                import json
                with open(metadata_path) as f:
                    metadata = json.load(f)
                    center_utm = tuple(metadata['center_utm'])
                    logger.debug(f"Loaded center UTM from metadata: {center_utm}")
            else:
                # Fallback: convert lat/lon to UTM
                logger.debug("No metadata found, converting lat/lon to UTM...")
                utm_crs = self.get_utm_crs(center_lon, center_lat)
                center_utm = self.latlon_to_utm(center_lat, center_lon, utm_crs)
        
        self.centre_utm = center_utm
        
        # Store the UTM CRS derived from config coordinates so format adapters
        # (DAT, NetCDF) use the correct zone for the site rather than a hardcoded one.
        # Only possible when lat/lon are known; otherwise the fallback inside the
        # format adapters (CRS.from_epsg(32610)) is used, which is harmless for
        # purely local coordinate systems.
        if center_lat is not None and center_lon is not None:
            self.utm_crs = self.get_utm_crs(center_lon, center_lat)
        
        # Crop using master function
        elevation_data, transform, crs, pixel_res, crop_mask = self.crop_and_rotate_raster(
            raster_path=dem_path,
            center_utm=center_utm,
            crop_size_km=config.crop_size_km,
            rotation_deg=config.rotation_deg
        )
        
        self.original_crs = crs
        
        # Apply smoothing if specified
        if config.smoothing_sigma > 0:
            elevation_data = smooth_terrain_for_cfd(
                elevation_data, 
                sigma=config.smoothing_sigma
            )
        
        min_elevation = np.nanmin(elevation_data)
        
        return elevation_data, min_elevation, transform, crs, pixel_res, crop_mask, center_utm

    def extract_rotated_rmap(self, rmap_path: str, config: TerrainConfig) -> Tuple[np.ndarray, object]:
        """Extract roughness map using same parameters as DEM.
        
        This method crops the roughness map to match the terrain extraction,
        ensuring spatial alignment for z0 field generation.
        
        Args:
            rmap_path: Path to roughness map file
            config: TerrainConfig with same parameters used for DEM
            
        Returns:
            Tuple of (roughness_data, transform)
            
        Raises:
            ValueError: If extract_rotated_terrain() hasn't been called first
        """
        if self.centre_utm is None:
            raise ValueError("Must call extract_rotated_terrain() before extract_rotated_rmap()")
        
        logger.debug("Cropping roughness map...")
        
        roughness_data, transform, _, _, _ = self.crop_and_rotate_raster(
            raster_path=rmap_path,
            center_utm=self.centre_utm,
            crop_size_km=config.crop_size_km,
            rotation_deg=config.rotation_deg
        )
        
        if config.roughness_smoothing_sigma > 0:
            if config.roughness_smoothing_space == "log":
                # Local geometric mean: smooth ln(z0), floored at the 0.0002 m
                # minimum applied downstream, then back-transform.
                roughness_data = np.exp(smooth_terrain_for_cfd(
                    np.log(np.maximum(roughness_data, Z0_MIN)),
                    sigma=config.roughness_smoothing_sigma
                ))
            else:
                roughness_data = smooth_terrain_for_cfd(
                    roughness_data,
                    sigma=config.roughness_smoothing_sigma
                )
        
        return roughness_data, transform
    
    def crop_and_rotate_raster(
        self, 
        raster_path: Union[str, Path],
        center_utm: Tuple[float, float],
        crop_size_km: float,
        rotation_deg: float = 0.0
    ) -> Tuple[np.ndarray, object, CRS, Tuple[float, float], np.ndarray]:
        """Master function for cropping and rotating any raster format.
        
        This function handles multiple raster formats (GeoTIFF, DAT, NetCDF) and
        applies rotation by first cropping an expanded region, then masking to
        the rotated rectangle.
        
        All inputs are assumed to be in UTM coordinates.
        
        Args:
            raster_path: Path to raster file (.tif, .dat, .nc)
            center_utm: (x, y) UTM coordinates of region center
            crop_size_km: Size of region to extract (kilometers)
            rotation_deg: Rotation angle clockwise from North (degrees)
        
        Returns:
            Tuple containing:
            - cropped_data: 2D array with rotated crop (NaN outside region)
            - transform: Affine transform for the cropped region
            - crs: Coordinate reference system
            - resolution: Pixel resolution (x_res, y_res) in meters
            - crop_mask: Boolean mask indicating valid region
            
        Raises:
            ValueError: If crop area is outside raster bounds
            ValueError: If raster format is not supported
        """
        raster_path = Path(raster_path)
        suffix = raster_path.suffix.lower()
        
        logger.debug(f"Processing {suffix} file: {raster_path.name}")
        
        crop_size_m = crop_size_km * 1000
        
        # Format-specific adaptation
        if suffix == '.dat':
            memfile = self._adapt_dat_to_rasterio(raster_path)
            with memfile.open() as src:
                return self._crop_raster_core(src, center_utm, crop_size_m, rotation_deg)
        
        elif suffix == '.nc':
            memfile = self._adapt_netcdf_to_rasterio(raster_path)
            with memfile.open() as src:
                return self._crop_raster_core(src, center_utm, crop_size_m, rotation_deg)
        
        elif suffix in ['.tif', '.tiff']:
            with rasterio.open(str(raster_path)) as src:
                if src.crs is not None and not src.crs.is_projected:
                    # Geographic CRS detected (e.g. WGS84 EPSG:4326).
                    # The crop logic works in UTM metres, so reproject first.
                    if self.utm_crs is None:
                        raise ValueError(
                            "Cannot reproject geographic GeoTIFF: UTM CRS has not "
                            "been determined yet. Call extract_rotated_terrain() "
                            "before processing roughness maps, or supply a GeoTIFF "
                            "that is already projected to UTM."
                        )
                    logger.debug(
                        f"Geographic CRS detected ({src.crs.to_string()}), "
                        f"reprojecting to {self.utm_crs.to_string()}..."
                    )
                    memfile = self._reproject_to_utm(src, self.utm_crs)
                    with memfile.open() as utm_src:
                        return self._crop_raster_core(utm_src, center_utm, crop_size_m, rotation_deg)
                else:
                    return self._crop_raster_core(src, center_utm, crop_size_m, rotation_deg)
        
        else:
            raise ValueError(f"Unsupported raster format: {suffix}")
    
    def _crop_raster_core(self, src, center_utm, crop_size_m, rotation_deg):
        """
        Core cropping logic - works for all formats (all assumed to be in UTM).
        
        Args:
            src: Open rasterio DatasetReader
            center_utm: (x, y) tuple in UTM coordinates
            crop_size_m: Crop size in meters
            rotation_deg: Rotation angle in degrees
        
        Returns:
            (cropped_data, transform, crs, resolution, crop_mask)
        """
        center_utm_x, center_utm_y = center_utm
        
        # Calculate expanded bounds for rotation
        buffer_size = crop_size_m * SQRT_2 / 2
        expanded_bounds = [
            center_utm_x - buffer_size,  # left
            center_utm_y - buffer_size,  # bottom
            center_utm_x + buffer_size,  # right
            center_utm_y + buffer_size   # top
        ]
        
        self.expanded_bounds = expanded_bounds
        
        logger.debug(f"Expanded bounds (UTM): {expanded_bounds}")
        
        # Convert to pixel coordinates
        left_px = int((expanded_bounds[0] - src.bounds.left) / src.res[0])
        right_px = int((expanded_bounds[2] - src.bounds.left) / src.res[0])
        bottom_px = int((src.bounds.top - expanded_bounds[3]) / src.res[1])
        top_px = int((src.bounds.top - expanded_bounds[1]) / src.res[1])
        
        # Clamp to bounds
        left_px = max(0, left_px)
        right_px = min(src.width, right_px)
        bottom_px = max(0, bottom_px)
        top_px = min(src.height, top_px)
        
        logger.debug(f"Pixel window: ({left_px}, {bottom_px}, {right_px}, {top_px})")
        
        # Extract window
        window = rasterio.windows.Window.from_slices(
            (bottom_px, top_px), (left_px, right_px)
        )
        expanded_data = src.read(1, window=window)
        
        if expanded_data.size == 0:
            raise ValueError("Crop area is outside raster bounds")
        
        # Calculate transform for extracted region
        expanded_transform = rasterio.windows.transform(window, src.transform)
        
        # Create coordinate grids
        nrows, ncols = expanded_data.shape
        x_coords = np.arange(ncols) * src.res[0] + expanded_transform.c
        y_coords = np.arange(nrows) * (-src.res[1]) + expanded_transform.f
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)
        
        # Create rotation mask
        logger.debug(f"Creating rotated crop mask (rotation: {rotation_deg}°)...")
        crop_mask = self.create_rotated_crop_mask(
            center_utm_x, center_utm_y, crop_size_m, rotation_deg, x_grid, y_grid
        )
        
        # Apply mask
        cropped_data = expanded_data.copy()
        cropped_data[~crop_mask] = np.nan
        
        logger.debug(f"Rotated crop: {np.sum(crop_mask)}/{crop_mask.size} valid pixels")
        
        return cropped_data, expanded_transform, src.crs, src.res, crop_mask
    
    #Adapting function for DAT file
    def _adapt_dat_to_rasterio(self, dat_path: Path):
        """
        Convert DAT file to rasterio MemoryFile.
        DAT files are already in UTM.
        """
        logger.debug(f"Adapting DAT file: {dat_path}")
        
        # Read DAT file
        with open(dat_path, 'r') as f:
            first_line = f.readline().strip()
            cols, rows = map(int, first_line.split())
        
        data = np.loadtxt(dat_path, skiprows=1)
        x, y, z = data[:, 0], data[:, 1], data[:, 2]
        
        # Handle no-data
        if np.any(z == NODATA_VALUE):
            z[z == NODATA_VALUE] = np.nan
        
        # Calculate bounds and resolution
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        x_res = (x_max - x_min) / (cols - 1)
        y_res = (y_max - y_min) / (rows - 1)
        
        # Reshape to grid
        try:
            elevation_grid = z.reshape(rows, cols)
        except ValueError:
            elevation_grid = z.reshape(cols, rows).T
        
        transform = from_bounds(x_min, y_min, x_max, y_max, cols, rows)
        
        # Use auto-detected UTM CRS derived from the site's center coordinates.
        # Falls back to UTM Zone 10N only when called without prior terrain extraction.
        utm_crs = self.utm_crs if self.utm_crs is not None else CRS.from_epsg(32610)
        
        memfile = MemoryFile()
        with memfile.open(
            driver='GTiff',
            height=rows,
            width=cols,
            count=1,
            dtype=elevation_grid.dtype,
            crs=utm_crs,
            transform=transform
        ) as dataset:
            dataset.write(elevation_grid, 1)
        
        return memfile
    
    #Adapting function for DAT file
    def _adapt_netcdf_to_rasterio(self, nc_path: Path):
        """
        Convert NetCDF file to rasterio MemoryFile.
        NC files are already in UTM with 2D coordinate arrays.
        """

        
        logger.debug(f"Adapting NetCDF file: {nc_path}")
        
        ds = xr.open_dataset(nc_path)
        
        # Extract data and coordinates
        z0_data = ds['z0'].values  # Assuming 'z0' variable
        x_2d = ds['x'].values      # 2D UTM x coordinates
        y_2d = ds['y'].values      # 2D UTM y coordinates
        
        # Calculate approximate bounds and resolution
        x_min, x_max = x_2d.min(), x_2d.max()
        y_min, y_max = y_2d.min(), y_2d.max()
        
        rows, cols = z0_data.shape
        
        transform = from_bounds(x_min, y_min, x_max, y_max, cols, rows)
        
        # Use auto-detected UTM CRS derived from the site's center coordinates.
        # Falls back to UTM Zone 10N only when called without prior terrain extraction.
        utm_crs = self.utm_crs if self.utm_crs is not None else CRS.from_epsg(32610)
        
        memfile = MemoryFile()
        with memfile.open(
            driver='GTiff',
            height=rows,
            width=cols,
            count=1,
            dtype=rasterio.float32,
            crs=utm_crs,
            transform=transform
        ) as dataset:
            dataset.write(z0_data.astype(np.float32), 1)
        
        ds.close()
        return memfile
    
    def _reproject_to_utm(self, src, target_crs: CRS) -> MemoryFile:
        """Reproject a rasterio dataset to a UTM CRS in memory.
        
        Used to transparently handle GeoTIFF files that arrive in a geographic
        CRS (e.g. WGS84 EPSG:4326) instead of a projected UTM CRS.
        
        Args:
            src: Open rasterio DatasetReader in any CRS
            target_crs: Target projected CRS (should be the site's UTM zone)
            
        Returns:
            MemoryFile containing the reprojected single-band raster
        """
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds
        )

        src_dtype = src.dtypes[0]

        # Preserve nodata from source; fall back to NaN for floating-point data
        nodata = src.nodata
        if nodata is None and np.issubdtype(np.dtype(src_dtype), np.floating):
            nodata = np.nan

        memfile = MemoryFile()
        with memfile.open(
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype=src_dtype,
            crs=target_crs,
            transform=transform,
            nodata=nodata,
        ) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=target_crs,
                resampling=Resampling.bilinear,
            )
        return memfile

    def _read_dat_centre_utm(self, dat_path) -> Tuple[float, float]:
        """Return the UTM centre of a DAT file derived from its x/y extents.

        Reads the header and coordinate columns without loading the full
        elevation array, then returns the midpoint of the bounding box.

        Args:
            dat_path: Path to the DAT file

        Returns:
            (centre_x, centre_y) in the file's native coordinate system
        """
        data = np.loadtxt(dat_path, skiprows=1, usecols=(0, 1))
        x, y = data[:, 0], data[:, 1]
        return x.min() / 2.0 + x.max() / 2.0, y.min() / 2.0 + y.max() / 2.0

    def _dem_centre_latlon(self, dem_path: str) -> Tuple[float, float]:
        """Read the geographic center of a GeoTIFF DEM from its own metadata.

        For GeoTIFFs with a geographic CRS (e.g. WGS84) the center is read
        directly from the bounding box. For GeoTIFFs with a projected CRS
        (e.g. UTM) the center is reverse-projected to WGS84 lat/lon.

        Args:
            dem_path: Path to a GeoTIFF (.tif / .tiff) file

        Returns:
            (latitude, longitude) of the file's geographic centre in decimal degrees

        Raises:
            ValueError: If the file is not a GeoTIFF, or has no embedded CRS
        """
        suffix = Path(dem_path).suffix.lower()
        if suffix not in ('.tif', '.tiff'):
            raise ValueError(
                "Auto-detection of centre coordinates is only supported for GeoTIFF "
                "files. Please specify center_lat and center_lon explicitly for "
                f"{suffix.upper()} files."
            )
        with rasterio.open(str(dem_path)) as src:
            if src.crs is None:
                raise ValueError(
                    "GeoTIFF has no embedded CRS. Cannot auto-detect centre. "
                    "Please specify center_lat and center_lon in the configuration."
                )
            bounds = src.bounds
            cx = (bounds.left + bounds.right) / 2
            cy = (bounds.bottom + bounds.top) / 2
            if src.crs.is_geographic:
                return cy, cx  # lat, lon
            # Projected CRS: reverse-project centre to WGS84
            transformer = Transformer.from_crs(
                src.crs, CRS.from_epsg(WGS84_EPSG), always_xy=True
            )
            lon, lat = transformer.transform(cx, cy)
            return lat, lon

    def get_utm_crs(self, longitude: float, latitude: float) -> CRS:
        """Determine the appropriate UTM CRS for given coordinates.
        
        UTM zones are 6 degrees wide, starting at -180 degrees longitude.
        Northern hemisphere uses EPSG codes 32601-32660.
        Southern hemisphere uses EPSG codes 32701-32760.
        
        Special handling:
        - Longitude 180° is clamped to zone 60 (same meridian as -180°).
        - Norway zone 32V exception (56°N–64°N, 3°E–12°E → zone 32 instead of 31).
        - Svalbard zone X exceptions (72°N–84°N → zones 31/33/35/37 only).
        - Polar regions (lat > 84°N or lat < -80°S) raise ValueError because UTM
          is not defined there.
        
        Args:
            longitude: Longitude in decimal degrees (-180 to 180)
            latitude: Latitude in decimal degrees (-90 to 90)
            
        Returns:
            rasterio CRS object for the appropriate UTM zone
            
        Raises:
            ValueError: If coordinates are in a polar region where UTM is undefined
        """
        # Reject polar regions where UTM is not defined
        if latitude > 84.0:
            raise ValueError(
                f"Latitude {latitude}° is above 84°N. UTM is not defined for polar "
                "regions. Use a polar stereographic projection instead."
            )
        if latitude < -80.0:
            raise ValueError(
                f"Latitude {latitude}° is south of 80°S. UTM is not defined for polar "
                "regions. Use a polar stereographic projection instead."
            )

        # Calculate base UTM zone.
        # The formula int((lon + 180) / 6) + 1 naturally gives zone 1 for
        # lon = -180 (same meridian as +180, i.e. the date line).
        # Clamping to 60 ensures lon = 180 also maps to zone 60 instead of
        # producing the non-existent zone 61.
        utm_zone = min(int((longitude + 180) / UTM_ZONE_WIDTH) + 1, 60)

        # Norway zone 32V exception (UTM standard §1.1):
        # In band V (56°N–64°N), the region 3°E–12°E uses zone 32 rather than
        # the standard split into zones 31 (0°–6°E) and 32 (6°–12°E).
        if 56.0 <= latitude < 64.0 and 3.0 <= longitude < 12.0:
            utm_zone = 32

        # Svalbard zone X exceptions (72°N–84°N):
        # Zones 32, 34, and 36 do not exist in this latitude band; instead the
        # adjacent odd zones are widened to 12° each.
        elif 72.0 <= latitude <= 84.0:
            if longitude < 9.0:
                utm_zone = 31
            elif longitude < 21.0:
                utm_zone = 33
            elif longitude < 33.0:
                utm_zone = 35
            elif longitude < 42.0:
                utm_zone = 37

        # Determine hemisphere
        if latitude >= 0:
            epsg_code = UTM_NORTH_BASE + utm_zone  # Northern hemisphere
        else:
            epsg_code = UTM_SOUTH_BASE + utm_zone  # Southern hemisphere
        
        return CRS.from_epsg(epsg_code)
    
    def latlon_to_utm(self, lat: float, lon: float, utm_crs: CRS) -> Tuple[float, float]:
        """Convert lat/lon coordinates to UTM coordinates.
        
        Args:
            lat: Latitude in decimal degrees
            lon: Longitude in decimal degrees
            utm_crs: Target UTM coordinate reference system
            
        Returns:
            Tuple of (utm_x, utm_y) coordinates in meters
        """
        # Create transformer from WGS84 to UTM
        transformer = Transformer.from_crs(
            CRS.from_epsg(WGS84_EPSG), utm_crs, always_xy=True
        )
        utm_x, utm_y = transformer.transform(lon, lat)
        return utm_x, utm_y
    
    def create_rotated_crop_mask(
        self, 
        center_x: float, 
        center_y: float, 
        crop_size_m: float, 
        rotation_deg: float, 
        x_coords: np.ndarray, 
        y_coords: np.ndarray
    ) -> np.ndarray:
        """Create a boolean mask for a rotated rectangular crop region.
        
        Args:
            center_x: X coordinate of region center (UTM meters)
            center_y: Y coordinate of region center (UTM meters)
            crop_size_m: Size of square region (meters)
            rotation_deg: Rotation angle clockwise from North (degrees)
            x_coords: 2D array of X coordinates
            y_coords: 2D array of Y coordinates
            
        Returns:
            Boolean mask where True indicates points inside rotated rectangle
        """
        half_size = crop_size_m / 2
        rel_x = x_coords - center_x
        rel_y = y_coords - center_y
        
        # Use helper with inverse rotation.
        # Coordinates here are UTM (y increases northward), so geographic=True.
        rotated_x, rotated_y = rotate_coordinates(rel_x, rel_y, 0, 0, rotation_deg, inverse=True, geographic=True)
        
        mask = ((np.abs(rotated_x) <= half_size) & (np.abs(rotated_y) <= half_size))
        return mask