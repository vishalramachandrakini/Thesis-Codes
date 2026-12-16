"""
WATER-TAXI SIMULATION — BASE MODEL
==================================

Electric water-taxi fleet on the Rotterdam waterways, operated by an online
rolling-horizon dispatcher with a request lookahead and a battery-charging
policy.

This is the BASE model: every vessel carries one request at a time (no
pooling), idle vessels stay where they are (no repositioning) and no vessels
are taken out for ferry duty. Strategies can be added on top of it; the place
to do that is Section 12 (dispatch).


HOW THE FILE IS ORGANISED
-------------------------
  Section 1   Configuration ............... every tunable number lives here
  Section 2   Map: geometry ............... waterway polygon, stops, real-world scale
  Section 3   Map: network ................ H3 hexagon graph of navigable water
  Section 4   Map: travel matrices ........ shortest-path distance / time / energy
  Section 5   Map: infrastructure ......... stop names, berths, charger, fleet start
  Section 6   Map: build_map() ............ runs Sections 2-5, returns one dict
  Section 7   Demand: stop weights ........ where trips start and end
  Section 8   Demand: request generator ... when trips happen, group size, windows
  Section 9   Simulation: state objects ... Vessel, Request, ChargingStation
  Section 10  Simulation: charging policy . when and how vessels charge
  Section 11  Simulation: lookahead ....... which requests the dispatcher may see
  Section 12  Simulation: dispatch ........ feasibility check + assignment
  Section 13  Simulation: event updates ... move vessels and requests forward in time
  Section 14  Simulation: main loop ....... run_rolling_horizon()
  Section 15  Results ..................... KPIs and Excel export
  Section 16  Plots
  Section 17  Main


WHAT HAPPENS IN ONE EPOCH (every STEP_MINUTES)
----------------------------------------------
  1. advance_events()          finish pickups, drop-offs and charging that are due
  2. reveal_requests()         requests that became known turn "pending"
  3. expire_requests()         pending requests whose pickup window passed are lost
  4. apply_charging_policy()   idle vessels with a low battery go to the charger
  5. build_candidates()        every feasible (idle vessel, visible request) pair
  6. assign_requests()         one request per vessel, maximise requests served
  7. commit_assignment()       update vessel and request states
  8. log the epoch


STATUS VALUES
-------------
  Request:  unrevealed -> pending -> assigned -> onboard -> served
                                  \-> expired
  Vessel:   idle -> to_pickup -> serving -> idle
            idle -> to_charger -> queued (only if all slots busy) -> charging -> idle


UNITS
-----
  time      minutes after 07:00 (t = 0 is 07:00, t = 1020 is midnight)
  distance  metres
  energy    kWh
  battery   state of charge (SOC) in percent of capacity


INPUT FILES (in BASE_DIR)
-------------------------
  outline.xlsx       x/y polygon of the outer waterway boundary
  island.xlsx        x/y polygon(s) of land inside the waterway
  residential.xlsx   x, y, name of residential stops
  commercial.xlsx    x, y, name of commercial stops

Required packages: numpy, pandas, matplotlib, networkx, pyproj, scipy, h3, openpyxl
"""

import os
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.path import Path
import networkx as nx
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

try:
    import h3
except ImportError:
    h3 = None

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)


# ============================================================================
# SECTION 1 — CONFIGURATION
# ============================================================================

# ---- 1.1 Files -------------------------------------------------------------
BASE_DIR   = r"C:\Users\visha\Desktop\test_claude\smaller map"
OUTPUT_DIR = os.path.join(BASE_DIR, "base_model_outputs")

OUTER_XLSX       = os.path.join(BASE_DIR, "outline.xlsx")
INNER_XLSX_LIST  = [os.path.join(BASE_DIR, "island.xlsx")]
RESIDENTIAL_XLSX = os.path.join(BASE_DIR, "residential.xlsx")
COMMERCIAL_XLSX  = os.path.join(BASE_DIR, "commercial.xlsx")

# ---- 1.2 Map and network ---------------------------------------------------
H3_RESOLUTION     = 11     # hexagon size of the water network (11 ~ 25 m edge)
GRID_SNAP_SPACING = 1.0    # grid spacing (map units) used to snap stops into water

# Real-world bounding box of the map (lon/lat). Used to convert map units to metres.
WEST_LON  = 4.3620272732727585
EAST_LON  = 4.549665980107363
SOUTH_LAT = 51.87110287595357
NORTH_LAT = 51.92201105558931
WATERWAY_CENTER_LAT = (SOUTH_LAT + NORTH_LAT) / 2
WATERWAY_CENTER_LON = (WEST_LON + EAST_LON) / 2

# Routed distances are inflated by 10% to account for non-ideal sailing lines.
# Time and energy are derived from distance, so they are inflated too.
DISTANCE_REALISM_FACTOR = 1.10
COST_PER_METER = 0.02

# Filled in by setup_real_distance_calibration(); do not edit by hand.
METERS_PER_UNIT_X = None
METERS_PER_UNIT_Y = None
METERS_PER_UNIT   = None

# ---- 1.3 Fleet -------------------------------------------------------------
VESSEL_SPECS = {
    "AirHull": {
        "battery_kwh": 158.0,
        "speed_m_per_min": 617,        # ~37 km/h
        "energy_per_meter": 0.004184,  # kWh per metre sailed
    },
}
DEFAULT_VESSEL_TYPE = "AirHull"

NUM_VESSELS                     = 9
START_VESSELS_AT_CENTRAL_STOPS  = True   # False = random start stops (seeded)
ALLOW_MULTIPLE_VESSELS_PER_STOP = False
RANDOM_SEED_FLEET               = 42
MAX_PASSENGERS_PER_BOAT         = 12

# ---- 1.4 Battery and charging policy ---------------------------------------
INITIAL_SOC_PERCENT        = 100.0
MIN_SOC_RESERVE_PERCENT    = 10.0    # hard floor: SOC may never drop below this

CRITICAL_SOC_PERCENT       = 20.0    # at or below this: always go charge
CHARGE_TRIGGER_SOC_PERCENT = 20.0    # at or below this: charge if nothing is waiting
CHARGE_TARGET_SOC_PERCENT  = 100.0   # charge up to this level
CHARGER_SAFETY_MARGIN_KWH  = 4.0     # extra buffer on top of "energy to reach charger"
TRIP_ENERGY_MARGIN_KWH     = 1.0     # buffer when accepting a trip

CHARGER_STOP_NAME          = "Hotel New York"
CHARGER_SLOTS_PER_STATION  = 3
CHARGING_POWER_KWH_PER_MIN = 269.0 / 60.0   # 269 kW charger
CHARGER_SETUP_TIME_MIN     = 3.0            # mooring + plugging in

# ---- 1.5 Stops and berths --------------------------------------------------
DEFAULT_STOP_BERTH_CAPACITY = 1
STOP_BERTH_CAPACITY_BY_NAME = {
    "Hotel New York": 6,
    "Centrum": 3,
    "RDM": 3,
    "SS Rotterdam": 2,
    "Euromast": 2,
    "Boompjes": 2,
}
SPATIAL_ZONES_ENABLED = True
SPATIAL_ZONE_NAMES    = ["Left", "Middle", "Right"]   # x-coordinate thirds

# ---- 1.6 Demand: volume per day --------------------------------------------
DAYS = ["Monday", "Wednesday", "Saturday"]
REQUEST_SEEDS = [123]

DAILY_DEMAND = {"Monday": 150, "Wednesday": 500, "Saturday": 1000}

# Part of the daily demand that travels by ferry; it is removed from taxi demand.
FERRY_DEMAND_SHARE_BY_DAY = {"Monday": 0.20, "Wednesday": 0.20, "Saturday": 0.25}

PREBOOKED_SHARE = 0.30   # known at the start of the day; the rest is on-demand

# ---- 1.7 Demand: timing ----------------------------------------------------
DAY_START_HOUR          = 7
REQUEST_HORIZON_MINUTES = 1020     # last request at midnight
ONDEMAND_ADVANCE_MIN    = 30.0     # on-demand request appears 30 min before pickup
PICKUP_WINDOW_MIN       = 15.0     # pickup allowed in [desired, desired + 15]

BOARDING_TIME_MIN  = 3.0
ALIGHTING_TIME_MIN = 3.0

# Time-of-day profile: three Gaussian peaks plus a small flat base.
MORNING_START_MIN, MORNING_END_MIN = 0, 180      # 07:00-10:00
MIDDAY_START_MIN,  MIDDAY_END_MIN  = 180, 405    # 10:00-13:45
EVENING_START_MIN, EVENING_END_MIN = 405, 1020   # 13:45-00:00

MORNING_PEAK_MIN, MORNING_SIGMA_MIN, MORNING_SHARE = 105, 70, 0.22    # ~08:45
MIDDAY_PEAK_MIN,  MIDDAY_SIGMA_MIN,  MIDDAY_SHARE  = 330, 120, 0.18   # ~12:30
EVENING_PEAK_MIN, EVENING_SIGMA_MIN, EVENING_SHARE = 660, 130, 0.40   # ~18:00
TIME_PROFILE_BASE_WEIGHT = 0.02

# ---- 1.8 Demand: group size (Gaussian over 1..5, peak 3) -------------------
PAX_MIN, PAX_MAX, PAX_PEAK, PAX_SIGMA = 1, 5, 3, 1.0

# ---- 1.9 Demand: origin-destination choice ---------------------------------
MAX_REASONABLE_TRIP_MIN = 15.0     # longer trips are never generated
TRAVEL_TIME_DECAY_BETA  = 0.06     # P(i,j) ~ exp(-beta * travel_time)

ENABLE_CITY_CENTRE_WEIGHTING = True
CITY_CENTRE_WEIGHT_STRENGTH  = 4.0
MIN_STOP_WEIGHT              = 0.05
COMMERCIAL_CITY_MULTIPLIER   = 3.0
RESIDENTIAL_BASE_MULTIPLIER  = 3.0

# Company input (Watertaxi Rotterdam): 60% of rides in the centre,
# half of those at five main jetties.
USE_COMPANY_STOP_WEIGHTS           = True
CITY_CENTRE_RIDE_SHARE             = 0.60
TOP_CITY_JETTY_SHARE_WITHIN_CENTRE = 0.50
POPULAR_STOP_MULTIPLIER            = 2.0
TOP_CITY_JETTY_NAMES    = ["Hotel New York", "Centrum", "SS Rotterdam", "Euromast", "Boompjes"]
WEST_POPULAR_STOP_NAMES = ["RDM", "Delfshaven"]
EAST_POPULAR_STOP_NAMES = ["Oostplein", "Feyenoord"]

# Only used when ENABLE_CITY_CENTRE_WEIGHTING = False (simpler zone-biased OD)
ZONE_BIAS_STRENGTH    = 0.9
SHORT_TRIP_TARGET_MIN = 5.0
SHORT_TRIP_WEIGHT     = 0.95
LONG_TRIP_WEIGHT      = 0.05

# Trips whose energy (+ reaching the charger afterwards) exceeds this are not generated.
MAX_REQUEST_ENERGY_KWH = 158.0

# ---- 1.10 Rolling horizon and lookahead ------------------------------------
STEP_MINUTES               = 0.5     # one epoch = 30 seconds
SERVICE_HORIZON_BUFFER_MIN = 180     # keep simulating after the last request

ONDEMAND_LOOKAHEAD_MIN  = 15.0   # dispatcher sees on-demand requests up to 15 min before pickup
PREBOOKED_LOOKAHEAD_MIN = 15.0   # prebooked requests are released 15 min before pickup

# ---- 1.11 Output -----------------------------------------------------------
MAKE_PLOTS            = False
SAVE_VESSEL_HISTORY   = True     # SOC/status of every vessel at every epoch
PRINT_EVERY_MIN       = 100      # progress print interval during a run


# ============================================================================
# SECTION 2 — MAP: GEOMETRY
# Loading the waterway polygon and stops, and converting map units to metres.
# ============================================================================

def load_xy_excel(filepath):
    """
    Load x/y coordinates from an Excel file.

    Accepts files with x/y headers, headers that contain "x"/"y", or no headers
    (then the first two columns are used). Returns (Nx2 array, raw dataframe).
    """
    df = pd.read_excel(filepath)
    df.columns = [str(c).strip() for c in df.columns]
    lower_cols = {c.lower(): c for c in df.columns}

    if "x" in lower_cols and "y" in lower_cols:
        xy = df[[lower_cols["x"], lower_cols["y"]]].copy()
    elif any("x" in c.lower() for c in df.columns) and any("y" in c.lower() for c in df.columns):
        x_col = [c for c in df.columns if "x" in c.lower()][0]
        y_col = [c for c in df.columns if "y" in c.lower()][0]
        xy = df[[x_col, y_col]].copy()
    else:
        df = pd.read_excel(filepath, header=None)
        xy = df.iloc[:, :2].copy()

    xy = xy.apply(pd.to_numeric, errors="coerce").dropna()
    if xy.empty:
        raise ValueError(f"No numeric x/y coordinates found in {filepath}. Columns: {list(df.columns)}")

    return xy.values.astype(float), df


def load_xy_excel_with_names(filepath, default_zone=None):
    """Load x, y and (optional) Name column. Missing names become '<zone>_stop_<i>'."""
    df = pd.read_excel(filepath)
    df.columns = [str(c).strip() for c in df.columns]
    lower_cols = {c.lower(): c for c in df.columns}

    x_col = lower_cols.get("x", df.columns[0])
    y_col = lower_cols.get("y", df.columns[1])

    if "name" in lower_cols:
        names = df[lower_cols["name"]].astype(str).str.strip()
    else:
        names = [f"{default_zone}_stop_{i}" for i in range(len(df))]

    out = pd.DataFrame({
        "x": pd.to_numeric(df[x_col], errors="coerce"),
        "y": pd.to_numeric(df[y_col], errors="coerce"),
        "Name": names,
    }).dropna(subset=["x", "y"]).reset_index(drop=True)

    if default_zone is not None:
        out["SourceZone"] = default_zone
    return out


def load_stops_from_res_com(residential_path, commercial_path):
    """All stops as one array, plus a matching array of 'residential'/'commercial' labels."""
    res = load_xy_excel(residential_path)[0]
    com = load_xy_excel(commercial_path)[0]
    all_stops = np.vstack([res, com])
    zones = np.array(["residential"] * len(res) + ["commercial"] * len(com), dtype=object)
    return all_stops, zones


def ensure_closed(poly):
    """Make sure the last polygon point equals the first."""
    if not np.allclose(poly[0], poly[-1]):
        poly = np.vstack([poly, poly[0]])
    return poly


def setup_real_distance_calibration(outer):
    """
    Compute metres-per-map-unit in x and y.

    The real-world lon/lat bounding box (Section 1.2) is projected to the Dutch
    RD New grid (EPSG:28992, metres) and compared with the map extent.
    Sets the global METERS_PER_UNIT_X / _Y / METERS_PER_UNIT.
    """
    global METERS_PER_UNIT_X, METERS_PER_UNIT_Y, METERS_PER_UNIT

    map_width_units  = outer[:, 0].max() - outer[:, 0].min()
    map_height_units = outer[:, 1].max() - outer[:, 1].min()

    to_rd = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    x_ws, y_ws = to_rd.transform(WEST_LON, SOUTH_LAT)
    x_es, y_es = to_rd.transform(EAST_LON, SOUTH_LAT)
    x_wn, y_wn = to_rd.transform(WEST_LON, NORTH_LAT)
    x_en, y_en = to_rd.transform(EAST_LON, NORTH_LAT)

    real_width_m  = 0.5 * (np.hypot(x_es - x_ws, y_es - y_ws) + np.hypot(x_en - x_wn, y_en - y_wn))
    real_height_m = 0.5 * (np.hypot(x_wn - x_ws, y_wn - y_ws) + np.hypot(x_en - x_es, y_en - y_es))

    METERS_PER_UNIT_X = real_width_m / map_width_units
    METERS_PER_UNIT_Y = real_height_m / map_height_units
    METERS_PER_UNIT   = 0.5 * (METERS_PER_UNIT_X + METERS_PER_UNIT_Y)

    print("\nREAL DISTANCE CALIBRATION")
    print(f"  Real width x height : {real_width_m / 1000:.3f} km x {real_height_m / 1000:.3f} km")
    print(f"  Metres per unit x/y : {METERS_PER_UNIT_X:.4f} / {METERS_PER_UNIT_Y:.4f}")


def real_map_distance_m(p1, p2):
    """Straight-line distance in metres between two map points."""
    if METERS_PER_UNIT_X is None:
        raise RuntimeError("Call setup_real_distance_calibration(outer) first.")
    dx_m = (float(p2[0]) - float(p1[0])) * METERS_PER_UNIT_X
    dy_m = (float(p2[1]) - float(p1[1])) * METERS_PER_UNIT_Y
    return float(np.hypot(dx_m, dy_m))


def points_in_waterway(points, outer, holes):
    """Boolean mask: True where a point is inside the outer polygon and outside all islands."""
    inside = Path(outer).contains_points(points)
    for h in holes:
        inside &= ~Path(h).contains_points(points)
    return inside


def build_waterway_grid_points(outer, holes, spacing=1.0):
    """Regular grid over the map; returns (all grid points, grid points that are in water)."""
    xs_all = [outer[:, 0]] + [h[:, 0] for h in holes]
    ys_all = [outer[:, 1]] + [h[:, 1] for h in holes]
    xs = np.arange(min(x.min() for x in xs_all), max(x.max() for x in xs_all) + spacing, spacing)
    ys = np.arange(min(y.min() for y in ys_all), max(y.max() for y in ys_all) + spacing, spacing)
    grid = np.array([[x, y] for x in xs for y in ys])
    return grid, grid[points_in_waterway(grid, outer, holes)]


def snap_to_waterway(points, valid_grid):
    """Move each point to the nearest in-water grid point."""
    return np.array([valid_grid[np.linalg.norm(valid_grid - p, axis=1).argmin()] for p in points])


# ============================================================================
# SECTION 3 — MAP: NETWORK
# The water area is covered with H3 hexagons. Hexagon centres are nodes;
# neighbouring hexagons are linked unless the straight line crosses land.
# Stops are then connected to their nearest hexagon centres.
# ============================================================================

def xy_to_latlon(xy_coords, center_lat, center_lon, xy_bounds):
    """Map x/y -> approximate lat/lon around the map centre (equirectangular)."""
    x_min, x_max, y_min, y_max = xy_bounds
    x_offset_km = (xy_coords[:, 0] - (x_min + x_max) / 2) * METERS_PER_UNIT_X / 1000.0
    y_offset_km = (xy_coords[:, 1] - (y_min + y_max) / 2) * METERS_PER_UNIT_Y / 1000.0
    lat = center_lat + y_offset_km / 111.0
    lon = center_lon + x_offset_km / (111.0 * np.cos(np.radians(center_lat)))
    return np.column_stack([lat, lon])


def latlon_to_xy(latlng_array, center_lat, center_lon, xy_bounds):
    """Inverse of xy_to_latlon()."""
    x_min, x_max, y_min, y_max = xy_bounds
    y_offset_km = (latlng_array[:, 0] - center_lat) * 111.0
    x_offset_km = (latlng_array[:, 1] - center_lon) * 111.0 * np.cos(np.radians(center_lat))
    x = (x_min + x_max) / 2 + x_offset_km * 1000.0 / METERS_PER_UNIT_X
    y = (y_min + y_max) / 2 + y_offset_km * 1000.0 / METERS_PER_UNIT_Y
    return np.column_stack([x, y])


def line_crosses_land(p1, p2, outer, holes, n_samples=60):
    """True if any of n_samples points on the segment p1-p2 lies on land."""
    t = np.linspace(0, 1, n_samples)
    line_points = np.array([(1 - ti) * p1 + ti * p2 for ti in t])
    return not np.all(points_in_waterway(line_points, outer, holes))


def generate_h3_hexagons(outer, holes, h3_resolution, center_lat, center_lon):
    """
    Return {h3_index: {"center_xy", "boundary_xy", "lat", "lon"}} for every
    hexagon whose centre lies in water.
    """
    if h3 is None:
        raise ImportError("Install H3 with: pip install h3")

    print(f"\n[H3] Generating hexagons at resolution {h3_resolution}...")
    x_min, x_max = outer[:, 0].min(), outer[:, 0].max()
    y_min, y_max = outer[:, 1].min(), outer[:, 1].max()
    xy_bounds = (x_min, x_max, y_min, y_max)

    # Sample the water area densely and collect the hexagons that are hit.
    xx, yy = np.meshgrid(np.arange(x_min, x_max + 1.0, 1.0), np.arange(y_min, y_max + 1.0, 1.0))
    sample_xy = np.column_stack([xx.ravel(), yy.ravel()])
    sample_xy = sample_xy[points_in_waterway(sample_xy, outer, holes)]
    sample_latlon = xy_to_latlon(sample_xy, center_lat, center_lon, xy_bounds)

    # h3 v4 uses latlng_to_cell / cell_to_latlng / cell_to_boundary; v3 used the older names.
    h3_cells = set()
    for lat, lon in sample_latlon:
        try:
            h3_cells.add(h3.latlng_to_cell(lat, lon, h3_resolution))
        except AttributeError:
            h3_cells.add(h3.geo_to_h3(lat, lon, h3_resolution))

    hexagons = {}
    for cell in h3_cells:
        try:
            lat, lon = h3.cell_to_latlng(cell)
            boundary_latlon = h3.cell_to_boundary(cell)
        except AttributeError:
            lat, lon = h3.h3_to_geo(cell)
            boundary_latlon = h3.h3_to_geo_boundary(cell)

        center_xy = latlon_to_xy(np.array([[lat, lon]]), center_lat, center_lon, xy_bounds)[0]
        if not points_in_waterway(center_xy.reshape(1, 2), outer, holes)[0]:
            continue   # keep only hexagons whose centre is in water

        hexagons[cell] = {
            "center_xy": center_xy,
            "boundary_xy": latlon_to_xy(np.array(boundary_latlon), center_lat, center_lon, xy_bounds),
            "lat": lat,
            "lon": lon,
        }

    print(f"[H3]   {len(hexagons)} hexagons in water")
    return hexagons


def build_h3_network(hexagons, outer, holes):
    """Graph with one node per hexagon; edges between neighbours, weight = metres."""
    G = nx.Graph()
    for cell, data in hexagons.items():
        G.add_node(cell, pos=tuple(data["center_xy"]), kind="h3")

    added = removed = 0
    for cell in hexagons:
        try:
            neighbours = h3.grid_disk(cell, 1)
        except AttributeError:
            neighbours = h3.k_ring(cell, 1)

        for nb in neighbours:
            if nb == cell or nb not in hexagons or G.has_edge(cell, nb):
                continue
            p1, p2 = hexagons[cell]["center_xy"], hexagons[nb]["center_xy"]
            if line_crosses_land(p1, p2, outer, holes):
                removed += 1
                continue
            G.add_edge(cell, nb, weight=real_map_distance_m(p1, p2))
            added += 1

    print(f"[H3]   Nodes {G.number_of_nodes()}, links {added}, links removed (land) {removed}, "
          f"components {nx.number_connected_components(G)}")
    return G


def attach_stops(G, stops, k=5, max_d=10.0):
    """
    Add every stop as node 's_<i>' and connect it to up to k hexagon centres
    within max_d map units. A stop with no hexagon in range is connected to
    its single nearest hexagon.
    """
    hex_nodes = [n for n in G.nodes if G.nodes[n].get("kind") == "h3"]
    hex_pos = np.array([G.nodes[n]["pos"] for n in hex_nodes])
    tree = cKDTree(hex_pos)

    names = []
    for i, stop in enumerate(stops):
        sn = f"s_{i}"
        names.append(sn)
        G.add_node(sn, pos=tuple(stop), kind="stop")

        dists, idxs = tree.query(stop, k=min(k, len(hex_nodes)))
        dists, idxs = np.atleast_1d(dists), np.atleast_1d(idxs)

        attached = 0
        for d, idx in zip(dists, idxs):
            if d > max_d:
                continue
            hn = hex_nodes[int(idx)]
            G.add_edge(sn, hn, weight=real_map_distance_m(stop, G.nodes[hn]["pos"]))
            attached += 1

        if attached == 0:
            hn = hex_nodes[int(tree.query(stop, k=1)[1])]
            G.add_edge(sn, hn, weight=real_map_distance_m(stop, G.nodes[hn]["pos"]))

    return G, names


def keep_components_with_stops(G):
    """Remove graph components that contain no stop (isolated patches of water)."""
    G_clean = G.copy()
    for comp in list(nx.connected_components(G_clean)):
        if not any(isinstance(n, str) and n.startswith("s_") for n in comp):
            G_clean.remove_nodes_from(comp)
    return G_clean


# ============================================================================
# SECTION 4 — MAP: TRAVEL MATRICES
# ============================================================================

def compute_od_matrices_by_vessel_type(G, stop_names, vessel_specs):
    """
    Shortest-path matrices between all stops, per vessel type.

    Returns {vessel_type: (D, T, E, C)} with
        D distance [m]  (already multiplied by DISTANCE_REALISM_FACTOR)
        T time [min]    = D / speed
        E energy [kWh]  = D * energy_per_meter
        C cost          = D * COST_PER_METER
    Unreachable pairs are np.inf.
    """
    n = len(stop_names)

    # Shortest paths do not depend on vessel type: compute them once.
    D = np.full((n, n), np.inf)
    for i, src in enumerate(stop_names):
        lengths = nx.single_source_dijkstra_path_length(G, src, weight="weight")
        for j, dst in enumerate(stop_names):
            if dst in lengths:
                D[i, j] = float(lengths[dst]) * DISTANCE_REALISM_FACTOR

    od_by_type = {}
    for vtype, spec in vessel_specs.items():
        T = D / spec["speed_m_per_min"]
        E = D * spec["energy_per_meter"]
        C = D * COST_PER_METER
        od_by_type[vtype] = (D.copy(), T, E, C)
    return od_by_type


# ============================================================================
# SECTION 5 — MAP: INFRASTRUCTURE
# Stop names, berth capacity, spatial zones, charger, vessel start positions.
# ============================================================================

def build_final_stops_df_with_names(final_stops, residential_df, commercial_df):
    """Give each final stop the name of the nearest original named point."""
    source_df = pd.concat([residential_df, commercial_df], ignore_index=True)
    tree = cKDTree(source_df[["x", "y"]].to_numpy(dtype=float))
    dists, idxs = tree.query(final_stops, k=1)

    stops_df = pd.DataFrame({
        "StopID": np.arange(len(final_stops)),
        "x": final_stops[:, 0],
        "y": final_stops[:, 1],
        "Name": source_df.iloc[idxs]["Name"].astype(str).values,
        "MatchedSourceZone": source_df.iloc[idxs]["SourceZone"].astype(str).values,
        "NameMatchDistance": dists,
    })

    # Make duplicate names unique by appending the StopID.
    dup = stops_df["Name"].duplicated(keep=False)
    stops_df.loc[dup, "Name"] = stops_df.loc[dup, "Name"] + "_" + stops_df.loc[dup, "StopID"].astype(str)
    return stops_df


def build_stop_berth_capacity(stops_df):
    """Number of vessels that can moor at each stop at the same time."""
    capacity = np.full(len(stops_df), DEFAULT_STOP_BERTH_CAPACITY, dtype=int)
    for i, name in enumerate(stops_df["Name"].astype(str).str.strip()):
        capacity[i] = STOP_BERTH_CAPACITY_BY_NAME.get(name, capacity[i])
    return capacity


def assign_spatial_zone(final_stops, boundaries, names):
    """Label each stop by x-coordinate: x < boundaries[0] -> names[0], etc."""
    zones = np.array([names[-1]] * len(final_stops), dtype=object)
    for i, pt in enumerate(final_stops):
        for b_idx, boundary in enumerate(boundaries):
            if pt[0] < boundary:
                zones[i] = names[b_idx]
                break
    return zones


def map_stops_to_components(stop_ids, components):
    """Graph-component index of every stop (stops in different components cannot reach each other)."""
    node_to_comp = {node: cid for cid, comp in enumerate(components) for node in comp}
    return np.array([node_to_comp[f"s_{int(s)}"] for s in stop_ids], dtype=int)


def place_charger_at_stop_name(final_stops, stops_df, components, stop_name):
    """One charging station at the stop with the given name (exact match, else partial match)."""
    names = stops_df["Name"].astype(str).str.strip().str.lower()
    target = stop_name.strip().lower()

    matches = stops_df[names == target]
    if matches.empty:
        matches = stops_df[names.str.contains(target, regex=False, na=False)]
    if matches.empty:
        raise ValueError(f"No stop named '{stop_name}'. Some names: {stops_df['Name'].head(20).tolist()}")

    stop_id = int(matches.iloc[0]["StopID"])
    comp_id = int(map_stops_to_components([stop_id], components)[0])

    charger_df = pd.DataFrame({
        "ChargingStationID": [0],
        "FinalStopID": [stop_id],
        "ComponentID": [comp_id],
        "Slots": [CHARGER_SLOTS_PER_STATION],
        "X": [final_stops[stop_id, 0]],
        "Y": [final_stops[stop_id, 1]],
        "Name": [str(matches.iloc[0]["Name"])],
    })
    print(f"\nCharger placed at '{charger_df['Name'].iloc[0]}' (StopID {stop_id})")
    return charger_df


def place_vessels_at_central_stops(final_stops, n, allow_multi=False):
    """Start positions: the n stops closest to the centre of the stop layout."""
    centre = 0.5 * (final_stops.min(axis=0) + final_stops.max(axis=0))
    order = np.argsort(np.linalg.norm(final_stops - centre, axis=1))

    if allow_multi:
        chosen = np.array([order[i % len(order)] for i in range(n)], dtype=int)
    else:
        if n > len(order):
            raise ValueError("More vessels than stops.")
        chosen = order[:n].astype(int)
    return _make_vessel_df(final_stops, chosen)


def place_vessels_randomly(final_stops, n, seed=42, allow_multi=False):
    """Start positions: n random stops (reproducible with seed)."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(final_stops), size=n, replace=allow_multi).astype(int)
    return _make_vessel_df(final_stops, chosen)


def _make_vessel_df(final_stops, stop_ids):
    return pd.DataFrame({
        "VesselID": range(len(stop_ids)),
        "VesselType": DEFAULT_VESSEL_TYPE,
        "AssignedStopID": stop_ids,
        "X": final_stops[stop_ids, 0],
        "Y": final_stops[stop_ids, 1],
    })


# ============================================================================
# SECTION 6 — MAP: build_map()
# ============================================================================

def build_map():
    """
    Build the complete map configuration. Returns a dict with:

        outer, holes         waterway polygons
        G, components        H3 water network and its connected components
        final_stops          (N x 2) stop coordinates, index = StopID
        stops_df             StopID, Name, Zone, SpatialZone, BerthCapacity, ...
        stop_zone            'residential' / 'commercial' per stop
        spatial_zone         'Left' / 'Middle' / 'Right' per stop (or None)
        od_by_type           {vessel_type: (D, T, E, C)}
        dist_mat, time_mat, enrg_mat, cost_mat   matrices of DEFAULT_VESSEL_TYPE
        charger_df           charging station(s)
        vessel_df            vessel start positions
    """
    # 1. Geometry
    print("Loading geometry...")
    outer = ensure_closed(load_xy_excel(OUTER_XLSX)[0])
    setup_real_distance_calibration(outer)
    holes = [ensure_closed(load_xy_excel(p)[0]) for p in INNER_XLSX_LIST]

    all_stops, original_zone = load_stops_from_res_com(RESIDENTIAL_XLSX, COMMERCIAL_XLSX)
    residential_named = load_xy_excel_with_names(RESIDENTIAL_XLSX, default_zone="residential")
    commercial_named  = load_xy_excel_with_names(COMMERCIAL_XLSX,  default_zone="commercial")

    # 2. Stops that were drawn slightly on land are moved into the water (never dropped).
    in_water = points_in_waterway(all_stops, outer, holes)
    _, water_grid = build_waterway_grid_points(outer, holes, spacing=GRID_SNAP_SPACING)
    snapped = snap_to_waterway(all_stops[~in_water], water_grid) if (~in_water).any() else np.empty((0, 2))

    final_stops = np.vstack([all_stops[in_water], snapped])     # in-water stops first, then snapped
    stop_zone   = np.concatenate([original_zone[in_water], original_zone[~in_water]])

    print(f"\nStops: {len(all_stops)} total, {in_water.sum()} in water, {len(snapped)} snapped into water")

    if MAKE_PLOTS:
        plot_waterway_with_original_stops(all_stops, outer, holes)

    # 3. Network
    hexagons = generate_h3_hexagons(outer, holes, H3_RESOLUTION, WATERWAY_CENTER_LAT, WATERWAY_CENTER_LON)
    G = build_h3_network(hexagons, outer, holes)
    G, stop_node_names = attach_stops(G, final_stops)
    G = keep_components_with_stops(G)
    components = list(nx.connected_components(G))

    # 4. Stop table
    stops_df = build_final_stops_df_with_names(final_stops, residential_named, commercial_named)
    stops_df["Zone"] = stop_zone
    stops_df["BerthCapacity"] = build_stop_berth_capacity(stops_df)

    spatial_zone = None
    if SPATIAL_ZONES_ENABLED:
        x_min, x_max = final_stops[:, 0].min(), final_stops[:, 0].max()
        boundaries = [x_min + (x_max - x_min) / 3, x_min + 2 * (x_max - x_min) / 3]
        spatial_zone = assign_spatial_zone(final_stops, boundaries, SPATIAL_ZONE_NAMES)
        stops_df["SpatialZone"] = spatial_zone

    # 5. Travel matrices
    print("Computing travel matrices...")
    od_by_type = compute_od_matrices_by_vessel_type(G, stop_node_names, VESSEL_SPECS)
    dist_mat, time_mat, enrg_mat, cost_mat = od_by_type[DEFAULT_VESSEL_TYPE]

    # 6. Charger and fleet start
    charger_df = place_charger_at_stop_name(final_stops, stops_df, components, CHARGER_STOP_NAME)
    if START_VESSELS_AT_CENTRAL_STOPS:
        vessel_df = place_vessels_at_central_stops(final_stops, NUM_VESSELS, ALLOW_MULTIPLE_VESSELS_PER_STOP)
    else:
        vessel_df = place_vessels_randomly(final_stops, NUM_VESSELS, RANDOM_SEED_FLEET,
                                           ALLOW_MULTIPLE_VESSELS_PER_STOP)
    print("\nVessel start positions:")
    print(vessel_df.merge(stops_df[["StopID", "Name"]], left_on="AssignedStopID",
                          right_on="StopID")[["VesselID", "AssignedStopID", "Name"]].to_string(index=False))

    if MAKE_PLOTS:
        plot_network_overview(final_stops, vessel_df, charger_df, stop_zone, outer, holes)
        plot_city_centre_stop_weights(final_stops, stop_zone)

    return {
        "outer": outer, "holes": holes,
        "G": G, "components": components,
        "final_stops": final_stops, "stops_df": stops_df,
        "stop_zone": stop_zone, "spatial_zone": spatial_zone,
        "od_by_type": od_by_type,
        "dist_mat": dist_mat, "time_mat": time_mat, "enrg_mat": enrg_mat, "cost_mat": cost_mat,
        "charger_df": charger_df, "vessel_df": vessel_df,
    }


# ============================================================================
# SECTION 7 — DEMAND: STOP WEIGHTS
# How attractive each stop is as an origin or destination.
#
#   P(origin i, destination j)  ~  w_origin(i) * w_dest(j) * exp(-beta * T[i, j])
#
# w_origin / w_dest are a 50/50 blend of
#   (a) a time-of-day pattern (morning residential->centre, evening reverse), and
#   (b) fixed company-based stop attractiveness.
# ============================================================================

def compute_city_centre_score(final_stops):
    """Score in (0, 1]: 1 at the geometric centre of the stops, decaying outwards."""
    centre = 0.5 * (final_stops.min(axis=0) + final_stops.max(axis=0))
    dist = np.sqrt(((final_stops - centre) ** 2).sum(axis=1))
    dist_norm = dist / max(dist.max(), 1e-9)
    return np.exp(-CITY_CENTRE_WEIGHT_STRENGTH * dist_norm)


def get_period(t):
    """Time-of-day period name for a time t (minutes after 07:00)."""
    if MORNING_START_MIN <= t < MORNING_END_MIN:
        return "morning"
    if MIDDAY_START_MIN <= t < MIDDAY_END_MIN:
        return "midday"
    if EVENING_START_MIN <= t <= EVENING_END_MIN:
        return "evening"
    return "other"


def compute_stop_weights_by_period(final_stops, stop_zone, period):
    """
    Origin and destination weights (each summing to 1) for one period:
        morning  residential origins  -> commercial / city-centre destinations
        midday   city-centre heavy in both directions
        evening  commercial / centre origins -> residential destinations
    """
    city_score = compute_city_centre_score(final_stops)
    n = len(final_stops)
    origin_w = np.ones(n) * MIN_STOP_WEIGHT
    dest_w   = np.ones(n) * MIN_STOP_WEIGHT
    commercial  = stop_zone == "commercial"
    residential = stop_zone == "residential"

    if period == "morning":
        origin_w[residential] *= RESIDENTIAL_BASE_MULTIPLIER
        dest_w[commercial]    *= COMMERCIAL_CITY_MULTIPLIER
        dest_w   *= (0.3 + 3.0 * city_score)
        origin_w *= (0.7 + 1.0 * city_score)
    elif period == "midday":
        origin_w *= (0.3 + 3.0 * city_score)
        dest_w   *= (0.3 + 3.0 * city_score)
        origin_w[commercial] *= 2.0
        dest_w[commercial]   *= 2.0
    elif period == "evening":
        origin_w[commercial] *= COMMERCIAL_CITY_MULTIPLIER
        origin_w *= (0.3 + 3.0 * city_score)
        dest_w[residential] *= RESIDENTIAL_BASE_MULTIPLIER
        dest_w   *= (0.7 + 1.0 * city_score)
    else:
        origin_w *= (0.5 + 2.0 * city_score)
        dest_w   *= (0.5 + 2.0 * city_score)

    origin_w = np.maximum(origin_w, MIN_STOP_WEIGHT)
    dest_w   = np.maximum(dest_w, MIN_STOP_WEIGHT)
    return origin_w / origin_w.sum(), dest_w / dest_w.sum()


def compute_company_stop_weights(stops_df, stop_zone, spatial_zone=None):
    """
    Fixed stop attractiveness from company input (weights sum to 1):
        30% (= 0.60 * 0.50) shared by the five main city jetties
        30% (= 0.60 * 0.50) shared by the other centre stops
        40% (= 1 - 0.60)    shared by all non-centre stops
    then popular west/east stops are multiplied by POPULAR_STOP_MULTIPLIER.

    "Centre" = spatial zone 'Middle' if spatial zones exist, else commercial stops.
    """
    n = len(stops_df)
    weights = np.ones(n, dtype=float) * 1e-6
    names = stops_df["Name"].astype(str).str.strip().tolist()

    top_city_ids = [i for i, nm in enumerate(names) if nm in TOP_CITY_JETTY_NAMES]
    west_ids     = [i for i, nm in enumerate(names) if nm in WEST_POPULAR_STOP_NAMES]
    east_ids     = [i for i, nm in enumerate(names) if nm in EAST_POPULAR_STOP_NAMES]

    if spatial_zone is not None:
        centre_ids = [i for i, z in enumerate(spatial_zone) if str(z).lower() in ("middle", "centre", "center")]
    else:
        centre_ids = [i for i, z in enumerate(stop_zone) if str(z).lower() == "commercial"]

    centre_set = set(centre_ids)
    other_centre_ids = list(centre_set - set(top_city_ids))
    noncentre_ids = [i for i in range(n) if i not in centre_set]

    top_share       = CITY_CENTRE_RIDE_SHARE * TOP_CITY_JETTY_SHARE_WITHIN_CENTRE
    other_cen_share = CITY_CENTRE_RIDE_SHARE * (1.0 - TOP_CITY_JETTY_SHARE_WITHIN_CENTRE)
    noncentre_share = 1.0 - CITY_CENTRE_RIDE_SHARE

    for group, share in ((top_city_ids, top_share), (other_centre_ids, other_cen_share),
                         (noncentre_ids, noncentre_share)):
        for i in group:
            weights[i] += share / len(group)

    for i in west_ids + east_ids:
        weights[i] *= POPULAR_STOP_MULTIPLIER

    return weights / weights.sum()


def build_od_weights_by_period(final_stops, stop_zone, stops_df, spatial_zone):
    """
    Pre-compute final (origin, destination) weights for every period.
    Returns {period: (origin_w, dest_w)}.
    """
    company_w = None
    if USE_COMPANY_STOP_WEIGHTS and stops_df is not None:
        company_w = compute_company_stop_weights(stops_df, stop_zone, spatial_zone)

    out = {}
    for period in ("morning", "midday", "evening", "other"):
        origin_w, dest_w = compute_stop_weights_by_period(final_stops, stop_zone, period)
        if company_w is not None:
            origin_w = 0.50 * origin_w + 0.50 * company_w
            dest_w   = 0.50 * dest_w   + 0.50 * company_w
            origin_w, dest_w = origin_w / origin_w.sum(), dest_w / dest_w.sum()
        out[period] = (origin_w, dest_w)
    return out


def choose_od_city_weighted(candidate_stops, time_mat, enrg_mat, origin_w, dest_w, rng):
    """Draw one (origin, destination) pair with P ~ w_o * w_d * exp(-beta * T). None if impossible."""
    pairs, weights = [], []
    for i in candidate_stops:
        for j in candidate_stops:
            if i == j:
                continue
            tt, ee = time_mat[i, j], enrg_mat[i, j]
            if not np.isfinite(tt) or not np.isfinite(ee) or tt > MAX_REASONABLE_TRIP_MIN:
                continue
            w = origin_w[i] * dest_w[j] * np.exp(-TRAVEL_TIME_DECAY_BETA * tt)
            if w > 0:
                pairs.append((int(i), int(j)))
                weights.append(w)

    if not pairs:
        return None, None
    weights = np.array(weights, dtype=float)
    return pairs[rng.choice(len(pairs), p=weights / weights.sum())]


def choose_od_zone_biased(candidate_stops, period, stop_zone, time_mat, enrg_mat, rng):
    """
    Simpler alternative OD model (used only if ENABLE_CITY_CENTRE_WEIGHTING = False):
    origin biased to the period's origin zone, destination biased to the
    destination zone and to short trips.
    """
    origin_zone, dest_zone = {"morning": ("residential", "commercial"),
                              "evening": ("commercial", "residential")}.get(period, (None, None))

    # Origin
    stops_arr = np.array(candidate_stops)
    has_target = (stop_zone[stops_arr] == origin_zone) if origin_zone else np.zeros(len(stops_arr), bool)
    if origin_zone is None or not has_target.any():
        ori = int(rng.choice(stops_arr))
    else:
        w = np.where(has_target, ZONE_BIAS_STRENGTH, (1.0 - ZONE_BIAS_STRENGTH) / max(1, (~has_target).sum()))
        ori = int(rng.choice(stops_arr, p=w / w.sum()))

    # Destination
    scored = []
    for s in candidate_stops:
        if s == ori or not np.isfinite(time_mat[ori, s]) or not np.isfinite(enrg_mat[ori, s]):
            continue
        tt = time_mat[ori, s]
        if tt > MAX_REASONABLE_TRIP_MIN:
            continue
        zone_score = 1.0
        if dest_zone is not None:
            zone_score = ZONE_BIAS_STRENGTH if stop_zone[s] == dest_zone else (1.0 - ZONE_BIAS_STRENGTH)
        if tt <= SHORT_TRIP_TARGET_MIN:
            trip_score = SHORT_TRIP_WEIGHT
        else:
            trip_score = LONG_TRIP_WEIGHT * np.exp(-(tt - SHORT_TRIP_TARGET_MIN) / 8.0)
        scored.append((s, max(1e-6, zone_score * trip_score)))

    if not scored:
        return None, None
    w = np.array([x[1] for x in scored], dtype=float)
    return ori, int(rng.choice(np.array([x[0] for x in scored]), p=w / w.sum()))


# ============================================================================
# SECTION 8 — DEMAND: REQUEST GENERATOR
# ============================================================================

def build_passenger_group_probs():
    """P(group size = k) for k = PAX_MIN..PAX_MAX, Gaussian-shaped around PAX_PEAK."""
    values = np.arange(PAX_MIN, PAX_MAX + 1)
    weights = np.exp(-0.5 * ((values - PAX_PEAK) / PAX_SIGMA) ** 2)
    return dict(zip(values, weights / weights.sum()))


PASSENGER_GROUP_PROBS = build_passenger_group_probs()


def build_time_of_day_weights(step_min):
    """Candidate desired-pickup times and their sampling probabilities."""
    latest = min(REQUEST_HORIZON_MINUTES, EVENING_END_MIN)
    times = np.unique(np.round(np.arange(0, latest + 1, step_min), 1))

    def gaussian(center, sigma, start, end):
        g = np.exp(-0.5 * ((times - center) / sigma) ** 2)
        g[(times < start) | (times > end)] = 0.0
        return g

    w = (MORNING_SHARE * gaussian(MORNING_PEAK_MIN, MORNING_SIGMA_MIN, MORNING_START_MIN, MORNING_END_MIN)
         + MIDDAY_SHARE * gaussian(MIDDAY_PEAK_MIN, MIDDAY_SIGMA_MIN, MIDDAY_START_MIN, MIDDAY_END_MIN)
         + EVENING_SHARE * gaussian(EVENING_PEAK_MIN, EVENING_SIGMA_MIN, EVENING_START_MIN, EVENING_END_MIN))
    w = w + TIME_PROFILE_BASE_WEIGHT     # no completely empty periods
    return times, w / w.sum()


def nearest_charger(stop_id, charger_df, dist_mat, enrg_mat):
    """(station_id, station_stop, distance, energy) of the closest charger by distance."""
    best = (None, None, np.inf, np.inf)
    for _, ch in charger_df.iterrows():
        csid = int(ch["FinalStopID"])
        d, e = dist_mat[stop_id, csid], enrg_mat[stop_id, csid]
        if np.isfinite(d) and d < best[2]:
            best = (int(ch["ChargingStationID"]), csid, d, e)
    return best


def generate_requests(n_req, final_stops, stop_zone, components, charger_df, vessel_df,
                      dist_mat, time_mat, enrg_mat, stops_df=None, spatial_zone=None,
                      step_min=0.5, seed=123):
    """
    Generate n_req taxi requests. For each request:

      1. desired pickup time   drawn from the time-of-day profile
      2. origin, destination   drawn from the OD model (Section 7)
      3. energy check          trip + reaching the charger afterwards must fit in a
                               full battery above reserve, from at least one vessel
                               start position (otherwise the trip is redrawn)
      4. group size            drawn from PASSENGER_GROUP_PROBS
      5. time window           reveal = pickup - ONDEMAND_ADVANCE_MIN
                               pickup in [desired, desired + PICKUP_WINDOW_MIN]
                               latest drop-off = latest pickup + sailing + boarding + alighting
    """
    rng = np.random.default_rng(seed)
    usable_kwh = MAX_REQUEST_ENERGY_KWH - MIN_SOC_RESERVE_PERCENT / 100.0 * VESSEL_SPECS[DEFAULT_VESSEL_TYPE]["battery_kwh"]

    # Only use graph components that contain both the charger and a vessel.
    comp_ids = map_stops_to_components(np.arange(len(final_stops)), components)
    eligible = sorted(set(charger_df["ComponentID"].astype(int))
                      & set(comp_ids[vessel_df["AssignedStopID"].astype(int)]))
    comp_to_stops = {c: np.where(comp_ids == c)[0].tolist() for c in eligible if (comp_ids == c).sum() >= 2}
    if not comp_to_stops:
        raise RuntimeError("No graph component contains the charger, a vessel and at least two stops.")

    pickup_times, pickup_probs = build_time_of_day_weights(step_min)
    od_weights = build_od_weights_by_period(final_stops, stop_zone, stops_df, spatial_zone)
    pax_values = np.array(list(PASSENGER_GROUP_PROBS.keys()))
    pax_probs  = np.array(list(PASSENGER_GROUP_PROBS.values()), dtype=float)
    pax_probs  = pax_probs / pax_probs.sum()
    vessel_start_stops = vessel_df["AssignedStopID"].astype(int).tolist()

    rows, attempts = [], 0
    while len(rows) < n_req and attempts < n_req * 3000:
        attempts += 1

        # 1. Desired pickup time
        desired_pickup = float(rng.choice(pickup_times, p=pickup_probs))
        period = get_period(desired_pickup)

        # 2. Origin and destination
        comp = int(rng.choice(list(comp_to_stops.keys())))
        stops = comp_to_stops[comp]
        if ENABLE_CITY_CENTRE_WEIGHTING:
            ori, dst = choose_od_city_weighted(stops, time_mat, enrg_mat, *od_weights[period], rng)
        else:
            ori, dst = choose_od_zone_biased(stops, period, stop_zone, time_mat, enrg_mat, rng)
        if ori is None or dst is None:
            continue

        # 3. Energy check
        trip_energy, trip_time = enrg_mat[ori, dst], time_mat[ori, dst]
        if not (np.isfinite(trip_energy) and np.isfinite(trip_time)):
            continue
        e_to_charger = nearest_charger(dst, charger_df, dist_mat, enrg_mat)[3]
        if not np.isfinite(e_to_charger) or trip_energy + e_to_charger > usable_kwh:
            continue
        if not any(np.isfinite(enrg_mat[v, ori]) and enrg_mat[v, ori] + trip_energy + e_to_charger <= usable_kwh
                   for v in vessel_start_stops):
            continue

        # 4. Group size
        passengers = int(rng.choice(pax_values, p=pax_probs))
        if passengers > MAX_PASSENGERS_PER_BOAT:
            continue

        # 5. Time window
        service_time = BOARDING_TIME_MIN + ALIGHTING_TIME_MIN
        latest_pickup = desired_pickup + PICKUP_WINDOW_MIN
        rows.append({
            "RequestID": len(rows),
            "ComponentID": comp,
            "RevealTime": max(0.0, desired_pickup - ONDEMAND_ADVANCE_MIN),
            "OriginStopID": ori,
            "DestinationStopID": dst,
            "EarliestPickup": desired_pickup,
            "LatestPickup": latest_pickup,
            "LatestDropoff": latest_pickup + trip_time + service_time,
            "OriginZone": stop_zone[ori],
            "DestinationZone": stop_zone[dst],
            "PassengerCount": passengers,
            "BoatCapacity": MAX_PASSENGERS_PER_BOAT,
            "SailingTime_min": float(trip_time),
            "BoardingTime_min": BOARDING_TIME_MIN,
            "AlightingTime_min": ALIGHTING_TIME_MIN,
            "PassengerServiceTime_min": service_time,
        })

    df = pd.DataFrame(rows).sort_values("RevealTime").reset_index(drop=True)
    df["RequestID"] = range(len(df))
    return df


def get_total_demand_for_day(day_name):
    return int(DAILY_DEMAND[day_name])


def get_ferry_demand_for_day(day_name):
    return int(round(get_total_demand_for_day(day_name) * FERRY_DEMAND_SHARE_BY_DAY.get(day_name, 0.0)))


def get_taxi_demand_for_day(day_name):
    return get_total_demand_for_day(day_name) - get_ferry_demand_for_day(day_name)


def generate_day_requests(day_name, m, seed=123):
    """
    All taxi requests of one day for map m (output of build_map()).

    Adds BookingType ('prebooked' / 'ondemand') and KnownTime:
    prebooked requests are known at t = 0, on-demand requests at RevealTime.
    """
    rng = np.random.default_rng(seed)
    taxi_demand = get_taxi_demand_for_day(day_name)

    df = generate_requests(
        n_req=taxi_demand,
        final_stops=m["final_stops"], stop_zone=m["stop_zone"], components=m["components"],
        charger_df=m["charger_df"], vessel_df=m["vessel_df"],
        dist_mat=m["dist_mat"], time_mat=m["time_mat"], enrg_mat=m["enrg_mat"],
        stops_df=m["stops_df"], spatial_zone=m["spatial_zone"],
        step_min=STEP_MINUTES, seed=seed + 10,
    )

    df["ServiceType"] = "taxi"
    df["BookingType"] = "ondemand"
    n_prebooked = int(round(len(df) * PREBOOKED_SHARE))
    if n_prebooked > 0:
        prebooked_ids = rng.choice(df.index.values, size=min(n_prebooked, len(df)), replace=False)
        df.loc[prebooked_ids, "BookingType"] = "prebooked"

    df["KnownTime"] = np.where(df["BookingType"] == "prebooked", 0.0, df["RevealTime"])
    df = df.sort_values("RevealTime").reset_index(drop=True)
    df["RequestID"] = np.arange(len(df))

    print(f"{day_name}: {len(df)}/{taxi_demand} taxi requests "
          f"({(df['BookingType'] == 'prebooked').sum()} prebooked, "
          f"{(df['BookingType'] == 'ondemand').sum()} on-demand; "
          f"{get_ferry_demand_for_day(day_name)} of {get_total_demand_for_day(day_name)} go by ferry)")
    return df


# ============================================================================
# SECTION 9 — SIMULATION: STATE OBJECTS
# ============================================================================

@dataclass
class Vessel:
    vessel_id: int
    vessel_type: str
    stop: int                       # current stop (while sailing: the stop it left)
    soc: float                      # state of charge [%]
    status: str = "idle"            # idle | to_pickup | serving | to_charger | queued | charging

    # current job
    request_id: int = -1
    destination: int = -1           # drop-off stop or charger stop
    pickup_time: float = math.nan
    dropoff_time: float = math.nan
    trip_energy_kwh: float = 0.0    # energy of the loaded leg, deducted at drop-off
    station_id: int = -1
    charge_arrival_time: float = math.nan
    charge_end_time: float = math.nan

    # counters for KPIs
    trips: int = 0
    charging_sessions: int = 0
    empty_energy_kwh: float = 0.0   # sailing without passengers (to pickup / to charger)
    loaded_energy_kwh: float = 0.0
    charged_energy_kwh: float = 0.0
    queue_minutes: float = 0.0

    @property
    def battery_kwh(self):
        return VESSEL_SPECS[self.vessel_type]["battery_kwh"]

    @property
    def energy_kwh(self):
        return self.soc / 100.0 * self.battery_kwh

    @property
    def reserve_kwh(self):
        return MIN_SOC_RESERVE_PERCENT / 100.0 * self.battery_kwh

    def use_energy(self, kwh, context):
        """Remove kwh from the battery. Stops the run if the hard reserve is breached."""
        self.soc -= kwh / self.battery_kwh * 100.0
        if self.soc < MIN_SOC_RESERVE_PERCENT - 1e-6:
            raise RuntimeError(f"Vessel {self.vessel_id} below reserve after {context}: SOC={self.soc:.2f}%")


@dataclass
class Request:
    request_id: int
    booking_type: str               # 'prebooked' | 'ondemand'
    known_time: float               # when the operator learns about it
    earliest_pickup: float
    latest_pickup: float
    latest_dropoff: float
    origin: int
    destination: int
    passengers: int
    boarding_min: float
    alighting_min: float

    status: str = "unrevealed"      # unrevealed | pending | assigned | onboard | served | expired
    vessel_id: int = -1
    assigned_at: float = math.nan
    pickup_time: float = math.nan
    dropoff_time: float = math.nan
    ever_feasible: bool = False     # was it ever a feasible candidate for some vessel?
    final_reason: str = ""


@dataclass
class ChargingStation:
    station_id: int
    stop: int
    slots: int
    plugged: list = field(default_factory=list)   # vessel ids currently charging
    queue: list = field(default_factory=list)     # vessel ids waiting, first come first served

    @property
    def has_free_slot(self):
        return len(self.plugged) < self.slots


def init_vessels(vessel_df):
    return [Vessel(vessel_id=int(r.VesselID), vessel_type=str(r.VesselType),
                   stop=int(r.AssignedStopID), soc=INITIAL_SOC_PERCENT)
            for r in vessel_df.itertuples()]


def init_requests(requests_df):
    return [Request(request_id=int(r.RequestID), booking_type=str(r.BookingType).lower(),
                    known_time=float(r.KnownTime), earliest_pickup=float(r.EarliestPickup),
                    latest_pickup=float(r.LatestPickup), latest_dropoff=float(r.LatestDropoff),
                    origin=int(r.OriginStopID), destination=int(r.DestinationStopID),
                    passengers=int(r.PassengerCount), boarding_min=float(r.BoardingTime_min),
                    alighting_min=float(r.AlightingTime_min))
            for r in requests_df.itertuples()]


def init_stations(charger_df):
    return [ChargingStation(station_id=int(r.ChargingStationID), stop=int(r.FinalStopID), slots=int(r.Slots))
            for r in charger_df.itertuples()]


# ============================================================================
# SECTION 10 — SIMULATION: CHARGING POLICY
#
# Every epoch, each IDLE vessel is checked:
#   MUST charge    SOC <= CRITICAL_SOC_PERCENT, or the battery only just covers
#                  reserve + energy to reach the charger + safety margin
#   SHOULD charge  SOC <= CHARGE_TRIGGER_SOC_PERCENT and no request is pending
# A vessel that must/should charge sails to the nearest charger it can reach
# without breaking the reserve. If all slots are busy it waits in a queue.
# Charging goes up to CHARGE_TARGET_SOC_PERCENT; after that the vessel is idle
# at the charger stop.
# ============================================================================

def nearest_reachable_station(vessel, stations, dist_mat, enrg_mat):
    """Closest station the vessel can reach while staying above reserve, or None."""
    best, best_d = None, np.inf
    for st in stations:
        d, e = dist_mat[vessel.stop, st.stop], enrg_mat[vessel.stop, st.stop]
        if np.isfinite(d) and np.isfinite(e) and e + vessel.reserve_kwh <= vessel.energy_kwh and d < best_d:
            best, best_d = st, d
    return best


def energy_to_nearest_station(stop, stations, enrg_mat):
    return min((enrg_mat[stop, st.stop] for st in stations), default=np.inf)


def needs_charging(vessel, stations, enrg_mat, any_request_pending):
    e_to_station = energy_to_nearest_station(vessel.stop, stations, enrg_mat)
    if not np.isfinite(e_to_station):
        return False
    must = (vessel.soc <= CRITICAL_SOC_PERCENT
            or vessel.energy_kwh <= vessel.reserve_kwh + e_to_station + CHARGER_SAFETY_MARGIN_KWH)
    should = vessel.soc <= CHARGE_TRIGGER_SOC_PERCENT and not any_request_pending
    return must or should


def send_to_charger(t, vessel, station, od):
    """Vessel departs now for the station; travel energy is deducted at departure."""
    _, time_mat, enrg_mat, _ = od
    vessel.use_energy(enrg_mat[vessel.stop, station.stop], context="sailing to charger")
    vessel.empty_energy_kwh += enrg_mat[vessel.stop, station.stop]
    vessel.status = "to_charger"
    vessel.station_id = station.station_id
    vessel.destination = station.stop
    vessel.charge_arrival_time = t + time_mat[vessel.stop, station.stop]


def start_charging(t, vessel, station):
    """Plug in: setup time + time to go from current SOC to the target SOC."""
    target_kwh = CHARGE_TARGET_SOC_PERCENT / 100.0 * vessel.battery_kwh
    charge_min = max(0.0, (target_kwh - vessel.energy_kwh) / CHARGING_POWER_KWH_PER_MIN)
    station.plugged.append(vessel.vessel_id)
    vessel.status = "charging"
    vessel.charge_end_time = t + CHARGER_SETUP_TIME_MIN + charge_min


def finish_charging(t, vessel, station):
    station.plugged.remove(vessel.vessel_id)
    vessel.charged_energy_kwh += max(0.0, CHARGE_TARGET_SOC_PERCENT / 100.0 * vessel.battery_kwh - vessel.energy_kwh)
    vessel.soc = CHARGE_TARGET_SOC_PERCENT
    vessel.charging_sessions += 1
    vessel.status = "idle"
    vessel.station_id = -1
    vessel.destination = -1
    vessel.charge_arrival_time = vessel.charge_end_time = math.nan


def apply_charging_policy(t, vessels, requests, stations, od, dist_mat):
    _, _, enrg_mat, _ = od
    any_pending = any(r.status == "pending" for r in requests)
    for v in vessels:
        if v.status != "idle" or not needs_charging(v, stations, enrg_mat, any_pending):
            continue
        station = nearest_reachable_station(v, stations, dist_mat, enrg_mat)
        if station is not None:
            send_to_charger(t, v, station, od)


# ============================================================================
# SECTION 11 — SIMULATION: LOOKAHEAD
#
# The dispatcher only considers requests whose pickup is close:
#   prebooked  known from t = 0, but released ("pending") only
#              PREBOOKED_LOOKAHEAD_MIN before earliest pickup
#   on-demand  pending from KnownTime (30 min before pickup), but only
#              dispatchable within ONDEMAND_LOOKAHEAD_MIN of earliest pickup
# This stops future requests from locking up vessels too early.
# ============================================================================

def reveal_requests(t, requests):
    for r in requests:
        if r.status != "unrevealed":
            continue
        if r.booking_type == "prebooked":
            if r.earliest_pickup <= t + PREBOOKED_LOOKAHEAD_MIN:
                r.status = "pending"
        elif r.known_time <= t:
            r.status = "pending"


def visible_requests(t, requests):
    """Pending requests the dispatcher may assign in this epoch."""
    out = []
    for r in requests:
        if r.status != "pending" or r.known_time > t or r.latest_pickup < t:
            continue
        lookahead = PREBOOKED_LOOKAHEAD_MIN if r.booking_type == "prebooked" else ONDEMAND_LOOKAHEAD_MIN
        if r.earliest_pickup <= t + lookahead:
            out.append(r)
    return out


def expire_requests(t, requests):
    """Pending requests whose latest pickup has passed are lost.
    (An assigned request cannot expire: feasibility guarantees pickup <= latest pickup.)"""
    for r in requests:
        if r.status == "pending" and r.latest_pickup < t - STEP_MINUTES:
            r.status = "expired"


# ============================================================================
# SECTION 12 — SIMULATION: DISPATCH
#
# 1. build_candidates()   every (idle vessel, visible request) pair that is feasible:
#      - pickup reachable before the latest pickup time
#      - prebooked: the vessel leaves "just in time" (not earlier than needed)
#      - energy: empty leg + loaded leg + reaching a charger afterwards
#                + TRIP_ENERGY_MARGIN_KWH must fit above the reserve
# 2. assign_requests()    one request per vessel, one vessel per request,
#                         maximise the number of requests assigned; ties are
#                         broken by the earliest pickup time.
#
# To test a different dispatch strategy, replace assign_requests() (and, for
# pooling, build_candidates()).
# ============================================================================

@dataclass
class Candidate:
    vessel: Vessel
    request: Request
    pickup_time: float
    dropoff_time: float
    empty_energy_kwh: float
    loaded_energy_kwh: float


def check_feasibility(t, vessel, req, stations, od):
    """Return a Candidate if vessel can serve req starting at time t, else None."""
    _, time_mat, enrg_mat, _ = od
    t_empty, e_empty = time_mat[vessel.stop, req.origin], enrg_mat[vessel.stop, req.origin]
    t_loaded, e_loaded = time_mat[req.origin, req.destination], enrg_mat[req.origin, req.destination]
    if not all(np.isfinite(x) for x in (t_empty, e_empty, t_loaded, e_loaded)):
        return None

    # Prebooked: do not leave earlier than needed to arrive exactly at earliest pickup.
    if req.booking_type == "prebooked" and t < req.earliest_pickup - t_empty - STEP_MINUTES:
        return None

    pickup = max(t + t_empty, req.earliest_pickup)
    if pickup > req.latest_pickup:
        return None
    dropoff = pickup + req.boarding_min + t_loaded + req.alighting_min

    e_after_to_station = energy_to_nearest_station(req.destination, stations, enrg_mat)
    if not np.isfinite(e_after_to_station):
        return None
    if e_empty + e_loaded + e_after_to_station + TRIP_ENERGY_MARGIN_KWH > vessel.energy_kwh - vessel.reserve_kwh:
        return None

    return Candidate(vessel, req, pickup, dropoff, float(e_empty), float(e_loaded))


def build_candidates(t, vessels, requests, stations, od):
    idle = [v for v in vessels if v.status == "idle"]
    visible = visible_requests(t, requests)
    candidates = []
    for v in idle:
        for r in visible:
            c = check_feasibility(t, v, r, stations, od)
            if c is not None:
                r.ever_feasible = True
                candidates.append(c)
    return candidates


def assign_requests(candidates):
    """
    Maximum matching between idle vessels and requests (Hungarian algorithm).
    Each feasible pair is worth REWARD minus its pickup time, so the solver first
    maximises the number of assigned requests and then prefers earlier pickups.
    """
    if not candidates:
        return []
    vessel_ids = sorted({c.vessel.vessel_id for c in candidates})
    request_ids = sorted({c.request.request_id for c in candidates})
    vi = {v: i for i, v in enumerate(vessel_ids)}
    ri = {r: j for j, r in enumerate(request_ids)}

    REWARD = 1e6
    cost = np.zeros((len(vessel_ids), len(request_ids)))      # 0 = not assigned
    lookup = {}
    for c in candidates:
        i, j = vi[c.vessel.vessel_id], ri[c.request.request_id]
        cost[i, j] = -REWARD + c.pickup_time
        lookup[(i, j)] = c

    rows, cols = linear_sum_assignment(cost)
    return [lookup[(i, j)] for i, j in zip(rows, cols) if (i, j) in lookup]


def commit_assignment(t, c):
    """Vessel departs for the pickup now; the empty-leg energy is deducted at departure."""
    v, r = c.vessel, c.request
    v.use_energy(c.empty_energy_kwh, context="sailing to pickup")
    v.empty_energy_kwh += c.empty_energy_kwh
    v.status = "to_pickup"
    v.request_id = r.request_id
    v.destination = r.destination
    v.pickup_time = c.pickup_time
    v.dropoff_time = c.dropoff_time
    v.trip_energy_kwh = c.loaded_energy_kwh

    r.status = "assigned"
    r.vessel_id = v.vessel_id
    r.assigned_at = t
    r.pickup_time = c.pickup_time
    r.dropoff_time = c.dropoff_time


# ============================================================================
# SECTION 13 — SIMULATION: EVENT UPDATES
# Move every vessel (and its request) forward to time t.
# ============================================================================

def advance_events(t, vessels, requests_by_id, stations_by_id):
    # Charging finished -> idle; frees a slot for the first vessel in the queue.
    for v in vessels:
        if v.status == "charging" and v.charge_end_time <= t:
            st = stations_by_id[v.station_id]
            finish_charging(t, v, st)
            if st.queue:
                next_id = st.queue.pop(0)
                start_charging(t, next(x for x in vessels if x.vessel_id == next_id), st)

    for v in vessels:
        # Arrived at pickup -> passengers board.
        if v.status == "to_pickup" and v.pickup_time <= t:
            r = requests_by_id[v.request_id]
            v.status = "serving"
            v.stop = r.origin
            r.status = "onboard"

        # Arrived at destination -> passengers leave, loaded-leg energy is deducted.
        if v.status == "serving" and v.dropoff_time <= t:
            r = requests_by_id[v.request_id]
            v.use_energy(v.trip_energy_kwh, context="loaded trip")
            v.loaded_energy_kwh += v.trip_energy_kwh
            v.trips += 1
            v.stop = r.destination
            v.status = "idle"
            v.request_id = v.destination = -1
            v.pickup_time = v.dropoff_time = math.nan
            v.trip_energy_kwh = 0.0
            r.status = "served"

        # Arrived at charger -> plug in, or join the queue.
        if v.status == "to_charger" and v.charge_arrival_time <= t:
            st = stations_by_id[v.station_id]
            v.stop = st.stop
            if st.has_free_slot:
                start_charging(t, v, st)
            else:
                v.status = "queued"
                st.queue.append(v.vessel_id)

        if v.status == "queued":
            v.queue_minutes += STEP_MINUTES


# ============================================================================
# SECTION 14 — SIMULATION: MAIN LOOP
# ============================================================================

def compute_service_horizon(requests_df):
    """Simulate until the last request could have finished, plus a buffer."""
    if requests_df.empty:
        return REQUEST_HORIZON_MINUTES
    longest_trip = float((requests_df["SailingTime_min"] + requests_df["BoardingTime_min"]
                          + requests_df["AlightingTime_min"]).max())
    horizon = max(REQUEST_HORIZON_MINUTES,
                  float(requests_df["EarliestPickup"].max()) + longest_trip + SERVICE_HORIZON_BUFFER_MIN)
    return math.ceil(horizon / STEP_MINUTES) * STEP_MINUTES


def run_rolling_horizon(requests_df, m, label=""):
    """
    Simulate one day. m is the output of build_map().
    Returns dict with request table, vessel table, epoch log and vessel history.
    """
    od = m["od_by_type"][DEFAULT_VESSEL_TYPE]
    dist_mat = m["dist_mat"]

    vessels  = init_vessels(m["vessel_df"])
    requests = init_requests(requests_df)
    stations = init_stations(m["charger_df"])
    requests_by_id = {r.request_id: r for r in requests}
    stations_by_id = {s.station_id: s for s in stations}

    horizon = compute_service_horizon(requests_df)
    epoch_log, vessel_history = [], []
    print(f"\nRunning rolling horizon {label}: {len(requests)} requests, {len(vessels)} vessels, "
          f"0-{horizon:.0f} min, step {STEP_MINUTES} min")

    for t in np.arange(0.0, horizon + STEP_MINUTES / 2, STEP_MINUTES):
        t = float(t)

        advance_events(t, vessels, requests_by_id, stations_by_id)            # 1
        reveal_requests(t, requests)                                          # 2
        expire_requests(t, requests)                                          # 3
        apply_charging_policy(t, vessels, requests, stations, od, dist_mat)   # 4
        candidates = build_candidates(t, vessels, requests, stations, od)     # 5
        chosen = assign_requests(candidates)                                  # 6
        for c in chosen:                                                      # 7
            commit_assignment(t, c)

        # 8. Log
        status_counts = pd.Series([v.status for v in vessels]).value_counts().to_dict()
        req_counts = pd.Series([r.status for r in requests]).value_counts().to_dict()
        epoch_log.append({
            "Time": t,
            **{f"Vessels_{s}": status_counts.get(s, 0)
               for s in ("idle", "to_pickup", "serving", "to_charger", "queued", "charging")},
            **{f"Requests_{s}": req_counts.get(s, 0)
               for s in ("pending", "assigned", "onboard", "served", "expired")},
            "Candidates": len(candidates),
            "Assignments": len(chosen),
        })
        if SAVE_VESSEL_HISTORY:
            vessel_history.extend({"Time": t, "VesselID": v.vessel_id, "Status": v.status,
                                   "StopID": v.stop, "SOC": round(v.soc, 3)} for v in vessels)

        if t % PRINT_EVERY_MIN == 0 and t <= REQUEST_HORIZON_MINUTES:
            print(f"  t={t:5.0f}  vessels {status_counts}  | served {req_counts.get('served', 0)}, "
                  f"pending {req_counts.get('pending', 0)}, expired {req_counts.get('expired', 0)}")

    set_final_reasons(requests)
    return {
        "requests": build_request_table(requests_df, requests),
        "vessels": build_vessel_table(vessels),
        "epoch_log": pd.DataFrame(epoch_log),
        "vessel_history": pd.DataFrame(vessel_history),
    }


def set_final_reasons(requests):
    reasons = {
        "served": "Served",
        "assigned": "Assigned but not picked up by simulation end",
        "onboard": "On board at simulation end",
        "unrevealed": "Never revealed",
    }
    for r in requests:
        if r.status in reasons:
            r.final_reason = reasons[r.status]
        elif r.status in ("expired", "pending"):
            r.final_reason = ("Feasible at some point but no vessel was assigned" if r.ever_feasible
                              else "Never feasible for any idle vessel")


# ============================================================================
# SECTION 15 — RESULTS
# ============================================================================

def build_request_table(requests_df, requests):
    sim = pd.DataFrame([{
        "RequestID": r.request_id, "Status": r.status, "AssignedVesselID": r.vessel_id,
        "AssignedAtTime": r.assigned_at, "PickupTime": r.pickup_time, "DropoffTime": r.dropoff_time,
        "FinalReason": r.final_reason,
    } for r in requests])
    out = requests_df.merge(sim, on="RequestID", how="left")
    served = out["Status"] == "served"
    out["PickupDelay_min"]  = np.where(served, out["PickupTime"] - out["EarliestPickup"], np.nan)
    out["ResponseTime_min"] = np.where(served, out["PickupTime"] - out["RevealTime"], np.nan)   # pickup - moment of booking (on-demand)
    out["InVehicleTime_min"] = np.where(served, out["DropoffTime"] - out["PickupTime"], np.nan)
    return out


def build_vessel_table(vessels):
    return pd.DataFrame([{
        "VesselID": v.vessel_id, "VesselType": v.vessel_type, "FinalStatus": v.status,
        "FinalStopID": v.stop, "FinalSOC": round(v.soc, 2), "Trips": v.trips,
        "ChargingSessions": v.charging_sessions, "QueueMinutes": v.queue_minutes,
        "EmptyEnergy_kWh": round(v.empty_energy_kwh, 3), "LoadedEnergy_kWh": round(v.loaded_energy_kwh, 3),
        "ChargedEnergy_kWh": round(v.charged_energy_kwh, 3),
    } for v in vessels])


def compute_kpis(result, day_name, seed):
    req, ves, log = result["requests"], result["vessels"], result["epoch_log"]
    served = req[req["Status"] == "served"]

    def rate(mask):
        return float((req.loc[mask, "Status"] == "served").mean()) if mask.any() else np.nan

    vessel_cols = [c for c in log.columns if c.startswith("Vessels_")]
    vessel_time = log[vessel_cols].sum()
    busy_share = (vessel_time.drop("Vessels_idle").sum() / vessel_time.sum()) if vessel_time.sum() else np.nan
    total_energy = ves["EmptyEnergy_kWh"].sum() + ves["LoadedEnergy_kWh"].sum()

    return {
        "Day": day_name,
        "Seed": seed,
        "TaxiRequests": len(req),
        "Served": len(served),
        "ServiceRate": rate(req["RequestID"] >= 0),
        "ServiceRate_Prebooked": rate(req["BookingType"] == "prebooked"),
        "ServiceRate_OnDemand": rate(req["BookingType"] == "ondemand"),
        "Expired": int((req["Status"] == "expired").sum()),
        "MeanPickupDelay_min": served["PickupDelay_min"].mean(),
        "MeanOnDemandResponse_min": served.loc[served["BookingType"] == "ondemand", "ResponseTime_min"].mean(),
        "PassengersServed": int(served["PassengerCount"].sum()),
        "FleetBusyShare": busy_share,
        "ChargingSessions": int(ves["ChargingSessions"].sum()),
        "ChargerQueueMinutes": float(ves["QueueMinutes"].sum()),
        "EnergyUsed_kWh": total_energy,
        "EmptySailingEnergyShare": ves["EmptyEnergy_kWh"].sum() / total_energy if total_energy else np.nan,
        "MinSOC_percent": result["vessel_history"]["SOC"].min() if SAVE_VESSEL_HISTORY else np.nan,
    }


def export_results(m, all_results, kpi_df, path):
    """One Excel workbook with map, demand, KPIs and per-run detail."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="kpis", index=False)
        m["stops_df"].to_excel(writer, sheet_name="stops", index=False)
        m["charger_df"].to_excel(writer, sheet_name="charger", index=False)
        m["vessel_df"].to_excel(writer, sheet_name="vessel_start", index=False)
        pd.DataFrame(m["time_mat"]).to_excel(writer, sheet_name="od_time_min")
        pd.DataFrame(m["dist_mat"]).to_excel(writer, sheet_name="od_dist_m")
        pd.DataFrame(m["enrg_mat"]).to_excel(writer, sheet_name="od_energy_kwh")

        for (day, seed), res in all_results.items():
            tag = f"{day[:3]}_{seed}"
            res["requests"].to_excel(writer, sheet_name=f"req_{tag}"[:31], index=False)
            res["vessels"].to_excel(writer, sheet_name=f"ves_{tag}"[:31], index=False)
            res["epoch_log"].to_excel(writer, sheet_name=f"epoch_{tag}"[:31], index=False)
    print(f"\nSaved: {path}")


# ============================================================================
# SECTION 16 — PLOTS
# ============================================================================

def draw_waterway(ax, outer, holes):
    ax.fill(outer[:, 0], outer[:, 1], color="lightblue", alpha=0.35)
    ax.plot(outer[:, 0], outer[:, 1], "b-", lw=2, label="Outer boundary")
    for k, h in enumerate(holes):
        ax.fill(h[:, 0], h[:, 1], color="white")
        ax.plot(h[:, 0], h[:, 1], "r-", lw=2, label="Islands" if k == 0 else None)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)


def draw_graph(ax, G):
    segs = [[G.nodes[u]["pos"], G.nodes[v]["pos"]] for u, v in G.edges()]
    if segs:
        ax.add_collection(LineCollection(segs, linewidths=0.5, alpha=0.35, color="gray"))


def plot_waterway_with_original_stops(all_stops, outer, holes):
    fig, ax = plt.subplots(figsize=(14, 10))
    draw_waterway(ax, outer, holes)
    ax.scatter(all_stops[:, 0], all_stops[:, 1], s=28, c="black", edgecolors="white",
               linewidths=0.4, label=f"Marked stops ({len(all_stops)})", zorder=5)
    ax.set_title("Waterway with marked stops", fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "map_original_stops.png"), dpi=150)
    plt.close(fig)


def plot_network_overview(final_stops, vessel_df, charger_df, stop_zone, outer, holes, G=None):
    fig, ax = plt.subplots(figsize=(14, 10))
    draw_waterway(ax, outer, holes)
    if G is not None:
        draw_graph(ax, G)
    for zone, colour in (("residential", "royalblue"), ("commercial", "crimson")):
        mask = stop_zone == zone
        ax.scatter(final_stops[mask, 0], final_stops[mask, 1], c=colour, s=30, alpha=0.6,
                   label=f"{zone.capitalize()} stops", zorder=3)
    ax.scatter(charger_df["X"], charger_df["Y"], c="gold", s=250, marker="s", edgecolors="black",
               linewidths=1.5, zorder=6, label="Charging station")
    ax.scatter(vessel_df["X"], vessel_df["Y"], c="black", s=120, marker="^", edgecolors="white",
               zorder=5, label="Vessel start positions")
    ax.set_title(f"Network — {len(final_stops)} stops, {len(vessel_df)} vessels, "
                 f"{len(charger_df)} charging station(s)", fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "map_network_overview.png"), dpi=150)
    plt.close(fig)


def plot_city_centre_stop_weights(final_stops, stop_zone):
    score = compute_city_centre_score(final_stops)
    fig, ax = plt.subplots(figsize=(12, 8))
    for zone, marker in (("residential", "o"), ("commercial", "s")):
        mask = stop_zone == zone
        ax.scatter(final_stops[mask, 0], final_stops[mask, 1], s=80 + 500 * score[mask],
                   alpha=0.75, edgecolors="black", marker=marker, label=zone.capitalize())
    for i, (x, y) in enumerate(final_stops):
        ax.text(x + 5, y + 5, str(i), fontsize=8)
    ax.set_title("City-centre weighted stop importance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "demand_city_centre_weights.png"), dpi=150)
    plt.close(fig)


def plot_fleet_status(epoch_log, title, path):
    cols = ["Vessels_serving", "Vessels_to_pickup", "Vessels_to_charger",
            "Vessels_queued", "Vessels_charging", "Vessels_idle"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(epoch_log["Time"], *[epoch_log[c] for c in cols],
                 labels=[c.replace("Vessels_", "") for c in cols], alpha=0.85)
    ax.set_xlabel(f"Minutes after {DAY_START_HOUR:02d}:00")
    ax.set_ylabel("Vessels")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_soc_trajectories(vessel_history, title, path):
    fig, ax = plt.subplots(figsize=(12, 5))
    for vid, g in vessel_history.groupby("VesselID"):
        ax.plot(g["Time"], g["SOC"], lw=1, label=f"V{vid}")
    ax.axhline(MIN_SOC_RESERVE_PERCENT, color="red", ls="--", lw=1, label="Reserve")
    ax.axhline(CRITICAL_SOC_PERCENT, color="orange", ls=":", lw=1, label="Charge trigger")
    ax.set_xlabel(f"Minutes after {DAY_START_HOUR:02d}:00")
    ax.set_ylabel("SOC [%]")
    ax.set_title(title)
    ax.legend(loc="lower left", ncol=6, fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================================
# SECTION 17 — MAIN
# ============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    m = build_map()

    all_results, kpi_rows = {}, []
    for day in DAYS:
        for seed in REQUEST_SEEDS:
            requests_df = generate_day_requests(day, m, seed=seed)
            result = run_rolling_horizon(requests_df, m, label=f"{day} seed {seed}")

            all_results[(day, seed)] = result
            kpi_rows.append(compute_kpis(result, day, seed))

            if MAKE_PLOTS:
                plot_fleet_status(result["epoch_log"], f"Fleet status — {day}, seed {seed}",
                                  os.path.join(OUTPUT_DIR, f"fleet_status_{day}_{seed}.png"))
                if SAVE_VESSEL_HISTORY:
                    plot_soc_trajectories(result["vessel_history"], f"Battery SOC — {day}, seed {seed}",
                                          os.path.join(OUTPUT_DIR, f"soc_{day}_{seed}.png"))

    kpi_df = pd.DataFrame(kpi_rows)
    print("\nKPI SUMMARY")
    print(kpi_df.to_string(index=False))

    export_results(m, all_results, kpi_df, os.path.join(OUTPUT_DIR, "base_model_results.xlsx"))
    return m, all_results, kpi_df


if __name__ == "__main__":
    main()