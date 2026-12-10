"""
Yu Harada
CSE 163 AA

This program runs the analysis for the sea turtle migration project. It
answers three research questions:
RQ1: what proportion of the migratory pathways of the turtles fall outside the
designated marine protected areas (MPAs)
RQ2: whether the speed of the turtles differs inside and outside the MPAs
RQ3: whether a random forest can predict the speed of a turtle from its
earlier speeds, its heading and its distance to the MPAs better than the speed
of the step before
"""
import os
import textwrap

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import matplotlib.pyplot as plt
from pyproj import Geod
from shapely.geometry import LineString, MultiPolygon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid

import eda

# save the figures to files instead of opening windows
plt.switch_backend("Agg")

RESULTS_FOLDER = os.path.join(eda.FOLDER, "results")

GEOGRAPHIC_CRS = "EPSG:4326"
# equal-area projection, so lengths and distances are in meters
PROJECTED_CRS = "EPSG:6933"
# a step faster than this many km/h is an error of the Argos locations
MAX_SPEED = 10
# RQ2: a turtle needs at least this many steps inside and outside the MPAs to
# be compared with itself
MIN_STEPS = 10
# RQ3: the folds that test the model, and the folds inside the training turtles
# that choose the settings of the model
N_OUTER_FOLDS = 4
N_INNER_FOLDS = 3
SEED = 163
# RQ3: the settings of the random forest that are tried
FOREST_GRID = {"n_estimators": [300],
               "max_depth": [8, None],
               "min_samples_leaf": [10, 30, 100],
               "max_features": [0.5, 1.0]}
# RQ3: the columns that the random forest uses to predict the speed
FEATURES = ["speed_lag1", "speed_lag2", "hours_lag1",
            "heading_east", "heading_north", "turn_sin", "turn_cos",
            "mpa_distance_km", "inside_mpa"]
METHODS = ["random forest", "persistence"]


# data preprocessing

def load_tracking() -> pd.DataFrame:
    """
    Takes no arguments and returns the tracking data with only the columns
    that are used in the project. The timestamp column is converted to UTC
    datetimes.
    """
    columns = ["tag-local-identifier", "individual-local-identifier",
               "timestamp", "location-long", "location-lat", "argos:lc",
               "manually-marked-outlier"]
    trk = pd.read_csv(eda.TRK_FILE, usecols=columns, low_memory=False)
    trk["timestamp"] = pd.to_datetime(trk["timestamp"], utc=True)
    return trk


def clean_tracking(trk: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in the tracking data. Returns only the rows that have a longitude
    and a latitude, are not marked as outliers and do not have the Argos
    location class Z. The rows are sorted by turtle and time.
    """
    fixes = trk.dropna(subset=["location-long", "location-lat"])
    # a missing value means that the row is not marked as an outlier
    fixes = fixes[fixes["manually-marked-outlier"].ne(True)]
    fixes = fixes[fixes["argos:lc"] != "Z"]
    fixes = fixes.sort_values(["tag-local-identifier", "timestamp"])
    return fixes.reset_index(drop=True)


def load_polygons() -> gpd.GeoDataFrame:
    """
    Takes no arguments and returns the polygon layer of the protected areas
    geodatabase with only the columns STATUS, REALM and geometry.
    """
    layer = gpd.list_layers(eda.GDB_FILE)["name"][0]
    return gpd.read_file(eda.GDB_FILE, layer=layer,
                         columns=["STATUS", "REALM"])


def select_areas(poly: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Takes in the polygon layer. Returns only the marine areas that are
    Designated or Inscribed, so proposed areas are left out.
    """
    protected = poly["STATUS"].isin(["Designated", "Inscribed"])
    return poly[protected & (poly["REALM"] == "Marine")]


def dissolve_areas(areas: gpd.GeoDataFrame) -> MultiPolygon:
    """
    Takes in the areas from select_areas. Returns all of them in EPSG:6933
    dissolved into one multi-polygon, so overlapping areas are not counted
    twice. This takes about a minute.
    """
    return areas.to_crs(PROJECTED_CRS).union_all()


def get_parts(mpa: MultiPolygon) -> gpd.GeoSeries:
    """
    Takes in the dissolved MPAs. Returns the separate polygons that it is made
    of. Searching these with a spatial index is much faster than using the
    whole multi-polygon, which has millions of points.
    """
    return gpd.GeoSeries(shapely.get_parts(mpa), crs=PROJECTED_CRS)


def in_extent(fixes: pd.DataFrame, extent: np.ndarray) -> pd.Series:
    """
    Takes in tracking rows and the extent of the polygon layer, which is its
    minimum longitude, minimum latitude, maximum longitude and maximum
    latitude. Returns whether each row is inside the extent.
    """
    lon_min, lat_min, lon_max, lat_max = extent
    return (fixes["location-long"].between(lon_min, lon_max)
            & fixes["location-lat"].between(lat_min, lat_max))


def make_steps(fixes: pd.DataFrame, extent: np.ndarray) -> gpd.GeoDataFrame:
    """
    Takes in the cleaned tracking rows and the extent of the polygon layer.
    Returns one row for each step, which is the line between two consecutive
    rows of the same turtle, in EPSG:6933. A step is left out if one of its
    two rows is outside the extent. The index of a step is the index of its
    last row, so steps that follow each other have indexes that differ by 1.
    The columns are the turtle, the times, the longitudes and latitudes and
    the meters x and y of both rows, the length in km, the hours and the speed
    in km/h.
    """
    points = gpd.GeoSeries(
        gpd.points_from_xy(fixes["location-long"], fixes["location-lat"]),
        crs=GEOGRAPHIC_CRS).to_crs(PROJECTED_CRS)
    fixes = fixes.assign(x=points.x, y=points.y,
                         inside=in_extent(fixes, extent))

    by_turtle = fixes.groupby("tag-local-identifier")
    before = by_turtle[["timestamp", "location-long", "location-lat",
                        "x", "y"]].shift()
    both_inside = fixes["inside"] & by_turtle["inside"].shift(fill_value=False)

    steps = pd.DataFrame({
        "turtle": fixes["individual-local-identifier"],
        "start_time": before["timestamp"], "end_time": fixes["timestamp"],
        "lon0": before["location-long"], "lat0": before["location-lat"],
        "lon1": fixes["location-long"], "lat1": fixes["location-lat"],
        "x0": before["x"], "y0": before["y"], "x1": fixes["x"],
        "y1": fixes["y"]})[both_inside]
    lines = [LineString([(x0, y0), (x1, y1)]) for x0, y0, x1, y1
             in zip(steps["x0"], steps["y0"], steps["x1"], steps["y1"])]
    steps = gpd.GeoDataFrame(steps, geometry=lines, crs=PROJECTED_CRS)

    steps["length_km"] = steps.length / 1000
    steps["hours"] = (
        (steps["end_time"] - steps["start_time"]).dt.total_seconds() / 3600)
    steps["speed_kmh"] = steps["length_km"] / steps["hours"]
    return steps


# figures

def add_caption(text: str) -> None:
    """
    Takes in the text of a caption. Adds it below the current figure, split
    into lines that fit the width of the figure. Does not return anything.
    """
    width = int(plt.gcf().get_figwidth() * 10)
    plt.figtext(0.5, -0.02, textwrap.fill(text, width), ha="center",
                va="top")


# RQ1

def add_unprotected(steps: gpd.GeoDataFrame,
                    mpa: MultiPolygon) -> gpd.GeoDataFrame:
    """
    Takes in the steps from make_steps and the dissolved MPAs. Returns the
    steps with three new columns. The column unprotected_geometry has the part
    of each step that is outside the MPAs, found by taking the difference of
    the step and the MPAs. The columns unprotected_km and protected_km have
    the length of the part outside and the part inside the MPAs.
    """
    parts = get_parts(mpa)
    tree = parts.sindex

    outside = []
    for line in steps.geometry:
        # only the parts of the MPAs that touch the step are needed
        near = parts.iloc[tree.query(line, predicate="intersects")]
        # the parts are cut down to a box around the step, because the
        # difference with the whole parts would take hours
        x_min, y_min, x_max, y_max = line.bounds
        small = near.clip_by_rect(x_min - 1000, y_min - 1000,
                                  x_max + 1000, y_max + 1000)
        outside.append(line.difference(small.union_all()))

    steps = steps.copy()
    steps["unprotected_geometry"] = gpd.GeoSeries(
        outside, index=steps.index, crs=PROJECTED_CRS)
    steps["unprotected_km"] = steps["unprotected_geometry"].length / 1000
    steps["protected_km"] = steps["length_km"] - steps["unprotected_km"]
    return steps


def rq1_table(steps: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Takes in the steps from add_unprotected. Returns a table with a row for
    each turtle and a last row for all turtles. The columns are the total
    distance, the distance inside the MPAs and the distance outside the MPAs
    in km, and the proportion of the total distance that is outside.
    """
    table = steps.groupby("turtle")[
        ["length_km", "protected_km", "unprotected_km"]].sum()
    table.loc["All turtles"] = table.sum()
    table["proportion_unprotected"] = (
        table["unprotected_km"] / table["length_km"])
    return table


def plot_rq1_distances(table: pd.DataFrame, filename: str) -> None:
    """
    Takes in the table from rq1_table and a file name. Saves a bar plot of the
    distance inside and outside the MPAs of each turtle to the file, with the
    percentage outside the MPAs at the end of each bar. The figure has a
    caption.
    """
    turtles = table.drop(index="All turtles").sort_values(
        "proportion_unprotected")
    positions = np.arange(len(turtles))

    plt.figure(figsize=(9, 6))
    plt.barh(positions, turtles["protected_km"], color="seagreen",
             label="inside MPAs")
    plt.barh(positions, turtles["unprotected_km"],
             left=turtles["protected_km"], color="indianred",
             label="outside MPAs")
    for position, row in zip(positions, turtles.itertuples()):
        plt.text(row.length_km, position,
                 " " + format(row.proportion_unprotected * 100, ".1f") + "%",
                 va="center")
    plt.yticks(positions, turtles.index)
    plt.xlim(0, turtles["length_km"].max() * 1.1)
    plt.legend(loc="lower right")
    plt.xlabel("Migratory distance (km)")
    plt.ylabel("Turtle")
    plt.title("Migratory distance inside and outside MPAs")
    add_caption("The value next to each bar is the share of the migratory "
                "distance outside of MPAs. It ranges from 43.7% to 99.8% "
                "with a median of 95.9%.")
    eda.save_figure(filename)


def plot_rq1_map(areas: gpd.GeoDataFrame, steps: gpd.GeoDataFrame,
                 filename: str) -> None:
    """
    Takes in the areas from select_areas, the steps from add_unprotected and a
    file name. Saves a map to the file with the MPAs, every step and the part
    of the steps outside the MPAs. The figure has a caption.
    """
    tracks = steps.geometry.to_crs(GEOGRAPHIC_CRS)
    outside = gpd.GeoSeries(steps["unprotected_geometry"]).to_crs(
        GEOGRAPHIC_CRS)

    ax = areas.plot(color="honeydew", edgecolor="lightgreen",
                    figsize=(10, 6.5))
    tracks.plot(ax=ax, color="seagreen", linewidth=0.6)
    outside.plot(ax=ax, color="indianred", linewidth=0.6)
    lon_min, lat_min, lon_max, lat_max = tracks.total_bounds
    ax.set_xlim(lon_min - 1, lon_max + 1)
    ax.set_ylim(lat_min - 1, lat_max + 1)
    # fill the whole figure, so there is no empty space above the caption
    ax.set_aspect("auto")
    ax.plot([], [], color="lightgreen", linewidth=8, label="MPAs")
    ax.plot([], [], color="seagreen", linewidth=3,
            label="Turtle path inside MPAs")
    ax.plot([], [], color="indianred", linewidth=3,
            label="Turtle path outside MPAs")
    ax.legend(loc="upper left")
    ax.set_xlabel("Longitude (degrees east)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title("Turtle migratory paths and MPAs")
    add_caption("The vast majority of the turtle migration travel happens "
                "outside of MPAs.")
    eda.save_figure(filename)


# RQ2

def points_in_mpa(x: pd.Series, y: pd.Series, mpa: MultiPolygon) -> np.ndarray:
    """
    Takes in the x and y meters of points in EPSG:6933 and the dissolved MPAs.
    Returns whether each point is inside the MPAs. A point on the boundary
    counts as inside.
    """
    points = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=PROJECTED_CRS)
    point_pos, _ = get_parts(mpa).sindex.query(points, predicate="intersects")
    inside = np.zeros(len(points), dtype=bool)
    inside[point_pos] = True
    return inside


def add_inside_flags(steps: gpd.GeoDataFrame,
                     mpa: MultiPolygon) -> gpd.GeoDataFrame:
    """
    Takes in the steps from make_steps and the dissolved MPAs. Returns the
    steps with the columns start_inside and end_inside, which say whether the
    first and the last location of each step are inside the MPAs.
    """
    steps = steps.copy()
    steps["start_inside"] = points_in_mpa(steps["x0"], steps["y0"], mpa)
    steps["end_inside"] = points_in_mpa(steps["x1"], steps["y1"], mpa)
    return steps


def prepare_rq2(steps: gpd.GeoDataFrame, mpa: MultiPolygon) -> pd.DataFrame:
    """
    Takes in the steps from make_steps and the dissolved MPAs. Returns the
    steps that have a speed of at most MAX_SPEED and that are either inside
    the MPAs (both locations inside) or outside the MPAs (both locations
    outside), with a column zone that is inside or outside. A step that
    crosses the boundary of the MPAs belongs to neither.
    """
    steps = add_inside_flags(steps, mpa)
    # a speed that is not a number or is infinite is not at most MAX_SPEED
    steps = steps[steps["speed_kmh"] <= MAX_SPEED]
    both_inside = steps["start_inside"] & steps["end_inside"]
    both_outside = ~steps["start_inside"] & ~steps["end_inside"]
    steps = steps[both_inside | both_outside].copy()
    steps["zone"] = np.where(steps["start_inside"], "inside", "outside")
    return steps


def speed_summary(steps: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in the steps from prepare_rq2. Returns a table with a row for the
    steps inside and the steps outside the MPAs, with the number of steps and
    the mean, standard deviation, first quartile, median and third quartile
    of the speed in km/h.
    """
    speed = steps.groupby("zone")["speed_kmh"]
    table = pd.DataFrame({
        "steps": speed.size(),
        "mean": speed.mean(),
        "std": speed.std(),
        "q1": speed.quantile(0.25),
        "median": speed.median(),
        "q3": speed.quantile(0.75)})
    return table.loc[["inside", "outside"]]


def turtle_medians(steps: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in the steps from prepare_rq2. Returns a table with a row for each
    turtle with the number of steps and the median speed in km/h inside and
    outside the MPAs. The column compared says whether the turtle has at least
    MIN_STEPS steps in both places.
    """
    speed = steps.groupby(["turtle", "zone"])["speed_kmh"]
    median = speed.median().unstack()
    count = speed.size().unstack().fillna(0)
    table = pd.DataFrame({
        "inside_steps": count["inside"],
        "outside_steps": count["outside"],
        "inside_median": median["inside"],
        "outside_median": median["outside"]})
    table["compared"] = ((table["inside_steps"] >= MIN_STEPS)
                         & (table["outside_steps"] >= MIN_STEPS))
    return table


def plot_rq2_turtles(table: pd.DataFrame, filename: str) -> None:
    """
    Takes in the table from turtle_medians and a file name. Saves a plot to
    the file with the median speed inside and outside the MPAs of each turtle
    that is compared, joined by a line. The figure has a caption.
    """
    used = table[table["compared"]].copy()
    used["difference"] = used["inside_median"] - used["outside_median"]
    used = used.sort_values("difference")
    positions = np.arange(len(used))

    plt.figure(figsize=(8, 6))
    plt.hlines(positions, used["inside_median"], used["outside_median"],
               color="gray")
    plt.scatter(used["inside_median"], positions, color="seagreen", s=60,
                label="inside MPAs", zorder=3)
    plt.scatter(used["outside_median"], positions, color="indianred", s=60,
                label="outside MPAs", zorder=3)
    plt.yticks(positions, used.index)
    plt.legend(loc="upper left")
    plt.xlabel("Median speed (km/h)")
    plt.ylabel("Turtle")
    plt.title("Median speed of each turtle inside and outside MPAs")
    add_caption("All of the turtles that are compared move faster outside "
                "of MPAs than inside of MPAs.")
    eda.save_figure(filename)


# RQ3

def add_mpa_distance(steps: gpd.GeoDataFrame,
                     mpa: MultiPolygon) -> gpd.GeoDataFrame:
    """
    Takes in the steps from add_inside_flags and the dissolved MPAs. Returns
    the steps with the column mpa_distance_km, which is the distance from the
    first location of each step to the nearest boundary of the MPAs. The
    distance is the same for a location inside and outside the MPAs.
    """
    edges = get_parts(mpa).boundary
    points = gpd.GeoSeries(gpd.points_from_xy(steps["x0"], steps["y0"]),
                           crs=PROJECTED_CRS)
    _, distance = edges.sindex.nearest(points, return_all=False,
                                       return_distance=True)
    steps = steps.copy()
    steps["mpa_distance_km"] = distance / 1000
    return steps


def make_features(steps: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Takes in the steps from add_mpa_distance. Returns one row for each step
    that has a speed of at most MAX_SPEED and two steps right before it that
    also have such a speed. The column speed_kmh is the speed to predict, and
    the columns in FEATURES are known at the start of the step: the speeds and
    time of the steps before, the direction of the step before as an east and
    a north part, how much the turtle turned between the two steps before as a
    sine and cosine, and whether the turtle is inside the MPAs and how far it
    is from their boundary.
    """
    speed = steps["speed_kmh"].where(steps["speed_kmh"] <= MAX_SPEED)

    # the direction of each step, which is 0 if the step is shorter than 1 m
    azimuth, _, meters = Geod(ellps="WGS84").inv(
        steps["lon0"].to_numpy(), steps["lat0"].to_numpy(),
        steps["lon1"].to_numpy(), steps["lat1"].to_numpy())
    moved = meters > 1
    east = pd.Series(np.where(moved, np.sin(np.radians(azimuth)), 0),
                     index=steps.index)
    north = pd.Series(np.where(moved, np.cos(np.radians(azimuth)), 0),
                      index=steps.index)

    # a step is right before another step if their indexes differ by 1
    before1 = steps.index.to_series().diff() == 1
    before2 = before1 & before1.shift(fill_value=False)
    east1, north1 = east.shift(1), north.shift(1)
    east2, north2 = east.shift(2), north.shift(2)

    table = pd.DataFrame({
        "turtle": steps["turtle"],
        "speed_kmh": speed,
        "speed_lag1": speed.shift(1).where(before1),
        "speed_lag2": speed.shift(2).where(before2),
        "hours_lag1": steps["hours"].shift(1).where(before1),
        "heading_east": east1.where(before1),
        "heading_north": north1.where(before1),
        "turn_sin": (east1 * north2 - north1 * east2).where(before2),
        "turn_cos": (north1 * north2 + east1 * east2).where(before2),
        "mpa_distance_km": steps["mpa_distance_km"],
        "inside_mpa": steps["start_inside"].astype(int)})
    table = table.dropna(subset=["speed_kmh", "speed_lag1", "speed_lag2"])
    return table.reset_index(drop=True)


def assign_folds(sizes: pd.Series, n_folds: int) -> pd.Series:
    """
    Takes in the number of steps of each turtle, indexed by the name of the
    turtle, and a number of folds. Returns the fold from 1 to n_folds of each
    turtle. A turtle is never split between folds. The names of the turtles
    start with the nesting site, Ich for Ichinomiya and Oki for Okinoerabu,
    and the turtles of each site are spread evenly over the folds. So each
    fold has at least one turtle of each site, and so does the rest of the
    turtles. The largest turtles are placed first, each into the fold with the
    fewest turtles of its site and then the fewest steps.
    """
    site_counts = {"Ich": [0] * n_folds, "Oki": [0] * n_folds}
    load = [0] * n_folds
    folds = {}
    for turtle in sorted(sizes.index, key=lambda name: (-sizes[name], name)):
        counts = site_counts[turtle[:3]]
        fewest = [fold for fold in range(n_folds)
                  if counts[fold] == min(counts)]
        fold = min(fewest, key=lambda number: load[number])
        folds[turtle] = fold + 1
        counts[fold] += 1
        load[fold] += sizes[turtle]
    return pd.Series(folds).loc[sizes.index]


def make_forest(params: dict) -> RandomForestRegressor:
    """
    Takes in a dictionary with the settings of a random forest. Returns a
    random forest with these settings.
    """
    return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)


def tune_forest(train: pd.DataFrame, sizes: pd.Series,
                grid: dict = FOREST_GRID) -> dict:
    """
    Takes in the rows of the training turtles from make_features, the number
    of steps of each of these turtles and a grid of settings. Splits the
    training turtles into N_INNER_FOLDS folds. For each combination of the
    settings, trains a forest on all but one fold and predicts the speeds of
    the fold, for each fold. Returns the settings with the smallest root mean
    squared error over all of the predictions.
    """
    inner = train["turtle"].map(assign_folds(sizes, N_INNER_FOLDS))
    best_rmse = float("inf")
    for params in ParameterGrid(grid):
        errors = []
        for fold in range(1, N_INNER_FOLDS + 1):
            fit = train[inner != fold]
            valid = train[inner == fold]
            model = make_forest(params).fit(fit[FEATURES], fit["speed_kmh"])
            predicted = model.predict(valid[FEATURES])
            errors.extend((predicted - valid["speed_kmh"]) ** 2)
        rmse = np.sqrt(np.mean(errors))
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = params
    return best_params


def cross_validate(table: pd.DataFrame, sizes: pd.Series,
                   grid: dict = FOREST_GRID) -> tuple:
    """
    Takes in the table from make_features, the number of steps of each turtle
    and a grid of settings. Splits the turtles into N_OUTER_FOLDS folds with
    assign_folds. For each fold, picks the settings with tune_forest using
    only the other turtles, trains a forest on them and predicts the speeds of
    the turtles of the fold. Returns a table with the observed speed, the
    prediction of the forest and the prediction of the persistence baseline
    (the speed of the step before) of every row, and a table with the
    settings picked for each fold.
    """
    folds = assign_folds(sizes, N_OUTER_FOLDS)
    predictions = []
    chosen = []
    for fold in range(1, N_OUTER_FOLDS + 1):
        test_turtles = folds.index[folds == fold]
        train = table[~table["turtle"].isin(test_turtles)]
        test = table[table["turtle"].isin(test_turtles)]

        params = tune_forest(train, sizes.drop(test_turtles), grid)
        model = make_forest(params).fit(train[FEATURES], train["speed_kmh"])
        predictions.append(pd.DataFrame({
            "fold": fold,
            "turtle": test["turtle"],
            "observed": test["speed_kmh"],
            "random forest": model.predict(test[FEATURES]),
            "persistence": test["speed_lag1"]}))
        chosen.append({"fold": fold, **params})
    return pd.concat(predictions), pd.DataFrame(chosen)


def score_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in the predictions from cross_validate. Returns the number of rows,
    the root mean squared error (rmse), the mean absolute error (mae) and the
    r2 of the forest and the baseline for each fold and for all folds
    together, which has the fold all.
    """
    groups = list(predictions.groupby("fold")) + [("all", predictions)]
    rows = []
    for fold, group in groups:
        for method in METHODS:
            rows.append({
                "fold": fold, "method": method, "rows": len(group),
                "rmse": root_mean_squared_error(
                    group["observed"], group[method]),
                "mae": mean_absolute_error(group["observed"], group[method]),
                "r2": r2_score(group["observed"], group[method])})
    return pd.DataFrame(rows)


def plot_rq3_predictions(predictions: pd.DataFrame, filename: str) -> None:
    """
    Takes in the predictions from cross_validate and a file name. Saves two
    plots side by side to the file, with the observed speed of every row
    tested against the speed predicted by the forest and by the persistence
    baseline. The figure has a caption.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, method in zip(axes, METHODS):
        axis.scatter(predictions["observed"], predictions[method], s=5,
                     alpha=0.3, label="rows tested")
        axis.plot([0, 10], [0, 10], color="black", linestyle="--",
                  label="perfect prediction")
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 10)
        axis.legend(loc="upper left")
        axis.set_xlabel("Observed speed (km/h)")
        axis.set_ylabel("Predicted speed (km/h)")
        axis.set_title(method.capitalize())
    figure.suptitle("Observed and predicted speed of the turtles")
    add_caption("The random forest predicts slower speeds better but almost "
                "always fails to predict observed speeds above 4 km/h. The "
                "persistence predictions are scattered and not accurate "
                "overall.")
    eda.save_figure(filename)


# putting it all together

def main():
    fixes = clean_tracking(load_tracking())
    poly = load_polygons()
    extent = poly.total_bounds
    steps = make_steps(fixes, extent)
    areas = select_areas(poly)
    mpa = dissolve_areas(areas)
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    print("rows after cleaning:", len(fixes))
    print("rows inside the extent:", in_extent(fixes, extent).sum())
    print("steps:", len(steps))

    print("\nRQ1: distance outside the MPAs")
    steps = add_unprotected(steps, mpa)
    table = rq1_table(steps)
    print(table)
    table.to_csv(os.path.join(RESULTS_FOLDER, "rq1_table.csv"))
    plot_rq1_distances(
        table, os.path.join(RESULTS_FOLDER, "rq1_distances.png"))
    plot_rq1_map(areas, steps, os.path.join(RESULTS_FOLDER, "rq1_map.png"))

    print("\nRQ2: speed inside and outside the MPAs")
    rq2_steps = prepare_rq2(steps, mpa)
    summary = speed_summary(rq2_steps)
    medians = turtle_medians(rq2_steps)
    print(summary)
    print(medians)
    summary.to_csv(os.path.join(RESULTS_FOLDER, "rq2_summary.csv"))
    medians.to_csv(os.path.join(RESULTS_FOLDER, "rq2_turtles.csv"))
    plot_rq2_turtles(
        medians, os.path.join(RESULTS_FOLDER, "rq2_turtles.png"))

    print("\nRQ3: predicting the speed")
    steps = add_mpa_distance(add_inside_flags(steps, mpa), mpa)
    table = make_features(steps)
    sizes = steps.groupby("turtle").size()
    predictions, chosen = cross_validate(table, sizes)
    scores = score_table(predictions)
    print(scores)
    print(chosen)
    predictions.to_csv(os.path.join(RESULTS_FOLDER, "rq3_predictions.csv"))
    scores.to_csv(os.path.join(RESULTS_FOLDER, "rq3_scores.csv"))
    chosen.to_csv(os.path.join(RESULTS_FOLDER, "rq3_chosen.csv"))
    plot_rq3_predictions(
        predictions, os.path.join(RESULTS_FOLDER, "rq3_predictions.png"))


if __name__ == "__main__":
    main()
