"""
Yu Harada
CSE 163 AA

This program runs the third research question of the sea turtle migration
project:
RQ3: whether a random forest can predict the speed of a turtle from its
earlier speeds, its heading and its distance to the MPAs better than the speed
of the step before
It uses the data preparation and the functions for the MPAs of analysis_1.py.
"""
import os

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from pyproj import Geod
from shapely.geometry import MultiPolygon
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ParameterGrid

import analysis_1
import eda

# the folds that test the model, and the folds inside the training turtles
# that choose the settings of the model
N_OUTER_FOLDS = 4
N_INNER_FOLDS = 3
SEED = 163
# the settings of the random forest that are tried
FOREST_GRID = {"n_estimators": [300],
               "max_depth": [8, None],
               "min_samples_leaf": [10, 30, 100],
               "max_features": [0.5, 1.0]}
# the columns that the random forest uses to predict the speed
FEATURES = ["speed_lag1", "speed_lag2", "hours_lag1",
            "heading_east", "heading_north", "turn_sin", "turn_cos",
            "mpa_distance_km", "inside_mpa"]
METHODS = ["random forest", "persistence"]


# RQ3

def add_mpa_distance(steps: gpd.GeoDataFrame,
                     mpa: MultiPolygon) -> gpd.GeoDataFrame:
    """
    Takes in the steps from add_inside_flags and the dissolved MPAs. Returns
    the steps with the column mpa_distance_km, which is the distance from the
    first location of each step to the nearest boundary of the MPAs. The
    distance is the same for a location inside and outside the MPAs.
    """
    edges = analysis_1.get_parts(mpa).boundary
    points = gpd.GeoSeries(gpd.points_from_xy(steps["x0"], steps["y0"]),
                           crs=analysis_1.PROJECTED_CRS)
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
    speed = steps["speed_kmh"].where(
        steps["speed_kmh"] <= analysis_1.MAX_SPEED)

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
    analysis_1.add_caption(
        "The random forest predicts slower speeds better but almost always "
        "fails to predict observed speeds above 4 km/h. The persistence "
        "predictions are scattered and not accurate overall.")
    eda.save_figure(filename)


# putting it all together

def main():
    fixes = analysis_1.clean_tracking(analysis_1.load_tracking())
    poly = analysis_1.load_polygons()
    steps = analysis_1.make_steps(fixes, poly.total_bounds)
    mpa = analysis_1.dissolve_areas(analysis_1.select_areas(poly))
    os.makedirs(analysis_1.RESULTS_FOLDER, exist_ok=True)

    print("steps:", len(steps))

    print("\nRQ3: predicting the speed")
    steps = analysis_1.add_inside_flags(steps, mpa)
    steps = add_mpa_distance(steps, mpa)
    table = make_features(steps)
    sizes = steps.groupby("turtle").size()
    predictions, chosen = cross_validate(table, sizes)
    scores = score_table(predictions)
    print(scores)
    print(chosen)
    folder = analysis_1.RESULTS_FOLDER
    predictions.to_csv(os.path.join(folder, "rq3_predictions.csv"))
    scores.to_csv(os.path.join(folder, "rq3_scores.csv"))
    chosen.to_csv(os.path.join(folder, "rq3_chosen.csv"))
    plot_rq3_predictions(
        predictions, os.path.join(folder, "rq3_predictions.png"))


if __name__ == "__main__":
    main()
