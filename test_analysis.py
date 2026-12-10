"""
Yu Harada
CSE 163 AA

This program tests the functions in analysis_1.py.
"""
import os
import tempfile
from typing import Any, Callable

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, MultiPolygon, box

import analysis_1
import analysis_2


def figure_is_saved(filename: str) -> bool:
    """
    Takes in a file name and returns whether a figure file that is not empty
    was saved with that name.
    """
    return os.path.exists(filename) and os.path.getsize(filename) > 1000


def make_mpa() -> MultiPolygon:
    """
    Returns two square MPAs made up for the tests, in meters. The first goes
    from 0 to 10,000 in x and in y, and the second from 20,000 to 30,000 in x
    and from 0 to 10,000 in y.
    """
    return MultiPolygon([box(0, 0, 10000, 10000), box(20000, 0, 30000, 10000)])


def make_lines(coords: list) -> gpd.GeoDataFrame:
    """
    Takes in a list of tuples of the x and y meters of the start and the end
    of a step. Returns steps like the ones from make_steps, with the columns
    that the tests need.
    """
    lines = [LineString([(x0, y0), (x1, y1)]) for x0, y0, x1, y1 in coords]
    steps = gpd.GeoDataFrame({"turtle": ["a"] * len(coords)}, geometry=lines,
                             crs=analysis_1.PROJECTED_CRS)
    steps["x0"] = [coord[0] for coord in coords]
    steps["y0"] = [coord[1] for coord in coords]
    steps["x1"] = [coord[2] for coord in coords]
    steps["y1"] = [coord[3] for coord in coords]
    steps["length_km"] = steps.length / 1000
    return steps


def test_clean_tracking_small() -> None:
    """
    Tests the function clean_tracking on a small table made up for the test.
    """
    trk = pd.DataFrame({
        "tag-local-identifier": [2, 1, 1, 1, 1, 1],
        "timestamp": pd.to_datetime([
            "2016-01-01", "2016-01-03", "2016-01-01", "2016-01-02",
            "2016-01-04", "2016-01-05"]),
        "location-long": [1.0, 1.0, 1.0, 1.0, 1.0, None],
        "location-lat": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "argos:lc": ["B", "A", "B", "Z", "A", "A"],
        "manually-marked-outlier": [None, None, None, None, True, None]})
    fixes = analysis_1.clean_tracking(trk)
    # the Z row, the outlier and the row with no longitude are dropped
    assert len(fixes) == 3
    # the rows are sorted by turtle and then by time
    assert list(fixes["tag-local-identifier"]) == [1, 1, 2]
    assert list(fixes["timestamp"]) == list(pd.to_datetime(
        ["2016-01-01", "2016-01-03", "2016-01-01"]))
    assert list(fixes.index) == [0, 1, 2]


def test_in_extent_small() -> None:
    """
    Tests the function in_extent on a small table made up for the test.
    """
    extent = np.array([120.0, 20.0, 150.0, 40.0])
    fixes = pd.DataFrame({
        "location-long": [120.0, 135.0, 150.1, 135.0, -170.0],
        "location-lat": [20.0, 30.0, 30.0, 40.1, 30.0]})
    # the edges of the extent count as inside
    assert list(analysis_1.in_extent(fixes, extent)) == [
        True, True, False, False, False]


def test_select_areas_small() -> None:
    """
    Tests the function select_areas on a small table made up for the test.
    """
    poly = gpd.GeoDataFrame({
        "STATUS": ["Designated", "Proposed", "Inscribed", "Designated"],
        "REALM": ["Marine", "Marine", "Marine", "Coastal"]},
        geometry=[box(0, 0, 1, 1)] * 4)
    assert list(analysis_1.select_areas(poly).index) == [0, 2]


def test_dissolve_areas_small() -> None:
    """
    Tests the function dissolve_areas on a small table made up for the test.
    """
    # the two squares overlap, so they are dissolved into one polygon
    areas = gpd.GeoDataFrame(
        {"STATUS": ["Designated"] * 2}, crs=analysis_1.GEOGRAPHIC_CRS,
        geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3)])
    mpa = analysis_1.dissolve_areas(areas)
    assert mpa.geom_type == "Polygon"
    assert len(analysis_1.get_parts(mpa)) == 1
    # the area is smaller than the sum of the two areas, which count the
    # overlap twice
    total = areas.to_crs(analysis_1.PROJECTED_CRS).area.sum()
    assert mpa.area < total


def test_make_steps_small() -> None:
    """
    Tests the function make_steps on a small table made up for the test.
    """
    # turtle 1 has its third row outside of the extent, and the last two rows
    # of turtle 2 have the same time
    fixes = pd.DataFrame({
        "tag-local-identifier": [1, 1, 1, 1, 2, 2, 2],
        "individual-local-identifier": ["a"] * 4 + ["b"] * 3,
        "timestamp": pd.to_datetime([
            "2016-01-01 00:00", "2016-01-01 10:00", "2016-01-01 20:00",
            "2016-01-02 06:00", "2016-01-01 00:00", "2016-01-01 10:00",
            "2016-01-01 10:00"], utc=True),
        "location-long": [130.0, 130.1, 170.0, 130.2, 131.0, 131.1, 131.1],
        "location-lat": [30.0, 30.0, 30.0, 30.0, 25.0, 25.0, 25.0]})
    extent = np.array([120.0, 20.0, 150.0, 40.0])
    steps = analysis_1.make_steps(fixes, extent)

    # only one step of turtle 1 has both rows inside the extent
    assert list(steps.index) == [1, 5, 6]
    assert list(steps["turtle"]) == ["a", "b", "b"]
    assert list(steps["hours"]) == [10.0, 10.0, 0.0]
    # 0.1 degrees of longitude at 30 degrees north is about 9.65 km
    assert abs(steps["length_km"].iloc[0] - 9.65) < 0.05
    assert np.isclose(steps["speed_kmh"].iloc[0],
                      steps["length_km"].iloc[0] / 10)
    # the two rows at the same place and time have no speed
    assert steps["length_km"].iloc[2] == 0
    assert np.isnan(steps["speed_kmh"].iloc[2])
    assert steps.crs == analysis_1.PROJECTED_CRS


def test_add_unprotected_small() -> None:
    """
    Tests the function add_unprotected on steps made up for the test.
    """
    steps = make_lines([
        (-5000, 5000, 5000, 5000),     # half inside the first MPA
        (2000, 2000, 8000, 2000),      # fully inside the first MPA
        (12000, 5000, 18000, 5000),    # fully outside, between the MPAs
        (-5000, 5000, 35000, 5000)])   # crosses both MPAs
    result = analysis_1.add_unprotected(steps, make_mpa())
    assert np.allclose(result["unprotected_km"], [5, 0, 6, 20])
    assert np.allclose(result["protected_km"], [5, 6, 0, 20])
    assert len(result["unprotected_geometry"]) == 4


def test_rq1_table_small() -> None:
    """
    Tests the function rq1_table on a small table made up for the test.
    """
    steps = pd.DataFrame({
        "turtle": ["a", "a", "b"],
        "length_km": [10.0, 30.0, 20.0],
        "protected_km": [10.0, 10.0, 0.0],
        "unprotected_km": [0.0, 20.0, 20.0]})
    table = analysis_1.rq1_table(steps)
    assert list(table.index) == ["a", "b", "All turtles"]
    assert list(table["length_km"]) == [40.0, 20.0, 60.0]
    assert list(table["protected_km"]) == [20.0, 0.0, 20.0]
    assert list(table["unprotected_km"]) == [20.0, 20.0, 40.0]
    # the proportion of all turtles comes from the summed distances
    assert list(table["proportion_unprotected"]) == [0.5, 1.0, 40 / 60]


def test_points_in_mpa_small() -> None:
    """
    Tests the functions points_in_mpa and add_inside_flags on points and steps
    made up for the test.
    """
    mpa = make_mpa()
    x = pd.Series([5000, 0, 15000, 25000])
    y = pd.Series([5000, 5000, 5000, 5000])
    # the point on the boundary counts as inside
    assert list(analysis_1.points_in_mpa(x, y, mpa)) == [
        True, True, False, True]

    steps = make_lines([(5000, 5000, 15000, 5000), (15000, 5000, 25000, 5000)])
    flagged = analysis_1.add_inside_flags(steps, mpa)
    assert list(flagged["start_inside"]) == [True, False]
    assert list(flagged["end_inside"]) == [False, True]


def test_prepare_rq2_small() -> None:
    """
    Tests the function prepare_rq2 on steps made up for the test.
    """
    steps = make_lines([
        (1000, 1000, 2000, 1000),      # inside
        (15000, 1000, 16000, 1000),    # outside
        (5000, 1000, 15000, 1000),     # crosses the boundary
        (1000, 2000, 2000, 2000),      # inside but too fast
        (15000, 2000, 16000, 2000),    # outside but has no speed
        (15000, 3000, 16000, 3000)])   # outside but has an infinite speed
    steps["speed_kmh"] = [1.0, 2.0, 3.0, 11.0, np.nan, np.inf]
    result = analysis_1.prepare_rq2(steps, make_mpa())
    assert list(result.index) == [0, 1]
    assert list(result["zone"]) == ["inside", "outside"]


def test_speed_summary_small() -> None:
    """
    Tests the function speed_summary on a small table made up for the test.
    """
    steps = pd.DataFrame({
        "zone": ["inside"] * 3 + ["outside"] * 4,
        "speed_kmh": [1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 8.0]})
    table = analysis_1.speed_summary(steps)
    assert list(table.index) == ["inside", "outside"]
    assert list(table["steps"]) == [3, 4]
    assert list(table["mean"]) == [2.0, 5.0]
    assert list(table["median"]) == [2.0, 5.0]
    assert list(table["q1"]) == [1.5, 3.5]
    assert list(table["q3"]) == [2.5, 6.5]
    assert np.allclose(table["std"], [1.0, np.sqrt(20 / 3)])


def test_turtle_medians_small() -> None:
    """
    Tests the function turtle_medians on a small table made up for the test.
    """
    # turtle a has 10 steps in both zones, b has only 3 inside and c has none
    steps = pd.DataFrame({
        "turtle": ["a"] * 20 + ["b"] * 15 + ["c"] * 10,
        "zone": (["inside"] * 10 + ["outside"] * 10
                 + ["inside"] * 3 + ["outside"] * 12 + ["outside"] * 10),
        "speed_kmh": ([1.0] * 10 + [2.0] * 10 + [0.5] * 3 + [3.0] * 12
                      + [4.0] * 10)})
    table = analysis_1.turtle_medians(steps)
    assert list(table.index) == ["a", "b", "c"]
    assert list(table["inside_steps"]) == [10, 3, 0]
    assert list(table["outside_steps"]) == [10, 12, 10]
    assert list(table["inside_median"][:2]) == [1.0, 0.5]
    assert np.isnan(table["inside_median"]["c"])
    assert list(table["outside_median"]) == [2.0, 3.0, 4.0]
    assert list(table["compared"]) == [True, False, False]


def test_add_mpa_distance_small() -> None:
    """
    Tests the function add_mpa_distance on steps made up for the test.
    """
    # the distance is the same inside and outside the MPAs
    steps = make_lines([
        (5000, 5000, 0, 0),     # inside, 5 km from the boundary
        (5000, 1000, 0, 0),     # inside, 1 km from the boundary
        (-3000, 5000, 0, 0),    # outside, 3 km from the first MPA
        (15000, 5000, 0, 0)])   # outside, 5 km from both MPAs
    result = analysis_2.add_mpa_distance(steps, make_mpa())
    assert np.allclose(result["mpa_distance_km"], [5, 1, 3, 5])


def make_walk(speeds: list, index: list) -> pd.DataFrame:
    """
    Takes in the speeds and the indexes of steps of one turtle. Returns steps
    like the ones from add_mpa_distance that are made up for the tests. Each
    step takes 10 hours. The steps alternate between going east and going
    north, beginning with east, and the turtle is inside the MPAs from the
    third step on.
    """
    lon, lat = 130.0, 30.0
    rows = []
    for number in range(len(speeds)):
        new_lon, new_lat = lon, lat
        if number % 2 == 0:
            new_lon += 0.1
        else:
            new_lat += 0.1
        rows.append({"lon0": lon, "lat0": lat, "lon1": new_lon,
                     "lat1": new_lat})
        lon, lat = new_lon, new_lat
    steps = pd.DataFrame(rows, index=index)
    steps["turtle"] = "Ich-1"
    steps["hours"] = 10.0
    steps["speed_kmh"] = speeds
    steps["start_inside"] = [number >= 2 for number in range(len(speeds))]
    steps["mpa_distance_km"] = [10.0 * (number + 1)
                                for number in range(len(speeds))]
    return steps


def test_make_features_small() -> None:
    """
    Tests the function make_features on steps made up for the test.
    """
    # the last step has a gap before it, so it is not used
    steps = make_walk([1.0, 2.0, 3.0, 4.0, 5.0], [10, 11, 12, 13, 15])
    table = analysis_2.make_features(steps)
    assert list(table.columns) == (
        ["turtle", "speed_kmh"] + analysis_2.FEATURES)
    # only the steps 12 and 13 have two steps right before them
    assert len(table) == 2
    assert list(table["speed_kmh"]) == [3.0, 4.0]
    assert list(table["speed_lag1"]) == [2.0, 3.0]
    assert list(table["speed_lag2"]) == [1.0, 2.0]
    assert list(table["hours_lag1"]) == [10.0, 10.0]
    # step 12 follows a step going north that follows a step going east, which
    # is a turn to the left, and step 13 follows a turn to the right
    assert np.allclose(table["heading_east"], [0, 1], atol=0.01)
    assert np.allclose(table["heading_north"], [1, 0], atol=0.01)
    assert np.allclose(table["turn_sin"], [-1, 1], atol=0.01)
    assert np.allclose(table["turn_cos"], [0, 0], atol=0.01)
    # the values of the steps 12 and 13, which are the third and the fourth
    assert list(table["mpa_distance_km"]) == [30.0, 40.0]
    assert list(table["inside_mpa"]) == [1, 1]


def test_make_features_speed_limit_small() -> None:
    """
    Tests that make_features leaves out rows that need a speed above MAX_SPEED
    or a speed that is not a number.
    """
    # steps 3 (too fast) and 6 (not a number) break every row that needs them
    # for itself or as one of the two steps before it
    steps = make_walk([1.0, 2.0, 3.0, 20.0, 5.0, 6.0, np.nan, 8.0, 9.0],
                      list(range(9)))
    table = analysis_2.make_features(steps)
    assert list(table["speed_kmh"]) == [3.0]


def test_make_features_no_move_small() -> None:
    """
    Tests that make_features gives a step that does not move no direction.
    """
    steps = make_walk([1.0, 2.0, 3.0], [0, 1, 2])
    steps.loc[1, "lon1"] = steps.loc[1, "lon0"]
    steps.loc[1, "lat1"] = steps.loc[1, "lat0"]
    table = analysis_2.make_features(steps)
    assert len(table) == 1
    assert table["heading_east"].iloc[0] == 0
    assert table["heading_north"].iloc[0] == 0


def test_assign_folds_small() -> None:
    """
    Tests the function assign_folds on a small table made up for the test.
    """
    sizes = pd.Series({
        "Ich-1": 100, "Ich-2": 80, "Ich-3": 60, "Ich-4": 40,
        "Oki-1": 90, "Oki-2": 70, "Oki-3": 50, "Oki-4": 30, "Oki-5": 20,
        "Oki-6": 10})
    folds = analysis_2.assign_folds(sizes, 2)
    # worked out by hand, placing the largest turtle first
    assert dict(folds) == {
        "Ich-1": 1, "Ich-2": 2, "Ich-3": 1, "Ich-4": 2,
        "Oki-1": 2, "Oki-2": 1, "Oki-3": 2, "Oki-4": 1, "Oki-5": 1,
        "Oki-6": 2}
    assert list(folds.index) == list(sizes.index)
    # every fold has turtles of both sites
    for fold in [1, 2]:
        names = folds.index[folds == fold]
        assert any(name.startswith("Ich") for name in names)
        assert any(name.startswith("Oki") for name in names)


def make_model_table() -> pd.DataFrame:
    """
    Returns a table like the one from make_features made up for the tests.
    There are 8 turtles with 30 rows each and the speed is exactly half of the
    speed of the step before, plus 1, so a model can learn it.
    """
    generator = np.random.default_rng(163)
    turtles = ["Ich-1", "Ich-2", "Ich-3", "Ich-4",
               "Oki-1", "Oki-2", "Oki-3", "Oki-4"]
    table = pd.DataFrame(
        generator.uniform(0, 8, size=(240, len(analysis_2.FEATURES))),
        columns=analysis_2.FEATURES)
    table["turtle"] = np.repeat(turtles, 30)
    table["speed_kmh"] = table["speed_lag1"] * 0.5 + 1
    return table


SMALL_GRID = {"n_estimators": [10], "min_samples_leaf": [1, 1000]}


def test_tune_forest_small() -> None:
    """
    Tests the function tune_forest on a table made up for the test.
    """
    table = make_model_table()
    sizes = table["turtle"].value_counts().sort_index()
    params = analysis_2.tune_forest(table, sizes, SMALL_GRID)
    # one leaf for all rows predicts the mean, which is much worse
    assert params == {"n_estimators": 10, "min_samples_leaf": 1}


def test_cross_validate_small() -> None:
    """
    Tests the function cross_validate on a table made up for the test.
    """
    table = make_model_table()
    sizes = table["turtle"].value_counts().sort_index()
    predictions, chosen = analysis_2.cross_validate(table, sizes, SMALL_GRID)

    # every row is tested once and each turtle is in one fold
    assert len(predictions) == len(table)
    assert sorted(predictions.index) == sorted(table.index)
    assert (predictions.groupby("turtle")["fold"].nunique() == 1).all()
    assert sorted(predictions["fold"].unique()) == [1, 2, 3, 4]
    # each fold tests 1 Ichinomiya turtle and 1 Okinoerabu turtle
    for fold, group in predictions.groupby("fold"):
        sites = sorted(name[:3] for name in group["turtle"].unique())
        assert sites == ["Ich", "Oki"]
    assert list(chosen["fold"]) == [1, 2, 3, 4]
    assert (chosen["min_samples_leaf"] == 1).all()

    # the baseline is the speed of the step before
    assert np.allclose(predictions["persistence"],
                       table.loc[predictions.index, "speed_lag1"])
    assert np.allclose(predictions["observed"],
                       table.loc[predictions.index, "speed_kmh"])
    scores = analysis_2.score_table(predictions)
    forest = scores[scores["method"] == "random forest"]
    baseline = scores[scores["method"] == "persistence"]
    assert (forest["rmse"].to_numpy() < baseline["rmse"].to_numpy()).all()


def test_score_table_small() -> None:
    """
    Tests the function score_table on predictions made up for the test.
    """
    predictions = pd.DataFrame({
        "fold": [1, 1, 2, 2],
        "observed": [1.0, 3.0, 2.0, 4.0],
        "random forest": [2.0, 2.0, 2.0, 4.0],
        "persistence": [1.0, 3.0, 3.0, 3.0]})
    scores = analysis_2.score_table(predictions)
    assert len(scores) == 6
    assert list(scores["fold"]) == [1, 1, 2, 2, "all", "all"]
    assert list(scores["method"]) == ["random forest", "persistence"] * 3
    assert list(scores["rows"]) == [2, 2, 2, 2, 4, 4]
    assert np.allclose(scores["rmse"], [1, 0, 0, 1] + [np.sqrt(0.5)] * 2)
    assert np.allclose(scores["mae"], [1, 0, 0, 1, 0.5, 0.5])
    # the mean of the observed speeds is 2.5, so the total squared difference
    # is 5, and the squared errors of both methods add up to 2
    assert np.allclose(scores["r2"][4:], [0.6, 0.6])


def test_plots_small() -> None:
    """
    Tests the four plot functions on small tables made up for the test by
    checking that they save figures.
    """
    steps = analysis_1.add_unprotected(
        make_lines([(-5000, 5000, 5000, 5000), (12000, 5000, 18000, 5000)]),
        make_mpa())
    table = analysis_1.rq1_table(steps)
    areas = gpd.GeoDataFrame(
        {"STATUS": ["Designated"]}, geometry=[box(130, 30, 131, 31)],
        crs=analysis_1.GEOGRAPHIC_CRS)
    medians = pd.DataFrame({
        "inside_median": [1.0, 2.0], "outside_median": [2.0, 3.0],
        "compared": [True, True]}, index=["a", "b"])
    values = np.linspace(0.5, 9.5, 30)
    predictions = pd.DataFrame({
        "observed": values, "random forest": values[::-1],
        "persistence": np.roll(values, 1)})
    test_plots(table, areas, steps, medians, predictions)


def test_plots(table: pd.DataFrame, areas: gpd.GeoDataFrame,
               steps: gpd.GeoDataFrame, medians: pd.DataFrame,
               predictions: pd.DataFrame) -> None:
    """
    Takes in the inputs of the four plot functions. Tests the functions by
    checking that each of them saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        analysis_1.plot_rq1_distances(table, filename)
        assert figure_is_saved(filename)
        os.remove(filename)
        analysis_1.plot_rq1_map(areas, steps, filename)
        assert figure_is_saved(filename)
        os.remove(filename)
        analysis_1.plot_rq2_turtles(medians, filename)
        assert figure_is_saved(filename)
        os.remove(filename)
        analysis_2.plot_rq3_predictions(predictions, filename)
        assert figure_is_saved(filename)


# tests on the real data

def test_load_tracking(trk: pd.DataFrame) -> None:
    """
    Tests the function load_tracking by checking the columns and the size of
    the data it returns.
    """
    assert trk.shape == (17360, 7)
    assert "individual-local-identifier" in trk.columns
    assert str(trk["timestamp"].dtype).endswith("UTC]")


def test_clean_tracking(fixes: pd.DataFrame) -> None:
    """
    Tests the function clean_tracking by checking the number of rows left and
    that no row of the removed kinds is left.
    """
    assert len(fixes) == 17225
    assert fixes["location-long"].notna().all()
    assert (fixes["argos:lc"] != "Z").all()
    assert fixes["manually-marked-outlier"].isna().all()
    assert fixes["tag-local-identifier"].nunique() == 12


def test_load_polygons(poly: gpd.GeoDataFrame) -> None:
    """
    Tests the function load_polygons by checking its columns and its extent.
    """
    assert sorted(poly.columns) == ["REALM", "STATUS", "geometry"]
    assert len(poly) == 529
    lon_min, lat_min, lon_max, lat_max = poly.total_bounds
    assert round(lon_min, 3) == 122.904
    assert round(lat_min, 3) == 21.018
    assert round(lon_max, 3) == 153.992
    assert round(lat_max, 3) == 45.599


def test_make_steps(fixes: pd.DataFrame, extent: np.ndarray,
                    steps: gpd.GeoDataFrame) -> None:
    """
    Tests the function make_steps by checking the number of rows inside the
    extent and the number of steps.
    """
    assert analysis_1.in_extent(fixes, extent).sum() == 12501
    assert len(steps) == 12454
    counts = steps["turtle"].value_counts()
    assert counts["Oki-3_tu96-5-16"] == 3072
    assert counts["Ich-3"] == 487
    assert (steps["hours"] >= 0).all()


def test_rq1(table: pd.DataFrame) -> None:
    """
    Tests the function rq1_table on the real steps by checking the numbers of
    the report.
    """
    total = table.loc["All turtles"]
    assert round(total["length_km"]) == 92588
    assert round(total["protected_km"]) == 5491
    assert round(total["unprotected_km"]) == 87097
    assert round(total["proportion_unprotected"], 3) == 0.941
    turtles = table.drop(index="All turtles")["proportion_unprotected"]
    assert round(turtles.min(), 3) == 0.437
    assert round(turtles.max(), 3) == 0.998
    assert round(turtles.median(), 3) == 0.959


def test_rq2(rq2_steps: pd.DataFrame, medians: pd.DataFrame) -> None:
    """
    Tests the functions prepare_rq2, speed_summary and turtle_medians on the
    real steps by checking the numbers of the report.
    """
    summary = analysis_1.speed_summary(rq2_steps)
    assert list(summary["steps"]) == [1102, 8860]
    assert list(summary["median"].round(2)) == [0.72, 1.49]
    assert list(summary["mean"].round(2)) == [1.35, 2.2]
    assert rq2_steps["speed_kmh"].max() <= analysis_1.MAX_SPEED

    used = medians[medians["compared"]]
    assert len(used) == 9
    assert (used["inside_median"] < used["outside_median"]).all()


def test_make_features(features: pd.DataFrame) -> None:
    """
    Tests the function make_features on the real steps by checking the number
    of rows and that there are no missing values.
    """
    assert len(features) == 7921
    assert features.notna().all().all()
    assert (features["speed_kmh"] <= analysis_1.MAX_SPEED).all()
    counts = features["turtle"].value_counts()
    assert counts["Ich-3"] == 9
    assert counts["Oki-3_tu96-5-16"] == 2127
    assert features["inside_mpa"].isin([0, 1]).all()
    assert (features["mpa_distance_km"] >= 0).all()


def test_assign_folds(sizes: pd.Series) -> None:
    """
    Tests the function assign_folds on the real turtles by checking the turtles
    in each fold.
    """
    folds = analysis_2.assign_folds(sizes, 4)
    tested = {fold: sorted(name[:5] for name in folds.index[folds == fold])
              for fold in [1, 2, 3, 4]}
    assert tested == {1: ["Ich-3", "Oki-3", "Oki-5"],
                      2: ["Ich-1", "Oki-1", "Oki-6"],
                      3: ["Ich-2", "Oki-7", "Oki-8"],
                      4: ["Ich-4", "Oki-2", "Oki-4"]}


def test_cross_validate(features: pd.DataFrame, predictions: pd.DataFrame,
                        chosen: pd.DataFrame) -> None:
    """
    Tests the functions cross_validate and score_table on the real data by
    checking the numbers of the report.
    """
    assert len(predictions) == len(features)
    assert list(chosen["fold"]) == [1, 2, 3, 4]

    scores = analysis_2.score_table(predictions)
    forest = scores[scores["method"] == "random forest"].set_index("fold")
    baseline = scores[scores["method"] == "persistence"].set_index("fold")
    assert list(forest["rows"]) == [2331, 2068, 1735, 1787, 7921]
    assert list(forest["rmse"].round(2)) == [1.90, 1.91, 1.98, 1.73, 1.88]
    assert list(baseline["rmse"].round(2)) == [2.62, 2.61, 2.63, 2.25, 2.54]
    assert list(forest["r2"].round(2)) == [0.01, 0.07, 0.09, 0.17, 0.08]
    assert list(baseline["r2"].round(2)) == [-0.87, -0.74, -0.61, -0.40, -0.67]
    assert (forest["rmse"] < baseline["rmse"]).all()


def run(test: Callable[..., None], *args: Any) -> None:
    """
    Takes in a test function and the arguments for it. Runs the test and
    prints its name when it passes.
    """
    test(*args)
    print(test.__name__, "passed")


def main():
    run(test_clean_tracking_small)
    run(test_in_extent_small)
    run(test_select_areas_small)
    run(test_dissolve_areas_small)
    run(test_make_steps_small)
    run(test_add_unprotected_small)
    run(test_rq1_table_small)
    run(test_points_in_mpa_small)
    run(test_prepare_rq2_small)
    run(test_speed_summary_small)
    run(test_turtle_medians_small)
    run(test_add_mpa_distance_small)
    run(test_make_features_small)
    run(test_make_features_speed_limit_small)
    run(test_make_features_no_move_small)
    run(test_assign_folds_small)
    run(test_tune_forest_small)
    run(test_cross_validate_small)
    run(test_score_table_small)
    run(test_plots_small)

    # the data and the results are made once and used by all of the tests
    trk = analysis_1.load_tracking()
    fixes = analysis_1.clean_tracking(trk)
    poly = analysis_1.load_polygons()
    extent = poly.total_bounds
    steps = analysis_1.make_steps(fixes, extent)
    areas = analysis_1.select_areas(poly)
    mpa = analysis_1.dissolve_areas(areas)
    steps = analysis_1.add_unprotected(steps, mpa)
    table = analysis_1.rq1_table(steps)
    rq2_steps = analysis_1.prepare_rq2(steps, mpa)
    medians = analysis_1.turtle_medians(rq2_steps)
    steps = analysis_1.add_inside_flags(steps, mpa)
    steps = analysis_2.add_mpa_distance(steps, mpa)
    features = analysis_2.make_features(steps)
    sizes = steps.groupby("turtle").size()
    predictions, chosen = analysis_2.cross_validate(features, sizes)

    run(test_load_tracking, trk)
    run(test_clean_tracking, fixes)
    run(test_load_polygons, poly)
    run(test_make_steps, fixes, extent, steps)
    run(test_rq1, table)
    run(test_rq2, rq2_steps, medians)
    run(test_make_features, features)
    run(test_assign_folds, sizes)
    run(test_cross_validate, features, predictions, chosen)
    run(test_plots, table, areas, steps, medians, predictions)
    print("\nall tests passed")


if __name__ == "__main__":
    main()
