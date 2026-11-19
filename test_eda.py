"""
Yu Harada
CSE 163 AA

This program tests the functions in eda.py.
"""
import contextlib
import io
import os
import tempfile
from typing import Any, Callable

import pandas as pd
import geopandas as gpd

import eda


def figure_is_saved(filename: str) -> bool:
    """
    Takes in a file name and returns whether a figure file that is not empty
    was saved with that name.
    """
    return os.path.exists(filename) and os.path.getsize(filename) > 1000


def test_missing_table_small() -> None:
    """
    Tests the function missing_table on a small table made up for the test.
    """
    df = pd.DataFrame({
        "a": [1, None, 3, None],
        "b": [1, 2, 3, 4],
        "c": [None, None, None, None]})
    table = eda.missing_table(df)
    assert list(table.index) == ["c", "a"]
    assert list(table["rows missing"]) == [4, 2]
    assert list(table["% missing"]) == [100.0, 50.0]


def test_get_scl_mm_small() -> None:
    """
    Tests the function get_scl_mm on a small table made up for the test.
    """
    df = pd.DataFrame({"animal-comments": ["SCL 768 mm", "SCL 915 mm"]})
    scl_mm = eda.get_scl_mm(df)
    assert list(scl_mm) == [768.0, 915.0]
    assert scl_mm.name == "scl_mm"


def test_merge_datasets_small() -> None:
    """
    Tests the function merge_datasets on small tables made up for the test.
    """
    trk = pd.DataFrame({"tag-local-identifier": [1, 1, 2, 3]})
    ref = pd.DataFrame({
        "tag-id": [1, 2],
        "animal-comments": ["SCL 800 mm", "SCL 900 mm"],
        "tag-model": ["SRDL", "TAM-4410-3"]})
    merged = eda.merge_datasets(trk, ref)
    # all rows of the tracking data are kept, even turtle 3 with no match
    assert len(merged) == 4
    assert "tag-id" not in merged.columns
    assert list(merged["tag-model"][:3]) == ["SRDL", "SRDL", "TAM-4410-3"]
    assert pd.isna(merged["tag-model"][3])


def test_get_fixes_small() -> None:
    """
    Tests the function get_fixes on a small table made up for the test.
    """
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2016-01-03", "2016-01-01",
                                     "2016-01-02"]),
        "location-long": [1.0, None, 3.0],
        "location-lat": [1.0, 2.0, 3.0]})
    fixes = eda.get_fixes(df)
    # the row with no longitude is dropped and the rest are in time order
    assert len(fixes) == 2
    assert list(fixes["location-long"]) == [3.0, 1.0]


def test_placeholder_table_small() -> None:
    """
    Tests the function placeholder_table on a small table made up for the
    test.
    """
    poly = gpd.GeoDataFrame(
        {"a": ["Not Reported", "x", "Not Applicable", "x"],
         "b": ["Not Reported", "Not Reported", "Not Applicable", "y"],
         "c": ["x", "x", "x", "x"]},
        geometry=gpd.points_from_xy([0, 1, 2, 3], [0, 1, 2, 3]))
    table = eda.placeholder_table(poly)
    assert list(table.index) == ["b", "a"]
    assert list(table["rows missing"]) == [3, 2]
    assert list(table["% missing"]) == [75.0, 50.0]


# tests on the real data

def test_load_reference(ref: pd.DataFrame) -> None:
    """
    Tests the function load_reference by checking the size, the tag-id
    values and the tag-model counts of the data it returns.
    """
    assert ref.shape == (12, 16)

    tag_ids = ref["tag-id"].value_counts()
    assert len(tag_ids) == 12
    assert (tag_ids == 1).all()

    models = ref["tag-model"].value_counts()
    assert models["SRDL"] == 10
    assert models["TAM-4410-3"] == 2


def test_load_tracking(trk: pd.DataFrame) -> None:
    """
    Tests the function load_tracking by checking the size, the timestamp
    type and the summaries of the data it returns.
    """
    assert trk.shape == (17360, 34)
    assert str(trk["timestamp"].dtype).startswith("datetime64")

    summary = trk[["location-long", "location-lat"]].describe()
    assert summary["location-long"]["count"] == 17250
    assert round(summary["location-long"]["mean"], 2) == 97.88
    assert round(summary["location-long"]["std"], 2) == 102.5
    assert round(summary["location-long"]["min"], 2) == -180.0
    assert round(summary["location-long"]["max"], 2) == 179.95
    assert round(summary["location-lat"]["mean"], 2) == 32.97
    assert round(summary["location-lat"]["std"], 2) == 3.89
    assert round(summary["location-lat"]["min"], 2) == 26.1
    assert round(summary["location-lat"]["max"], 2) == 65.21

    assert trk["tag-local-identifier"].nunique() == 12
    assert trk["timestamp"].nunique() == 16630

    lc = trk["argos:lc"].value_counts()
    assert lc["B"] == 11492
    assert lc["A"] == 2623
    assert lc["1"] == 979
    assert lc["0"] == 838
    assert lc["2"] == 726
    assert lc["3"] == 567
    assert lc["Z"] == 25
    assert trk["argos:lc"].isna().sum() == 110

    outlier = trk["manually-marked-outlier"]
    assert outlier.isna().sum() == 17358
    assert outlier.value_counts()[True] == 2


def test_load_geodatabase(poly: gpd.GeoDataFrame, point: gpd.GeoDataFrame,
                          source: pd.DataFrame) -> None:
    """
    Tests the function load_geodatabase by checking the sizes of the three
    layers and the STATUS and REALM counts of the polygon layer.
    """
    assert poly.shape == (529, 34)
    assert point.shape == (31, 32)
    assert source.shape == (388, 13)
    assert "geometry" in poly.columns
    assert poly.isna().sum().sum() == 0

    status = poly["STATUS"].value_counts()
    assert len(status) == 2
    assert status["Designated"] == 527
    assert status["Inscribed"] == 2

    realm = poly["REALM"].value_counts()
    assert len(realm) == 2
    assert realm["Coastal"] == 349
    assert realm["Marine"] == 180


def test_missing_table(ref: pd.DataFrame, trk: pd.DataFrame) -> None:
    """
    Tests the function missing_table on the reference data and the tracking
    data.
    """
    table = eda.missing_table(ref)
    assert list(table.index) == ["deploy-off-date"]
    assert table["rows missing"]["deploy-off-date"] == 12
    assert table["% missing"]["deploy-off-date"] == 100

    table = eda.missing_table(trk)
    assert len(table) == 22
    assert table.index[0] == "manually-marked-outlier"
    assert table["rows missing"].iloc[0] == 17358
    assert round(table["% missing"].iloc[0], 2) == 99.99
    assert table["rows missing"]["location-long"] == 110
    assert table["rows missing"]["argos:iq"] == 612


def test_placeholder_table(poly: gpd.GeoDataFrame) -> None:
    """
    Tests the function placeholder_table on the polygon layer.
    """
    table = eda.placeholder_table(poly)
    assert len(table) == 13
    assert table.index[0] == "NO_TAKE"
    assert table["rows missing"]["NO_TAKE"] == 529
    assert table["rows missing"]["IUCN_CAT"] == 14
    assert round(table["% missing"]["IUCN_CAT"], 2) == 2.65
    assert table["rows missing"]["MANG_AUTH"] == 1


def test_get_scl_mm(ref: pd.DataFrame) -> None:
    """
    Tests the function get_scl_mm on the reference data by checking its
    summary.
    """
    summary = eda.get_scl_mm(ref).describe()
    assert summary["count"] == 12
    assert summary["mean"] == 827.0
    assert round(summary["std"], 2) == 45.42
    assert summary["min"] == 768.0
    assert summary["25%"] == 794.75
    assert summary["50%"] == 811.0
    assert summary["75%"] == 864.0
    assert summary["max"] == 915.0


def test_merge_datasets(ref: pd.DataFrame, trk: pd.DataFrame,
                        merged: pd.DataFrame) -> None:
    """
    Tests the function merge_datasets on the real data by checking the size
    of the merged data and that the original data does not change.
    """
    assert merged.shape == (17360, 49)
    assert "tag-id" not in merged.columns
    assert merged["tag-model"].isna().sum() == 0
    scl_mm = eda.get_scl_mm(merged)
    assert scl_mm.isna().sum() == 0
    assert scl_mm.min() == 768.0
    assert scl_mm.max() == 915.0
    assert ref.shape == (12, 16)
    assert trk.shape == (17360, 34)


def test_get_fixes(trk: pd.DataFrame) -> None:
    """
    Tests the function get_fixes on the real tracking data.
    """
    fixes = eda.get_fixes(trk)
    assert len(fixes) == 17250
    assert fixes["location-long"].isna().sum() == 0
    assert fixes["location-lat"].isna().sum() == 0
    assert fixes["timestamp"].is_monotonic_increasing


def test_plot_scl_boxplot(ref: pd.DataFrame) -> None:
    """
    Tests the function plot_scl_boxplot by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_scl_boxplot(eda.get_scl_mm(ref), filename)
        assert figure_is_saved(filename)


def test_plot_tag_model_bar(ref: pd.DataFrame) -> None:
    """
    Tests the function plot_tag_model_bar by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_tag_model_bar(ref, filename)
        assert figure_is_saved(filename)


def test_plot_longitude(trk: pd.DataFrame) -> None:
    """
    Tests the function plot_longitude by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_longitude(eda.get_fixes(trk), filename)
        assert figure_is_saved(filename)


def test_plot_latitude(trk: pd.DataFrame) -> None:
    """
    Tests the function plot_latitude by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_latitude(eda.get_fixes(trk), filename)
        assert figure_is_saved(filename)


def test_plot_status_map(poly: gpd.GeoDataFrame) -> None:
    """
    Tests the function plot_status_map by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_status_map(poly, filename)
        assert figure_is_saved(filename)


def test_plot_realm_map(poly: gpd.GeoDataFrame) -> None:
    """
    Tests the function plot_realm_map by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_realm_map(poly, filename)
        assert figure_is_saved(filename)


def test_plot_longitude_by_tag_model(merged: pd.DataFrame) -> None:
    """
    Tests the function plot_longitude_by_tag_model by checking that it saves
    a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_longitude_by_tag_model(eda.get_fixes(merged), filename)
        assert figure_is_saved(filename)


def test_plot_longitude_by_scl(merged: pd.DataFrame) -> None:
    """
    Tests the function plot_longitude_by_scl by checking that it saves a
    figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_longitude_by_scl(eda.get_fixes(merged), filename)
        assert figure_is_saved(filename)


def test_plot_paths_designated(poly: gpd.GeoDataFrame,
                               merged: pd.DataFrame) -> None:
    """
    Tests the function plot_paths_designated by checking that it saves a
    figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_paths_designated(poly, eda.get_fixes(merged), filename)
        assert figure_is_saved(filename)


def test_plot_paths_marine(poly: gpd.GeoDataFrame,
                           merged: pd.DataFrame) -> None:
    """
    Tests the function plot_paths_marine by checking that it saves a figure.
    """
    with tempfile.TemporaryDirectory() as folder:
        filename = os.path.join(folder, "figure.png")
        eda.plot_paths_marine(poly, eda.get_fixes(merged), filename)
        assert figure_is_saved(filename)


def test_save_figures(ref: pd.DataFrame, trk: pd.DataFrame,
                      poly: gpd.GeoDataFrame, merged: pd.DataFrame) -> None:
    """
    Tests the function save_figures by checking that every figure is saved
    to a file in the given folder.
    """
    with tempfile.TemporaryDirectory() as folder:
        saved = eda.save_figures(ref, trk, poly, merged, folder)
        assert len(saved) == 10
        for filename in saved:
            assert figure_is_saved(filename)


def test_print_results(ref: pd.DataFrame, trk: pd.DataFrame,
                       poly: gpd.GeoDataFrame, point: gpd.GeoDataFrame,
                       source: pd.DataFrame, merged: pd.DataFrame) -> None:
    """
    Tests the function print_results by checking that its output has the
    main numbers.
    """
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        eda.print_results(ref, trk, poly, point, source, merged)
    text = output.getvalue()
    assert "(12, 16)" in text
    assert "(17360, 34)" in text
    assert "unique timestamps: 16630" in text
    assert "(529, 34) (31, 32) (388, 13)" in text
    assert "(17360, 49)" in text


def run(test: Callable[..., None], *args: Any) -> None:
    """
    Takes in a test function and the arguments for it. Runs the test and
    prints its name when it passes.
    """
    test(*args)
    print(test.__name__, "passed")


def main():
    run(test_missing_table_small)
    run(test_get_scl_mm_small)
    run(test_merge_datasets_small)
    run(test_get_fixes_small)
    run(test_placeholder_table_small)

    ref = eda.load_reference()
    trk = eda.load_tracking()
    poly, point, source = eda.load_geodatabase()
    merged = eda.merge_datasets(trk, ref)

    run(test_load_reference, ref)
    run(test_load_tracking, trk)
    run(test_load_geodatabase, poly, point, source)
    run(test_missing_table, ref, trk)
    run(test_placeholder_table, poly)
    run(test_get_scl_mm, ref)
    run(test_merge_datasets, ref, trk, merged)
    run(test_get_fixes, trk)
    run(test_plot_scl_boxplot, ref)
    run(test_plot_tag_model_bar, ref)
    run(test_plot_longitude, trk)
    run(test_plot_latitude, trk)
    run(test_plot_status_map, poly)
    run(test_plot_realm_map, poly)
    run(test_plot_longitude_by_tag_model, merged)
    run(test_plot_longitude_by_scl, merged)
    run(test_plot_paths_designated, poly, merged)
    run(test_plot_paths_marine, poly, merged)
    run(test_save_figures, ref, trk, poly, merged)
    run(test_print_results, ref, trk, poly, point, source, merged)
    print("\nall tests passed")


if __name__ == "__main__":
    main()
