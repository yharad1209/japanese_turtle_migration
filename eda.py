"""
Yu Harada
CSE 163 AA

This program runs the EDA for the sea turtle migration project.
"""
import os

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

# save the figures to files instead of opening windows
plt.switch_backend("Agg")

FOLDER = os.path.dirname(os.path.abspath(__file__))
REF_FILE = os.path.join(
    FOLDER,
    "Post-nesting migrations of loggerhead sea turtles nesting in Japan"
    "-reference-data.csv")
TRK_FILE = os.path.join(
    FOLDER,
    "Post-nesting migrations of loggerhead sea turtles nesting in Japan.csv")
GDB_FILE = os.path.join(
    FOLDER,
    "WDPA_WDOECM_Nov2026_Public_"
    "08dc9c42a7a3c6ac585e32233e750ed7cae1b6e392bd435cb28212a778764078.gdb")


def load_reference() -> pd.DataFrame:
    """
    Takes no arguments and returns the reference file, with one row for each
    tracked turtle.
    """
    return pd.read_csv(REF_FILE)


def load_tracking() -> pd.DataFrame:
    """
    Takes no arguments and returns the tracking file, with one row for each
    location of a turtle. The timestamp column is converted to datetimes.
    """
    trk = pd.read_csv(TRK_FILE, low_memory=False)
    trk["timestamp"] = pd.to_datetime(trk["timestamp"])
    return trk


def load_geodatabase() -> tuple:
    """
    Takes no arguments and returns the polygon layer, the point layer and the
    source layer of the protected areas geodatabase, in that order.
    """
    layers = gpd.list_layers(GDB_FILE)
    # the layers are listed as polygon, point, source
    poly = gpd.read_file(GDB_FILE, layer=layers["name"][0])
    point = gpd.read_file(GDB_FILE, layer=layers["name"][1])
    source = gpd.read_file(GDB_FILE, layer=layers["name"][2])
    return poly, point, source


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a sorted table of missing values in the given DataFrame.
    The table contains column names with missing values with the number
    of missing rows and the percentage of missing values.
    """
    table = pd.DataFrame({
        "rows missing": df.isna().sum(),
        "% missing": df.isna().sum() / len(df) * 100})
    return table[table["rows missing"] > 0].sort_values(
        "rows missing", ascending=False)


def placeholder_table(poly: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Takes in the polygon layer of the protected areas. Returns a table with the
    number and percentage of rows in each column that hold the placeholder text
    Not Reported or Not Applicable, sorted from the most to the fewest. Columns
    without placeholders are left out.
    """
    placeholders = poly.drop(columns="geometry").isin(
        ["Not Reported", "Not Applicable"]).sum()
    table = pd.DataFrame({
        "rows missing": placeholders,
        "% missing": placeholders / len(poly) * 100})
    return table[table["rows missing"] > 0].sort_values(
        "rows missing", ascending=False)


def get_scl_mm(df: pd.DataFrame) -> pd.Series:
    """
    Takes in data with an animal-comments column that holds text like SCL 768
    mm. Returns the straight carapace length of each row in mm as numbers, with
    the name scl_mm.
    """
    scl_mm = df["animal-comments"].str.extract(r"(\d+)")[0].astype(float)
    return scl_mm.rename("scl_mm")


def merge_datasets(trk: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in the tracking data and the reference data. Returns the tracking
    data with the information about each turtle from the reference data added.
    All tracking rows are kept, and the tag-id column is dropped because it has
    the same values as tag-local-identifier.
    """
    merged = trk.merge(ref, left_on="tag-local-identifier",
                       right_on="tag-id", how="left")
    return merged.drop(columns="tag-id")


def get_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes in tracking data. Returns only the rows that have both a longitude
    and a latitude, in time order.
    """
    fixes = df.dropna(subset=["location-long", "location-lat"])
    return fixes.sort_values("timestamp")


def save_figure(filename: str) -> None:
    """
    Takes in a file name, saves the current figure to that file and closes the
    figure. Does not return anything.
    """
    plt.savefig(filename, bbox_inches="tight")
    plt.close()


def plot_scl_boxplot(scl_mm: pd.Series, filename: str) -> None:
    """
    Takes in the carapace lengths of the turtles in mm and a file name. Saves a
    box plot of the lengths to the file.
    """
    plt.figure(figsize=(6, 6))
    box = plt.boxplot(scl_mm, patch_artist=True)
    plt.legend([box["boxes"][0], box["medians"][0]], ["Q1 to Q3", "median"])
    plt.xticks([])
    plt.xlabel("12 tracked turtles")
    plt.ylabel("Straight carapace length (mm)")
    plt.title("Carapace length of the tracked turtles")
    plt.figtext(0.5, 0.0,
                "Carapace length ranges from 768 to 915 mm "
                "with a median of 811 mm",
                ha="center")
    save_figure(filename)


def plot_tag_model_bar(ref: pd.DataFrame, filename: str) -> None:
    """
    Takes in the reference data and a file name. Saves a bar plot of the number
    of turtles with each tag model to the file.
    """
    counts = ref["tag-model"].value_counts()

    plt.figure(figsize=(6, 6))
    plt.bar(counts.index, counts.values, label="number of turtles")
    plt.legend()
    plt.xlabel("Tag model")
    plt.ylabel("Number of turtles")
    plt.title("Turtles per tag model")
    plt.figtext(0.5, 0.0,
                "SRDL tags were used on 10 turtles "
                "and TAM-4410-3 tags on the other 2",
                ha="center")
    save_figure(filename)


def plot_longitude(fixes: pd.DataFrame, filename: str) -> None:
    """
    Takes in tracking rows that have a location, in time order, and a file
    name. Saves a line plot of the longitude of each turtle over time to the
    file.
    """
    names = fixes["individual-local-identifier"].unique()

    plt.figure(figsize=(12, 6))
    for i, name in enumerate(names):
        turtle = fixes[fixes["individual-local-identifier"] == name]
        # % 360 keeps the turtle that crosses longitude 180 as one line
        plt.plot(turtle["timestamp"], turtle["location-long"] % 360,
                 color=plt.cm.tab20(i), label=name)
    plt.legend(title="Turtle", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Longitude (degrees east, 0 to 360)")
    plt.title("Longitude of each turtle over time")
    plt.figtext(0.5, -0.02,
                "Most turtles stay between about 120 and 160 degrees, "
                "and one turtle (Oki-2) moves east to about 190 degrees.",
                ha="center")
    save_figure(filename)


def plot_latitude(fixes: pd.DataFrame, filename: str) -> None:
    """
    Takes in tracking rows that have a location, in time order, and a file
    name. Saves a line plot of the latitude of each turtle over time to the
    file.
    """
    names = fixes["individual-local-identifier"].unique()

    plt.figure(figsize=(12, 6))
    for i, name in enumerate(names):
        turtle = fixes[fixes["individual-local-identifier"] == name]
        plt.plot(turtle["timestamp"], turtle["location-lat"],
                 color=plt.cm.tab20(i), label=name)
    plt.legend(title="Turtle", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Latitude (degrees north)")
    plt.title("Latitude of each turtle over time")
    plt.figtext(0.5, -0.02,
                "Apart from one outlier at 65 degrees north, "
                "turtles stay between about 25 and 40 degrees.",
                ha="center")
    save_figure(filename)


def plot_status_map(poly: gpd.GeoDataFrame, filename: str) -> None:
    """
    Takes in the polygon layer of the protected areas and a file name. Saves a
    map of the areas colored by STATUS to the file.
    """
    ax = poly[poly["STATUS"] == "Designated"].plot(
        color="blue", figsize=(8, 8))
    poly[poly["STATUS"] == "Inscribed"].plot(
        ax=ax, color="red", edgecolor="red", linewidth=3)
    ax.plot([], [], color="blue", linewidth=8, label="Designated")
    ax.plot([], [], color="red", linewidth=8, label="Inscribed")
    ax.legend()
    ax.set_xlabel("Longitude (degrees east)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title("Protected areas of Japan by STATUS")
    plt.figtext(0.5, 0.03,
                "Nearly all areas are Designated, and only 2 are Inscribed "
                "(Shiretoko and the Ogasawara Islands)",
                ha="center")
    save_figure(filename)


def plot_realm_map(poly: gpd.GeoDataFrame, filename: str) -> None:
    """
    Takes in the polygon layer of the protected areas and a file name. Saves a
    map of the areas colored by REALM to the file.
    """
    ax = poly[poly["REALM"] == "Marine"].plot(color="purple", figsize=(8, 8))
    poly[poly["REALM"] == "Coastal"].plot(ax=ax, color="green")
    ax.plot([], [], color="purple", linewidth=8, label="Marine")
    ax.plot([], [], color="green", linewidth=8, label="Coastal")
    ax.legend()
    ax.set_xlabel("Longitude (degrees east)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title("Protected areas of Japan by REALM")
    plt.figtext(0.5, 0.03,
                "Coastal areas are small strips along the shore, "
                "and Marine areas include large offshore zones",
                ha="center")
    save_figure(filename)


def plot_longitude_by_tag_model(fixes: pd.DataFrame, filename: str) -> None:
    """
    Takes in tracking rows merged with the reference data, in time order, and a
    file name. Saves a line plot of longitude over time to the file, with the
    turtles colored by tag model.
    """
    colors = {"SRDL": "blue", "TAM-4410-3": "orange"}

    plt.figure(figsize=(12, 6))
    for model in colors:
        group = fixes[fixes["tag-model"] == model]
        for name in group["individual-local-identifier"].unique():
            turtle = group[group["individual-local-identifier"] == name]
            plt.plot(turtle["timestamp"], turtle["location-long"] % 360,
                     color=colors[model])
        # empty line so the legend has one entry per tag model
        plt.plot([], [], color=colors[model], label=model)
    plt.legend(title="tag-model")
    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Longitude (degrees east, 0 to 360)")
    plt.title("Longitude over time for each tag model")
    plt.figtext(0.5, -0.02,
                "Turtles with either tag model cover an overlapping "
                "range of longitudes",
                ha="center")
    save_figure(filename)


def plot_longitude_by_scl(fixes: pd.DataFrame, filename: str) -> None:
    """
    Takes in tracking rows merged with the reference data, in time order, and a
    file name. Saves a line plot of longitude over time to the file, with the
    turtles colored by carapace length.
    """
    scl_mm = get_scl_mm(fixes)
    sizes = sorted(scl_mm.unique())

    plt.figure(figsize=(12, 6))
    for i, size in enumerate(sizes):
        turtle = fixes[scl_mm == size]
        plt.plot(turtle["timestamp"], turtle["location-long"] % 360,
                 color=plt.cm.viridis(i / len(sizes)),
                 label=str(int(size)) + " mm")
    plt.legend(title="scl_mm", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xlabel("Timestamp (UTC)")
    plt.ylabel("Longitude (degrees east, 0 to 360)")
    plt.title("Longitude over time for each carapace length")
    plt.figtext(0.5, -0.02,
                "Turtles that move beyond 150 degrees east "
                "are mostly the smaller ones",
                ha="center")
    save_figure(filename)


def plot_paths_designated(poly: gpd.GeoDataFrame, fixes: pd.DataFrame,
                          filename: str) -> None:
    """
    Takes in the polygon layer, tracking rows that have a location and a file
    name. Saves a map of the Designated protected areas with the path of each
    turtle on top to the file. Rows with the Argos location class Z are left
    out.
    """
    # leave out Argos class Z rows, they are the least reliable locations
    paths = fixes[fixes["argos:lc"] != "Z"]
    names = paths["individual-local-identifier"].unique()

    ax = poly[poly["STATUS"] == "Designated"].plot(
        color="lightblue", figsize=(13, 6))
    ax.plot([], [], color="lightblue", linewidth=8, label="Designated areas")
    for i, name in enumerate(names):
        turtle = paths[paths["individual-local-identifier"] == name]
        ax.plot(turtle["location-long"] % 360, turtle["location-lat"],
                color=plt.cm.tab20(i), label=name)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_xlabel("Longitude (degrees east, 0 to 360)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title("Turtle paths over Designated protected areas")
    plt.figtext(0.5, 0.0,
                "Most turtle paths run through open water "
                "outside the Designated areas",
                ha="center")
    save_figure(filename)


def plot_paths_marine(poly: gpd.GeoDataFrame, fixes: pd.DataFrame,
                      filename: str) -> None:
    """
    Takes in the polygon layer, tracking rows that have a location and a file
    name. Saves a map of the Marine protected areas with the path of each
    turtle on top to the file. Rows with the Argos location class Z are left
    out.
    """
    paths = fixes[fixes["argos:lc"] != "Z"]
    names = paths["individual-local-identifier"].unique()

    ax = poly[poly["REALM"] == "Marine"].plot(color="plum", figsize=(13, 6))
    ax.plot([], [], color="plum", linewidth=8, label="Marine areas")
    for i, name in enumerate(names):
        turtle = paths[paths["individual-local-identifier"] == name]
        ax.plot(turtle["location-long"] % 360, turtle["location-lat"],
                color=plt.cm.tab20(i), label=name)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_xlabel("Longitude (degrees east, 0 to 360)")
    ax.set_ylabel("Latitude (degrees north)")
    ax.set_title("Turtle paths over Marine protected areas")
    plt.figtext(0.5, 0.0, "Most turtle paths run outside the Marine areas",
                ha="center")
    save_figure(filename)


# putting it all together

def print_results(ref: pd.DataFrame, trk: pd.DataFrame,
                  poly: gpd.GeoDataFrame, point: gpd.GeoDataFrame,
                  source: pd.DataFrame, merged: pd.DataFrame) -> None:
    """
    Takes in the reference data, the tracking data, the polygon, point and
    source layers and the merged data. Prints every table of results from the
    notebook. Does not return anything.
    """
    print("DATASET 1: reference file")
    print(ref.shape)
    print(list(ref.columns))
    print(missing_table(ref))
    print(get_scl_mm(ref).describe())
    print(ref["tag-id"].value_counts())
    print(ref["tag-model"].value_counts())

    print("\nDATASET 2: tracking file")
    print(trk.shape)
    print(list(trk.columns))
    print(missing_table(trk))
    print(trk[["location-long", "location-lat"]].describe())
    print(trk["tag-local-identifier"].value_counts())
    print("unique timestamps:", trk["timestamp"].nunique())
    print(trk["argos:lc"].value_counts(dropna=False))
    print(trk["manually-marked-outlier"].value_counts(dropna=False))

    print("\nDATASET 3: geodatabase")
    print(poly.shape, point.shape, source.shape)
    print(list(poly.columns))
    print("null values:", poly.isna().sum().sum())
    print(placeholder_table(poly))
    print(poly["STATUS"].value_counts())
    print(poly["REALM"].value_counts())

    print("\nMULTIPLE DATASETS")
    print(merged.shape)


def save_figures(ref: pd.DataFrame, trk: pd.DataFrame,
                 poly: gpd.GeoDataFrame, merged: pd.DataFrame,
                 folder: str) -> list:
    """
    Takes in the reference data, the tracking data, the polygon layer, the
    merged data and the name of a folder. Creates the folder if needed and
    saves every figure from the notebook in it. Returns the list of file names
    that were saved.
    """
    os.makedirs(folder, exist_ok=True)
    trk_fixes = get_fixes(trk)
    merged_fixes = get_fixes(merged)
    saved = []

    filename = os.path.join(folder, "ref_scl_boxplot.png")
    plot_scl_boxplot(get_scl_mm(ref), filename)
    saved.append(filename)

    filename = os.path.join(folder, "ref_tag_model_bar.png")
    plot_tag_model_bar(ref, filename)
    saved.append(filename)

    filename = os.path.join(folder, "trk_longitude.png")
    plot_longitude(trk_fixes, filename)
    saved.append(filename)

    filename = os.path.join(folder, "trk_latitude.png")
    plot_latitude(trk_fixes, filename)
    saved.append(filename)

    filename = os.path.join(folder, "poly_status_map.png")
    plot_status_map(poly, filename)
    saved.append(filename)

    filename = os.path.join(folder, "poly_realm_map.png")
    plot_realm_map(poly, filename)
    saved.append(filename)

    filename = os.path.join(folder, "merged_longitude_by_tag_model.png")
    plot_longitude_by_tag_model(merged_fixes, filename)
    saved.append(filename)

    filename = os.path.join(folder, "merged_longitude_by_scl.png")
    plot_longitude_by_scl(merged_fixes, filename)
    saved.append(filename)

    filename = os.path.join(folder, "paths_designated.png")
    plot_paths_designated(poly, merged_fixes, filename)
    saved.append(filename)

    filename = os.path.join(folder, "paths_marine.png")
    plot_paths_marine(poly, merged_fixes, filename)
    saved.append(filename)

    return saved


def main():
    ref = load_reference()
    trk = load_tracking()
    poly, point, source = load_geodatabase()
    merged = merge_datasets(trk, ref)

    print_results(ref, trk, poly, point, source, merged)

    saved = save_figures(ref, trk, poly, merged,
                         os.path.join(FOLDER, "results"))
    print("\nsaved", len(saved), "figures in the results folder")


if __name__ == "__main__":
    main()
