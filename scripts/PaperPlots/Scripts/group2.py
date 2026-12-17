import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib.lines import Line2D
import glob
import gzip
import pickle
from tqdm import tqdm

# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
sys.path.extend(
    [
        "./src/bat-swarm-model/",
        "./src/bat-swarm-model/core/",
        "./src/bat-swarm-model/plot/",
    ]
)


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
from data_storage.combine_files_post_storage import (
    stitch_together_pickle_history_lists_and_store,
)
from supporting_files.read_simulation_output import read_data_per_simulation_per_bat
from supporting_files.snr_implementation import parse_sounds, serialize_sound_info
from supporting_files.utilities import load_parameters

# ---------------------------------------------------------------------
# Paper-style configuration
# ---------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="paper")

plt.rcParams.update(
    {
        "font.family": "sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "grid.linewidth": 0.45,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.transparent": True,
    }
)


# ---------------------------------------------------------------------
# Convert a physical radius to a Matplotlib scatter size
# ---------------------------------------------------------------------
def real_radius_to_scatter_size(radius_m, ax):
    """
    Convert a physical radius in metres to Matplotlib's scatter ``s``
    parameter.

    The axes limits, aspect ratio, and figure layout must be configured
    before calling this function.

    Parameters
    ----------
    radius_m : float
        Physical object radius in metres.

    ax : matplotlib.axes.Axes
        Axes on which the object will be plotted.

    Returns
    -------
    float
        Scatter marker size in points squared.
    """
    if radius_m <= 0:
        raise ValueError("radius_m must be greater than zero.")

    # Convert the physical radius from data units to display pixels.
    origin_pixels = ax.transData.transform((0.0, 0.0))
    radius_position_pixels = ax.transData.transform((radius_m, 0.0))

    radius_pixels = abs(
        radius_position_pixels[0] - origin_pixels[0]
    )

    # Convert pixels to typographical points.
    radius_points = radius_pixels * 72.0 / ax.figure.dpi

    # Matplotlib scatter size uses the marker dimension squared.
    diameter_points = 2.0 * radius_points

    return diameter_points**2


# ---------------------------------------------------------------------
# Extract the first 50 bat trajectories
# ---------------------------------------------------------------------
def extract_bat_trajectories(
    history_list,
    number_of_bats=50,
    sample_every=30,
):
    """
    Extract trajectories for the first ``number_of_bats`` bats.

    Parameters
    ----------
    history_list : sequence
        Simulation history. Every entry must contain ``bat_positions``.

    number_of_bats : int
        Number of bats to extract.

    sample_every : int
        Keep every Nth history entry.

    Returns
    -------
    numpy.ndarray
        Array with shape:

            (number_of_sampled_frames, number_of_bats, 2)
    """
    if len(history_list) == 0:
        raise ValueError("history_list is empty.")

    if number_of_bats < 1:
        raise ValueError("number_of_bats must be at least 1.")

    if sample_every < 1:
        raise ValueError("sample_every must be at least 1.")

    sampled_history = history_list[::sample_every]

    trajectory_frames = []

    for frame_index, entry in enumerate(sampled_history):
        if "bat_positions" not in entry:
            raise KeyError(
                f"History entry {frame_index} does not contain "
                "'bat_positions'."
            )

        frame_positions = np.asarray(
            entry["bat_positions"],
            dtype=float,
        )

        if frame_positions.ndim != 2:
            raise ValueError(
                "'bat_positions' must be a two-dimensional array. "
                f"Frame {frame_index} has shape "
                f"{frame_positions.shape}."
            )

        if frame_positions.shape[1] < 2:
            raise ValueError(
                "'bat_positions' must contain x and y coordinates. "
                f"Frame {frame_index} has shape "
                f"{frame_positions.shape}."
            )

        if frame_positions.shape[0] < number_of_bats:
            raise ValueError(
                f"Requested {number_of_bats} bats, but frame "
                f"{frame_index} contains only "
                f"{frame_positions.shape[0]} bats."
            )

        trajectory_frames.append(
            frame_positions[:number_of_bats, :2]
        )

    return np.stack(trajectory_frames, axis=0)


# ---------------------------------------------------------------------
# Load and prepare the collision dataframe
# ---------------------------------------------------------------------
def prepare_scores_dataframe(csv_path):
    """
    Load and filter the collision-score dataframe and add readable
    control-type labels.
    """
    scores_dataframe = pd.read_csv(csv_path)

    if "seed" in scores_dataframe.columns:
        scores_dataframe["seed"] = (
            scores_dataframe["seed"].astype("category")
        )

    required_columns = {
        "MEMORY_WINDOW_FOR_CONSISTENCY",
        "control_type",
        "arena_size_scaling",
        "NUM_BATS",
        "wall collision total",
        "interbat collision total",
    }

    missing_columns = required_columns.difference(
        scores_dataframe.columns
    )

    if missing_columns:
        raise KeyError(
            "The input CSV is missing these columns: "
            f"{sorted(missing_columns)}"
        )

    # Desired memory-window/control-type combinations.
    selected_pairs = [
        (1, "positive_control"),
        (5, "negative_control"),
        (5, "null_control"),
        (5, "treatment"),
    ]

    pairs_df = pd.DataFrame(
        selected_pairs,
        columns=[
            "MEMORY_WINDOW_FOR_CONSISTENCY",
            "control_type",
        ],
    )

    # Keep only rows matching the exact requested pairs.
    isolated_df = scores_dataframe.merge(
        pairs_df,
        on=[
            "MEMORY_WINDOW_FOR_CONSISTENCY",
            "control_type",
        ],
        how="inner",
    )

    # Keep only perimeter-scaled experiments.
    df_slider3 = isolated_df.loc[
        isolated_df["arena_size_scaling"].eq("perimeter")
    ].copy()

    if df_slider3.empty:
        raise ValueError(
            "No rows remained after filtering for the selected pairs "
            "and arena_size_scaling == 'perimeter'."
        )

    # -------------------------------------------------------------
    # Add the missing readable control-type labels
    # -------------------------------------------------------------
    control_type_labels = {
        "positive_control": "Perfect self-echo",
        "negative_control": "No self-echo",
        "null_control": "No sounds",
        "treatment": "All sounds",
    }

    df_slider3["control_type_label"] = (
        df_slider3["control_type"].map(control_type_labels)
    )

    # Check whether any control types were not included in the mapping.
    missing_label_mask = df_slider3[
        "control_type_label"
    ].isna()

    if missing_label_mask.any():
        unmapped_control_types = sorted(
            df_slider3.loc[
                missing_label_mask,
                "control_type",
            ]
            .dropna()
            .unique()
        )

        raise ValueError(
            "The following control types do not have readable labels: "
            f"{unmapped_control_types}"
        )

    # Explicit order for lines and legends.
    control_label_order = [
        "Perfect self-echo",
        "No self-echo",
        "No sounds",
        "All sounds",
    ]

    df_slider3["control_type_label"] = pd.Categorical(
        df_slider3["control_type_label"],
        categories=control_label_order,
        ordered=True,
    )

    return df_slider3


# ---------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------
def plot_trajectory_and_collision_metrics(
    history_list,
    scores_dataframe,
    output_path="./Output/fig2.svg",
    scatter_title="Trajectories of 50 bats",
    number_of_bats=50,
    sample_every=30,
):
    """
    Create a two-row paper figure.

    First row
        Scatter trajectories for 50 bats. Bat 0 is red and bats 1--49
        are grey.

    Second row
        Left: total wall collisions.
        Right: total inter-bat collisions.

    All backgrounds are transparent.
    """
    required_columns = {
        "NUM_BATS",
        "control_type_label",
        "wall collision total",
        "interbat collision total",
    }

    missing_columns = required_columns.difference(
        scores_dataframe.columns
    )

    if missing_columns:
        raise KeyError(
            "The scores dataframe is missing these columns: "
            f"{sorted(missing_columns)}"
        )

    # -----------------------------------------------------------------
    # Extract trajectories
    #
    # Resulting shape:
    #   sampled frame x bat x coordinate
    # -----------------------------------------------------------------
    trajectories = extract_bat_trajectories(
        history_list=history_list,
        number_of_bats=number_of_bats,
        sample_every=sample_every,
    )

    # -----------------------------------------------------------------
    # Arena and plot settings
    # -----------------------------------------------------------------
    xmin, xmax = 0.0, 19.0
    ymin, ymax = 0.0, 12.33

    # Physical bat radius in metres.
    bat_radius = 0.125

    highlighted_bat_color = "#C62828"
    other_bats_color = "#8A8A8A"

    # -----------------------------------------------------------------
    # Create the two-row figure
    # -----------------------------------------------------------------
    fig = plt.figure(
        figsize=(7.2, 5.7),
        facecolor="none",
    )

    fig.patch.set_facecolor("none")
    fig.patch.set_alpha(0)

    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[1.45, 1.0],
        left=0.085,
        right=0.985,
        bottom=0.12,
        top=0.95,
        hspace=0.50,
        wspace=0.32,
    )

    # First row spans both columns.
    ax_scatter = fig.add_subplot(grid[0, :])

    # Second row contains two line plots.
    ax_wall = fig.add_subplot(grid[1, 0])
    ax_interbat = fig.add_subplot(grid[1, 1])

    all_axes = [
        ax_scatter,
        ax_wall,
        ax_interbat,
    ]

    # Fully transparent axes backgrounds.
    for ax in all_axes:
        ax.set_facecolor("none")
        ax.patch.set_alpha(0)

    # -----------------------------------------------------------------
    # Configure the trajectory axes before calculating marker size
    # -----------------------------------------------------------------
    ax_scatter.set_xlim(xmin, xmax)
    ax_scatter.set_ylim(ymin, ymax)
    ax_scatter.set_aspect("equal", adjustable="box")

    # Finalize axes dimensions and transformations.
    fig.canvas.draw()

    # Convert the 0.125 m bat radius to a scatter size.
    s_bat = real_radius_to_scatter_size(
        radius_m=bat_radius,
        ax=ax_scatter,
    )

    # -----------------------------------------------------------------
    # First row: trajectories of 50 bats
    # -----------------------------------------------------------------

    # Plot bats 1--49 first in grey.
    for bat_index in range(1, number_of_bats):
        bat_positions = trajectories[:, bat_index, :]

        ax_scatter.scatter(
            bat_positions[:, 0],
            bat_positions[:, 1],
            s=s_bat,
            color=other_bats_color,
            alpha=0.06,
            edgecolors="none",
            zorder=2,
        )

    # Plot bat 0 last so that it appears above the grey bats.
    bat_zero_positions = trajectories[:, 0, :]

    ax_scatter.scatter(
        bat_zero_positions[:, 0],
        bat_zero_positions[:, 1],
        s=s_bat,
        color=highlighted_bat_color,
        alpha=0.72,
        edgecolors="none",
        zorder=4,
    )

    # Arena boundary.
    ax_scatter.plot(
        [xmin, xmax, xmax, xmin, xmin],
        [ymin, ymin, ymax, ymax, ymin],
        color="black",
        linewidth=0.8,
        zorder=5,
    )

    ax_scatter.set_xticks([0, 3, 6, 9])
    ax_scatter.set_yticks([0, 2.5, 5])
    ax_scatter.set_yticklabels(["0", "2.5", "5"])

    ax_scatter.set_xlabel("X position (m)")
    ax_scatter.set_ylabel("Y position (m)")
    ax_scatter.set_title(
        scatter_title,
        pad=4,
    )

    ax_scatter.grid(
        visible=True,
        color="0.7",
        linewidth=0.45,
        alpha=0.35,
        zorder=0,
    )

    ax_scatter.text(
        0.01,
        0.97,
        "(a)",
        transform=ax_scatter.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        fontsize=8,
        fontweight="bold",
        color="black",
        zorder=10,
    )

    trajectory_legend = ax_scatter.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=highlighted_bat_color,
                markeredgecolor="none",
                markersize=5,
                label="Bat 0",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=other_bats_color,
                markeredgecolor="none",
                markersize=5,
                label="Bats 1–49",
            ),
        ],
        loc="upper right",
        frameon=False,
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.8,
    )

    trajectory_legend.get_frame().set_facecolor("none")
    trajectory_legend.get_frame().set_alpha(0)

    # -----------------------------------------------------------------
    # Determine the ordered control types
    # -----------------------------------------------------------------
    if isinstance(
        scores_dataframe["control_type_label"].dtype,
        pd.CategoricalDtype,
    ):
        control_types = [
            label
            for label in scores_dataframe[
                "control_type_label"
            ].cat.categories
            if (
                scores_dataframe["control_type_label"] == label
            ).any()
        ]
    else:
        control_types = list(
            scores_dataframe["control_type_label"]
            .dropna()
            .unique()
        )

    if not control_types:
        raise ValueError(
            "No control types are available for the line plots."
        )

    # Colorblind-safe line colors.
    control_colors = dict(
        zip(
            control_types,
            sns.color_palette(
                "colorblind",
                n_colors=len(control_types),
            ),
        )
    )

    # Shared Seaborn line-plot settings.
    common_line_options = {
        "data": scores_dataframe,
        "x": "NUM_BATS",
        "hue": "control_type_label",
        "hue_order": control_types,
        "palette": control_colors,
        "errorbar": "pi",
        "err_kws": {
            "alpha": 0.15,
        },
        "marker": "o",
        "markersize": 4,
        "linewidth": 1.3,
        "alpha": 1.0,
    }

    # -----------------------------------------------------------------
    # Second row, left: wall collisions
    # -----------------------------------------------------------------
    g1= sns.lineplot(
        y="wall collision total",
        ax=ax_wall,
        legend=False,
        **common_line_options,
    )
    g1.set(yscale="log")
    ax_wall.set_title(
        "Total wall collisions",
        pad=4,
    )
    ax_wall.set_xlabel("Group size")
    ax_wall.set_ylabel("Collision count")

    ax_wall.text(
        0.02,
        0.96,
        "(b)",
        transform=ax_wall.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        fontsize=8,
        fontweight="bold",
        color="black",
        zorder=10,
    )

    # -----------------------------------------------------------------
    # Second row, right: inter-bat collisions
    # -----------------------------------------------------------------
    g2= sns.lineplot(
        y="interbat collision total",
        ax=ax_interbat,
        legend=False,
        **common_line_options,
    )
    g2.set(yscale="log")
    ax_interbat.set_title(
        "Total inter-bat collisions",
        pad=4,
    )
    ax_interbat.set_xlabel("Group size")
    ax_interbat.set_ylabel("Collision count")

    ax_interbat.text(
        0.02,
        0.96,
        "(c)",
        transform=ax_interbat.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        fontsize=8,
        fontweight="bold",
        color="black",
        zorder=10,
    )

    # -----------------------------------------------------------------
    # Format the two line plots
    # -----------------------------------------------------------------
    for ax in [ax_wall, ax_interbat]:
        ax.grid(
            visible=True,
            color="0.7",
            linewidth=0.45,
            alpha=0.35,
            zorder=0,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=2.5,
            width=0.7,
            colors="black",
            pad=2,
        )

    # -----------------------------------------------------------------
    # Shared legend for both line plots
    # -----------------------------------------------------------------
    line_legend_handles = [
        Line2D(
            [0],
            [0],
            color=control_colors[control_type],
            marker="o",
            linewidth=1.3,
            markersize=4,
            label=str(control_type),
        )
        for control_type in control_types
    ]

    line_legend = fig.legend(
        handles=line_legend_handles,
        title="Control type",
        loc="lower center",
        bbox_to_anchor=(0.535, 0.01),
        ncol=len(control_types),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    line_legend.get_frame().set_facecolor("none")
    line_legend.get_frame().set_alpha(0)

    # -----------------------------------------------------------------
    # Save with a fully transparent background
    # -----------------------------------------------------------------
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.02,
        transparent=True,
        facecolor="none",
        edgecolor="none",
    )

    plt.close(fig)


# =====================================================================
# Load and prepare the line-plot dataframe
# =====================================================================
scores_dataframe = prepare_scores_dataframe(
    "./scripts/PaperPlots/InputData/summary_merged_19_11.csv"
)


# =====================================================================
# Load the trajectory history
# =====================================================================
hydra_parent_dir = "./scripts/PaperPlots/"
hydra_job_num = "fig2"
def stitch_together_history_lists(history_output_dir):
    """Merges lists from all the pickle files together.

    Args:
        history_output_dir (string):

    Returns:
        list: list with all the merged lists from pickle files.
    """
    history_output_dir = history_output_dir  # + "/data_for_plotting/"
    list_of_dict_files = glob.glob(history_output_dir + "/history_job_*.pkl.gz")
    list_of_dict_files = np.sort(list_of_dict_files)

    list_containing_data_from_all_pickle_files = []
    for pickle_file in tqdm(list_of_dict_files, desc="reading dict files "):
        with gzip.open(pickle_file, "rb") as f:
            _list_containing_subset = pickle.load(f)
            list_containing_data_from_all_pickle_files.extend(_list_containing_subset)

    parameter_file = glob.glob(history_output_dir + "/parameters_used.json")[0]
    parameter_df = load_parameters(parameter_file)

    with open(history_output_dir + "/bats_initial.pkl", "rb") as f:
        bats_initial_positions = pickle.load(f)
    with open(history_output_dir + "/obstacles_initial.pkl", "rb") as f:
        obstacles_initial_positions = pickle.load(f)
    with open(history_output_dir + "/jammers_initial.pkl", "rb") as f:
        jammers_initial_positions = pickle.load(f)

    times = [i["time"] for i in list_containing_data_from_all_pickle_files]
    sorting_indices = np.argsort(times)
    list_containing_data_from_all_pickle_files = np.array(
        list_containing_data_from_all_pickle_files
    )
    list_containing_data_from_all_pickle_files = (
        list_containing_data_from_all_pickle_files[sorting_indices]
    )

    return (
        list_containing_data_from_all_pickle_files,
        parameter_df,
        bats_initial_positions,
        obstacles_initial_positions,
        jammers_initial_positions,
    )
# Replace this with the directory containing the trajectory history
# that should appear in the first row.
OUTPUT_DIR = (
    "./scripts/PaperPlots/InputData/group_setting_example/"
)

history_list = stitch_together_history_lists(
    OUTPUT_DIR,
)[0]


# =====================================================================
# Create and save the figure
# =====================================================================
plot_trajectory_and_collision_metrics(
    history_list=history_list,
    scores_dataframe=scores_dataframe,
    output_path="./Output/fig2.pdf",
    scatter_title="Trajectories of 50 bats",
    number_of_bats=50,
    sample_every=80,
)