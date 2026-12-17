import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from matplotlib.lines import Line2D
from scipy.stats import qmc
import matplotlib.pyplot as plt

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


# ---------------------------------------------------------------------
# Paper-style configuration
# ---------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="paper")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.transparent": True,
    }
)


def real_radius_to_scatter_size(radius_m, ax):
    """
    Convert a real-world radius in metres to Matplotlib's scatter
    ``s`` parameter in points squared.

    The axes limits, aspect ratio, and figure layout must be configured
    before calling this function.

    Parameters
    ----------
    radius_m : float
        Physical object radius in metres.

    ax : matplotlib.axes.Axes
        Axes on which the marker will be plotted.

    Returns
    -------
    float
        Scatter size in points squared.
    """
    if radius_m <= 0:
        raise ValueError("radius_m must be greater than zero.")

    # Transform one physical radius from data coordinates to pixels.
    point_0 = ax.transData.transform((0.0, 0.0))
    point_r = ax.transData.transform((radius_m, 0.0))

    radius_pixels = abs(point_r[0] - point_0[0])
    radius_points = radius_pixels * 72.0 / ax.figure.dpi

    # Matplotlib scatter size is specified using the marker dimension
    # squared. A radius r therefore corresponds to diameter 2r.
    diameter_points = 2.0 * radius_points

    return diameter_points**2


def plot_three_histories(
    history_lists,
    subplot_titles,
    output_path="./Output/fig1.svg",
    sample_every=30,
):
    """
    Plot three histories as a one-row, three-column paper figure.

    Panel 1
        Bat positions without jammer arrows.

    Panel 2
        Bat positions with jammer arrows.

    Panel 3
        Bat positions with jammer arrows and QMC-generated clutter.

    Parameters
    ----------
    history_lists : sequence of length 3
        Three history lists. Every history entry must contain:

            entry["bat_positions"][0]

        as an (x, y) position.

    subplot_titles : sequence of length 3
        Titles for the three subplots.

    output_path : str or pathlib.Path
        Path of the exported figure.

    sample_every : int
        Plot every Nth history entry.
    """
    if len(history_lists) != 3:
        raise ValueError(
            "history_lists must contain exactly three histories. "
            f"Received {len(history_lists)}."
        )

    if len(subplot_titles) != 3:
        raise ValueError(
            "subplot_titles must contain exactly three titles. "
            f"Received {len(subplot_titles)}."
        )

    if sample_every < 1:
        raise ValueError("sample_every must be at least 1.")

    # -----------------------------------------------------------------
    # Arena and object dimensions
    # -----------------------------------------------------------------
    xmin, xmax = 0.0, 9.0
    ymin, ymax = 0.0, 5.0

    # These values are physical radii in metres.
    bat_radius = 0.125
    obstacle_radius = 0.04

    # Jammer-arrow settings.
    wall_arrow_spacing = 0.8
    wall_arrow_length = 0.28

    # Colors.
    trajectory_color = "black"
    start_color = "#2E8B57"
    end_color = "#C44E52"
    jammer_color = "#C62828"
    obstacle_color = "yellow"

    # -----------------------------------------------------------------
    # Create the one-row, three-column figure
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(7.2, 2.35),
        sharex=True,
        sharey=True,
    )

    # Fully transparent figure background.
    fig.patch.set_facecolor("none")
    fig.patch.set_alpha(0)

    # Set the final layout before calculating physical marker sizes.
    fig.subplots_adjust(
        left=0.075,
        right=0.995,
        bottom=0.20,
        top=0.79,
        wspace=0.18,
    )

    # Configure each axes before calculating physical sizes.
    for ax in axes:
        ax.set_facecolor("none")
        ax.patch.set_alpha(0)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")

    # Finalize the axes transformations.
    fig.canvas.draw()

    # Calculate physical bat sizes for each panel. This treats 0.125 m
    # as a radius, not as a diameter.
    bat_scatter_sizes = [
        real_radius_to_scatter_size(
            radius_m=bat_radius,
            ax=ax,
        )
        for ax in axes
    ]

    # Physical obstacle size for panel 3.
    obstacle_scatter_size = real_radius_to_scatter_size(
        radius_m=obstacle_radius,
        ax=axes[2],
    )

    # -----------------------------------------------------------------
    # Generate clutter directly with scipy.stats.qmc
    #
    # No cfg and no make_obstacles are used.
    # -----------------------------------------------------------------
    np.random.seed(6987)

    engine = qmc.PoissonDisk(
        d=2,
        radius=0.9,
        l_bounds=[0.9, 0.9],
        u_bounds=[
            9 - 0.9,
            5 - 0.9,
        ],
    )
    clutter_positions = engine.fill_space()

    # plt.scatter(
    #     clutter_positions[:, 0],
    #     clutter_positions[:, 1],
    #     color="yellow",
    #     label=f"Obstacles",
    #     # s=s_obstacle,
    #     marker="+",
    # )
    # plt.show()
    # clutter_positions = np.asarray(
    #     clutter_positions,
    #     dtype=float,
    # )

    # -----------------------------------------------------------------
    # Prepare wall-jammer arrow coordinates
    # -----------------------------------------------------------------
    horizontal_positions = np.arange(
        xmin + wall_arrow_spacing,
        xmax,
        wall_arrow_spacing,
    )

    vertical_positions = np.arange(
        ymin + wall_arrow_spacing,
        ymax,
        wall_arrow_spacing,
    )

    walls = [
        # Bottom wall: arrows point upward.
        (
            horizontal_positions,
            np.full(horizontal_positions.shape, ymin),
            0.0,
            wall_arrow_length,
        ),
        # Top wall: arrows point downward.
        (
            horizontal_positions,
            np.full(horizontal_positions.shape, ymax),
            0.0,
            -wall_arrow_length,
        ),
        # Left wall: arrows point right.
        (
            np.full(vertical_positions.shape, xmin),
            vertical_positions,
            wall_arrow_length,
            0.0,
        ),
        # Right wall: arrows point left.
        (
            np.full(vertical_positions.shape, xmax),
            vertical_positions,
            -wall_arrow_length,
            0.0,
        ),
    ]

    # -----------------------------------------------------------------
    # Plot all three histories
    # -----------------------------------------------------------------
    for panel_index, (ax, history_list, title) in enumerate(
        zip(axes, history_lists, subplot_titles)
    ):
        if len(history_list) == 0:
            raise ValueError(
                f"History list {panel_index + 1} is empty."
            )

        sampled_history = history_list[::sample_every]

        positions = np.asarray(
            [
                entry["bat_positions"][0]
                for entry in sampled_history
            ],
            dtype=float,
        )

        if positions.size == 0:
            raise ValueError(
                f"No positions were found for panel {panel_index + 1}."
            )

        if positions.ndim != 2 or positions.shape[1] < 2:
            raise ValueError(
                f"Positions for panel {panel_index + 1} must have "
                f"shape (N, 2), but received {positions.shape}."
            )

        # Retain only the x and y coordinates.
        positions = positions[:, :2]

        x = positions[:, 0]
        y = positions[:, 1]

        # Physical marker size for a bat of radius 0.125 m.
        s_bat = bat_scatter_sizes[panel_index]

        # -------------------------------------------------------------
        # Bat positions
        # -------------------------------------------------------------
        ax.scatter(
            x,
            y,
            color=trajectory_color,
            alpha=0.22,
            s=s_bat,
            edgecolors="none",
            zorder=2,
        )

        # Start position, using the physical bat size.
        ax.scatter(
            positions[0, 0],
            positions[0, 1],
            color=start_color,
            s=s_bat,
            edgecolors="black",
            linewidths=0.35,
            zorder=7,
        )

        # End position, using the physical bat size.
        ax.scatter(
            positions[-1, 0],
            positions[-1, 1],
            color=end_color,
            s=s_bat,
            edgecolors="black",
            linewidths=0.35,
            zorder=7,
        )

        # -------------------------------------------------------------
        # Jammer arrows only in panels 2 and 3
        # -------------------------------------------------------------
        if panel_index > 0:
            for wall_x, wall_y, dx, dy in walls:
                ax.quiver(
                    wall_x,
                    wall_y,
                    np.full(
                        wall_x.shape,
                        dx,
                        dtype=float,
                    ),
                    np.full(
                        wall_y.shape,
                        dy,
                        dtype=float,
                    ),
                    color=jammer_color,
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    width=0.005,
                    headwidth=4.5,
                    headlength=6,
                    headaxislength=5,
                    pivot="tail",
                    zorder=6,
                )

        # -------------------------------------------------------------
        # QMC clutter only in panel 3
        # -------------------------------------------------------------
        if panel_index == 2 and clutter_positions.size > 0:
            ax.scatter(
                clutter_positions[:, 0],
                clutter_positions[:, 1],
                color=obstacle_color,
                label="Obstacles",
                s=obstacle_scatter_size,
                marker="+",
                linewidths=0.8,
                zorder=5,
            )

        # -------------------------------------------------------------
        # Arena boundary
        # -------------------------------------------------------------
        ax.plot(
            [xmin, xmax, xmax, xmin, xmin],
            [ymin, ymin, ymax, ymax, ymin],
            color="black",
            linewidth=0.8,
            zorder=4,
        )

        # -------------------------------------------------------------
        # Axes formatting
        # -------------------------------------------------------------
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xticks([0, 3, 6, 9])
        ax.set_yticks([0, 2.5, 5])
        ax.set_yticklabels(["0", "2.5", "5"])

        ax.grid(
            visible=True,
            color="0.7",
            linestyle="-",
            linewidth=0.45,
            alpha=0.35,
            zorder=0,
        )

        # User-provided title.
        ax.set_title(
            title,
            pad=4,
            fontweight="normal",
        )

        # Paper-style panel identifier.
        panel_letter = chr(ord("a") + panel_index)

        ax.text(
            0.02,
            0.96,
            f"({panel_letter})",
            transform=ax.transAxes,
            horizontalalignment="left",
            verticalalignment="top",
            fontsize=8,
            fontweight="bold",
            color="black",
            zorder=10,
        )

        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=2.5,
            width=0.7,
            colors="black",
            pad=2,
        )

        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.7)

    # -----------------------------------------------------------------
    # Shared axis labels
    # -----------------------------------------------------------------
    fig.supxlabel(
        "X position (m)",
        x=0.53,
        y=0.035,
        fontsize=8,
    )

    fig.supylabel(
        "Y position (m)",
        x=0.015,
        y=0.47,
        fontsize=8,
    )

    # -----------------------------------------------------------------
    # Shared legend
    # -----------------------------------------------------------------
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=start_color,
            markeredgecolor="black",
            markeredgewidth=0.35,
            markersize=5.5,
            label="Start",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=end_color,
            markeredgecolor="black",
            markeredgewidth=0.35,
            markersize=5.5,
            label="End",
        ),
        Line2D(
            [0],
            [0],
            color=jammer_color,
            linewidth=1.2,
            marker=">",
            markerfacecolor=jammer_color,
            markeredgecolor=jammer_color,
            markersize=4,
            label="Jammers",
        ),
        Line2D(
            [0],
            [0],
            marker="+",
            linestyle="none",
            color=obstacle_color,
            markeredgewidth=1.0,
            markersize=6,
            label="Obstacles",
        ),
    ]

    legend = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=4,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0,
    )

    legend.get_frame().set_facecolor("none")
    legend.get_frame().set_alpha(0)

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
# Load the three histories
# =====================================================================
hydra_parent_dir = "./scripts/PaperPlots/"
hydra_job_num = "fig1"

print(hydra_parent_dir)


# ---------------------------------------------------------------------
# Panel 1 history
# ---------------------------------------------------------------------
OUTPUT_DIR = (
    "./scripts/PaperPlots/InputData/"
    "consistency_wo_jammers"
)

history_list_1 = stitch_together_pickle_history_lists_and_store(
    OUTPUT_DIR,
    hydra_parent_dir + "/data_file_storage/",
    f"job_number_{hydra_job_num}",
)


# ---------------------------------------------------------------------
# Panel 2 history
# ---------------------------------------------------------------------
OUTPUT_DIR = (
    "./scripts/PaperPlots/InputData/"
    "consistency_w_jammers"
)

history_list_2 = stitch_together_pickle_history_lists_and_store(
    OUTPUT_DIR,
    hydra_parent_dir + "/data_file_storage/",
    f"job_number_{hydra_job_num}",
)


# ---------------------------------------------------------------------
# Panel 3 history
# ---------------------------------------------------------------------
OUTPUT_DIR = (
    "./scripts/PaperPlots/InputData/"
    "clutter_avoidance"
)

history_list_3 = stitch_together_pickle_history_lists_and_store(
    OUTPUT_DIR,
    hydra_parent_dir + "/data_file_storage/",
    f"job_number_{hydra_job_num}",
)


# =====================================================================
# Create the figure
# =====================================================================
history_lists = [
    history_list_1,
    history_list_2,
    history_list_3,
]

subplot_titles = [
    "No jammers",
    "Wall jammers",
    "Wall jammers and clutter",
]

plot_three_histories(
    history_lists=history_lists,
    subplot_titles=subplot_titles,
    output_path="./Output/fig1.pdf",
    sample_every=30,
)