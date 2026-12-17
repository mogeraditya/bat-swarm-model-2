import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _(hydra_job_num):
    import os
    import sys
    sys.path.extend(
        [
            "./src/bat-swarm-model/",
            "./src/bat-swarm-model/core/",
            "./src/bat-swarm-model/plot/",
        ]
    )
    from data_storage.combine_files_post_storage import (
        stitch_together_pickle_history_lists_and_store,
    )
    os.chdir("/home/adityamoger/Documents/GitHub/claude-bs")
    hydra_parent_dir = "./scripts/PaperPlots/"
    print(hydra_parent_dir)
    OUTPUT_DIR = "./scripts/PaperPlots/InputData/consistency_wo_jammers"
    history_list = stitch_together_pickle_history_lists_and_store(
            OUTPUT_DIR,
            hydra_parent_dir + "/data_file_storage/",
            f"job_number_{hydra_job_num}",
        )
    return (history_list,)


@app.cell
def _(Line2D, history_list, hull, np, plt, real_size_to_scatter_size, sns):
    sns.set_theme(style="whitegrid", context="talk")

    positions = np.array([i["bat_positions"][0] for i in history_list][::30])

    x, y = positions[:, 0], positions[:, 1]

    fig, ax = plt.subplots(figsize=(9, 5))

    s_bat = real_size_to_scatter_size(0.125, fig, 9)
    s_obstacle = real_size_to_scatter_size(0.04, fig, 9)
    # hull = ConvexHull(positions)

    sns.scatterplot(x=x, y=y, color="black", alpha=0.2, ax=ax, s=s_bat)

    ax.scatter(*positions[0], c="#55A868", s=120, label="Start", zorder=3)
    ax.scatter(*positions[-1], c="#C44E52", s=120, label="End", zorder=3)
    for simplex in hull.simplices:
        ax.plot(positions[simplex, 0], positions[simplex, 1], "r-", linewidth=2)
    ax.fill(
        positions[hull.vertices, 0],
        positions[hull.vertices, 1],
        alpha=0.2,
        color="lightgreen",
    )

    ax.set(xlim=(0, 9), ylim=(0, 5), aspect="equal")
    ax.legend(
        frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0
    )

    plt.tight_layout(rect=[0, 0, 0.85, 1])
    sns.set_theme(style="whitegrid", context="talk")

    positions = np.array([i["bat_positions"][0] for i in history_list][::30])
    x, y = positions.T

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    # Plot bat positions
    sns.scatterplot(
        x=x,
        y=y,
        ax=ax,
        color="white",
        alpha=0.25,
        s=real_size_to_scatter_size(0.125, fig, 9),
        edgecolor=None,
    )

    ax.scatter(*positions[0], color="#55D68A", s=120, zorder=4)
    ax.scatter(*positions[-1], color="#FF6B6B", s=120, zorder=4)

    # Use actual wall limits here if they are known
    xmin, xmax, ymin, ymax = 0, 9, 0, 5
    spacing, arrow_length, jammer_color = 0.8, 0.28, "#FF3030"

    # Wall coordinates, inward arrow directions
    walls = [
        (
            np.arange(xmin + spacing, xmax, spacing),
            np.full_like(np.arange(xmin + spacing, xmax, spacing), ymin),
            0,
            1,
        ),  # bottom
        (
            np.arange(xmin + spacing, xmax, spacing),
            np.full_like(np.arange(xmin + spacing, xmax, spacing), ymax),
            0,
            -1,
        ),  # top
        (
            np.full_like(np.arange(ymin + spacing, ymax, spacing), xmin),
            np.arange(ymin + spacing, ymax, spacing),
            1,
            0,
        ),  # left
        (
            np.full_like(np.arange(ymin + spacing, ymax, spacing), xmax),
            np.arange(ymin + spacing, ymax, spacing),
            -1,
            0,
        ),  # right
    ]

    for wall_x, wall_y, dx, dy in walls:
        ax.quiver(
            wall_x,
            wall_y,
            dx * np.full_like(wall_x, arrow_length),
            dy * np.full_like(wall_y, arrow_length),
            color=jammer_color,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.006,
            headwidth=5,
            headlength=7,
            zorder=5,
        )

    # Draw room boundary
    ax.plot(
        [xmin, xmax, xmax, xmin, xmin],
        [ymin, ymin, ymax, ymax, ymin],
        color="white",
        linewidth=1.5,
        zorder=3,
    )

    ax.set(
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        aspect="equal",
        xlabel="X Position (m)",
        ylabel="Y Position (m)",
    )

    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    ax.grid(color="gray", alpha=0.25)

    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#55D68A",
                markersize=10,
                label="Start",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#FF6B6B",
                markersize=10,
                label="End",
            ),
            Line2D(
                [0],
                [0],
                color=jammer_color,
                linewidth=2,
                marker=">",
                markersize=8,
                label="Jammers",
            ),
        ],
        facecolor="black",
        edgecolor="white",
        labelcolor="white",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    plt.tight_layout()
    # plt.show()
    # sns.despine()
    plt.savefig(f"./Output/fig1.svg")
    plt.close()
    return


@app.cell
def _():
    import seaborn as sns
    import numpy as np

    return np, sns


if __name__ == "__main__":
    app.run()
