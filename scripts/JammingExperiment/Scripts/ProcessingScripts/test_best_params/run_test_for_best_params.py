import os
import random
import sys
import uuid
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import omegaconf
import seaborn as sns
from hydra.core.hydra_config import HydraConfig
from matplotlib.lines import Line2D
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver(
    "div", lambda a: int(np.ceil(float(a) / 2)), replace=True
)
sys.path.extend(
    [
        "./src/bat-swarm-model/",
        "./src/bat-swarm-model/core/",
        "./src/bat-swarm-model/plot/",
    ]
)

# from plotting.sim_plotter_single_bat_acoustic_field import visualize

from data_storage.combine_files_post_storage import (
    stitch_together_pickle_history_lists_and_store,
)

# from plotting.arena_module import ArenaModule
# from plotting.info_text_module import InfoTextModule
# from plotting.polarization_milling_module import PolarizationMillingModule
# from plotting.sensory_volume_module import SensoryVolumeModule
from plotting.visualizer import visualize
from scipy.spatial import ConvexHull
from scores.run_score_calcs import given_history_list_generate_score_files
from simulation.class_simulation import Simulation


def real_size_to_scatter_size(real_size_m, fig, arena_width_m):
    """
    Convert real-world size (in meters) to matplotlib scatter s parameter.
    Assumes the figure width matches the arena width.
    """
    points_per_meter = (fig.get_size_inches()[0] / arena_width_m) * 72
    radius_points = real_size_m * 0.5 * points_per_meter  # radius in points
    return 3.14159 * (radius_points**2)  # area in points²


@hydra.main(
    version_base=None,
    config_path="../../../Data/InputData/config/",
    config_name="config",
)
def run_simulation(cfg: DictConfig) -> None:
    random.seed(cfg.arena.seed)
    np.random.seed(cfg.arena.seed)

    hydra_job_dir = HydraConfig.get().runtime.output_dir
    hydra_parent_dir = str(Path(hydra_job_dir).parent)
    job_uuid = uuid.uuid4()

    # fail safe for storage
    try:
        hydra_job_num = getattr(HydraConfig.get().job, "num", uuid.uuid4())
    except omegaconf.errors.MissingMandatoryValue:
        hydra_job_num = job_uuid

    OUTPUT_DIR = hydra_job_dir
    print(OUTPUT_DIR)
    print(cfg)
    print(hydra_parent_dir)

    sim = Simulation(
        cfg,
        OUTPUT_DIR,
        store_history=True,
        store_data_for_plotting=True,
        termination_criteria="distance",
    )

    sim.run()

    history_list = stitch_together_pickle_history_lists_and_store(
        OUTPUT_DIR,
        hydra_parent_dir + "/data_file_storage/",
        f"job_number_{hydra_job_num}",
    )

    df_score_summary, bat_collision_count, wall_collision_count = (
        given_history_list_generate_score_files(
            history_list,
            hydra_job_dir,
            job_uuid,
            hydra_job_num,
            range_of_distance_for_local_score=np.arange(0.5, 4, 0.5),
        )
    )

    # visualize(
    #     output_dir=OUTPUT_DIR,
    #     save_animation=hydra_parent_dir,
    #     unique_id=f"job_number_{hydra_job_num}",
    #     resolution=50,
    #     show_sounds=False,
    #     focal_bat=0,
    #     modules=[
    #         "arena",
    #         # "polarization_milling",
    #         "info_text",
    #         # "ipi_radial",
    #         # "sum_radial",
    #         # "sensory_volume",
    #     ],
    #     rows=1,
    #     columns=2,
    # )

    # sns.set_theme(style="whitegrid", context="talk")

    # positions = np.array([i["bat_positions"][0] for i in history_list][::30])

    # x, y = positions[:, 0], positions[:, 1]

    # fig, ax = plt.subplots(figsize=(9, 5))

    # s_bat = real_size_to_scatter_size(0.125, fig, 9)
    # s_obstacle = real_size_to_scatter_size(0.04, fig, 9)
    # # hull = ConvexHull(positions)

    # sns.scatterplot(x=x, y=y, color="black", alpha=0.2, ax=ax, s=s_bat)

    # ax.scatter(*positions[0], c="#55A868", s=120, label="Start", zorder=3)
    # ax.scatter(*positions[-1], c="#C44E52", s=120, label="End", zorder=3)
    # for simplex in hull.simplices:
    #     ax.plot(positions[simplex, 0], positions[simplex, 1], "r-", linewidth=2)
    # ax.fill(
    #     positions[hull.vertices, 0],
    #     positions[hull.vertices, 1],
    #     alpha=0.2,
    #     color="lightgreen",
    # )

    # ax.set(xlim=(0, 9), ylim=(0, 5), aspect="equal")
    # ax.legend(
    #     frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0
    # )

    # scores_text = (
    #     "Scores:\n"
    #     f"wall collision counts: {wall_collision_count} \n"
    #     f"space occupied: {df_score_summary["space_occupied"][0]:.2f} m\u00b2 \n"
    #     f"duration: {df_score_summary["duration"][0]/1000:.2f} s"
    # )
    # scores_text = (
    #     f"Num Bats: {df_score_summary["NUM_BATS"][0]}\n"
    #     f"Wall Collisions: {wall_collision_count}\n"
    #     f"Space Occupied: {df_score_summary['space_occupied'][0]:.2f} m\u00b2\n"
    #     f"Duration: {df_score_summary['duration'][0]/1000:.2f} s\n"
    #     f"Call Rate (fast): {df_score_summary["CALL_RATE_FAST"][0]}\n"
    #     f"Call Dir: {df_score_summary["CALL_DIRECTIONALITY"][0]}\n"
    #     f"Hearing Threshold: {df_score_summary["HEARING_THRESHOLD"][0]} dB\n"
    #     f"Radial Res: {df_score_summary["BAT_RADIAL_RESOLUTION"][0]}\n"
    #     f"Angular Res: {df_score_summary["BAT_ANGULAR_RESOLUTION"][0]}°\n"
    #     f"Frontal Range: {df_score_summary["BAT_FRONTAL_RANGE"][0]}°\n"
    #     f"Consistency Delay: {df_score_summary["CONSISTENCY_TIME_DELAY_CAP"][0]:.3f}s\n"
    #     f"Consistency Window: {df_score_summary["MEMORY_WINDOW_FOR_CONSISTENCY"][0]}\n"
    #     f"Jammer Resolution: {df_score_summary["JAMMER_RESOLUTION"][0]:.3f}m\n"
    #     f"control type: {df_score_summary["control_type"][0]}\n"
    # )

    # fig.text(
    #     0.85,
    #     0.5,
    #     scores_text,
    #     fontsize=12,
    #     ha="center",
    #     va="center",
    #     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
    #     transform=fig.transFigure,
    # )
    # plt.tight_layout(rect=[0, 0, 0.85, 1])
    # sns.set_theme(style="whitegrid", context="talk")
    
    # positions = np.array([i["bat_positions"][0] for i in history_list][::30])
    # x, y = positions.T

    # fig, ax = plt.subplots(figsize=(9, 5))
    # fig.patch.set_facecolor("black")
    # ax.set_facecolor("black")

    # # Plot bat positions
    # sns.scatterplot(
    #     x=x,
    #     y=y,
    #     ax=ax,
    #     color="white",
    #     alpha=0.25,
    #     s=real_size_to_scatter_size(0.125, fig, 9),
    #     edgecolor=None,
    # )

    # ax.scatter(*positions[0], color="#55D68A", s=120, zorder=4)
    # ax.scatter(*positions[-1], color="#FF6B6B", s=120, zorder=4)

    # # Use actual wall limits here if they are known
    # xmin, xmax, ymin, ymax = 0, 9, 0, 5
    # spacing, arrow_length, jammer_color = 0.8, 0.28, "#FF3030"

    # # Wall coordinates, inward arrow directions
    # walls = [
    #     (
    #         np.arange(xmin + spacing, xmax, spacing),
    #         np.full_like(np.arange(xmin + spacing, xmax, spacing), ymin),
    #         0,
    #         1,
    #     ),  # bottom
    #     (
    #         np.arange(xmin + spacing, xmax, spacing),
    #         np.full_like(np.arange(xmin + spacing, xmax, spacing), ymax),
    #         0,
    #         -1,
    #     ),  # top
    #     (
    #         np.full_like(np.arange(ymin + spacing, ymax, spacing), xmin),
    #         np.arange(ymin + spacing, ymax, spacing),
    #         1,
    #         0,
    #     ),  # left
    #     (
    #         np.full_like(np.arange(ymin + spacing, ymax, spacing), xmax),
    #         np.arange(ymin + spacing, ymax, spacing),
    #         -1,
    #         0,
    #     ),  # right
    # ]

    # for wall_x, wall_y, dx, dy in walls:
    #     ax.quiver(
    #         wall_x,
    #         wall_y,
    #         dx * np.full_like(wall_x, arrow_length),
    #         dy * np.full_like(wall_y, arrow_length),
    #         color=jammer_color,
    #         angles="xy",
    #         scale_units="xy",
    #         scale=1,
    #         width=0.006,
    #         headwidth=5,
    #         headlength=7,
    #         zorder=5,
    #     )

    # # Draw room boundary
    # ax.plot(
    #     [xmin, xmax, xmax, xmin, xmin],
    #     [ymin, ymin, ymax, ymax, ymin],
    #     color="white",
    #     linewidth=1.5,
    #     zorder=3,
    # )

    # ax.set(
    #     xlim=(xmin, xmax),
    #     ylim=(ymin, ymax),
    #     aspect="equal",
    #     xlabel="X Position (m)",
    #     ylabel="Y Position (m)",
    # )

    # ax.tick_params(colors="white")
    # for spine in ax.spines.values():
    #     spine.set_color("white")

    # ax.grid(color="gray", alpha=0.25)

    # ax.legend(
    #     handles=[
    #         Line2D(
    #             [0],
    #             [0],
    #             marker="o",
    #             color="none",
    #             markerfacecolor="#55D68A",
    #             markersize=10,
    #             label="Start",
    #         ),
    #         Line2D(
    #             [0],
    #             [0],
    #             marker="o",
    #             color="none",
    #             markerfacecolor="#FF6B6B",
    #             markersize=10,
    #             label="End",
    #         ),
    #         Line2D(
    #             [0],
    #             [0],
    #             color=jammer_color,
    #             linewidth=2,
    #             marker=">",
    #             markersize=8,
    #             label="Jammers",
    #         ),
    #     ],
    #     facecolor="black",
    #     edgecolor="white",
    #     labelcolor="white",
    #     loc="upper left",
    #     bbox_to_anchor=(1.02, 1),
    # )

    # plt.tight_layout()
    # # plt.show()
    # # sns.despine()
    # plt.savefig(hydra_parent_dir + f"/traj_{hydra_job_num}.png")
    # plt.close()


if __name__ == "__main__":
    run_simulation()
