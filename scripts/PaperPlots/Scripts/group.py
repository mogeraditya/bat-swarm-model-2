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



scores_dataframe = pd.read_csv("./scripts/PaperPlots/InputData/summary_merged_19_11.csv")
scores_dataframe["seed"] = scores_dataframe["seed"].astype("category")
# scores_dataframe = scores_dataframe[scores_dataframe["MEMORY_WINDOW_FOR_CONSISTENCY"] == 5]



# import pandas as pd

# Specify the desired (memory window, control type) pairs here
selected_pairs = [
    (1, "positive_control"),
    (5, "negative_control"),
    (5, "null_control"),
    (5, "treatment")
]

# Convert the selected pairs into a DataFrame
pairs_df = pd.DataFrame(
    selected_pairs,
    columns=[
        "MEMORY_WINDOW_FOR_CONSISTENCY",
        "control_type",
    ],
)

# Keep only rows matching the exact window/control-type pairs
isolated_df = df.merge(
    pairs_df,
    on=[
        "MEMORY_WINDOW_FOR_CONSISTENCY",
        "control_type",
    ],
    how="inner",
)

print(isolated_df)
# import matplotlib.pyplot as plt
# import seaborn as sns

# plt.style.use("dark_background")
df_slider3 = isolated_df[(isolated_df["arena_size_scaling"]=="perimeter")]
sns.set_context("talk")

control_types = sorted(df_slider3["control_type_label"].unique())

colors = dict(
    zip(
        control_types,
        sns.color_palette("bright", n_colors=len(control_types)),
    )
)

plot_options = dict(
    data=df_slider3,
    x="NUM_BATS",
    hue="control_type_label",
    hue_order=control_types,
    palette=colors,
    errorbar="pi",
    err_kws={"alpha": 0.15},
    marker="o",
    markersize=9,
    linewidth=3,
    alpha=1,
)

# Figure 1: Total wall collisions
fig1, ax1 = plt.subplots(figsize=(10, 10))

sns.lineplot(
    y="wall collision total",
    ax=ax1,
    **plot_options,
)

ax1.set_title("Total Wall Collisions\n(over 120 m)", pad=15)
ax1.set_xlabel("Group Size")
ax1.set_ylabel("Collision Count")
ax1.grid(True, color="white", alpha=0.15)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for line in ax1.lines:
    line.set_alpha(1)
    line.set_linewidth(3)
    line.set_markersize(9)
    line.set_zorder(3)

ax1.legend(
    title="Control Type",
    frameon=False,
    loc="best",
)

fig1.tight_layout()


# Figure 2: Total inter-bat collisions
fig2, ax2 = plt.subplots(figsize=(10, 10))

sns.lineplot(
    y="interbat collision total",
    ax=ax2,
    **plot_options,
)

ax2.set_title("Total Inter-Bat Collisions\n(over 120m)", pad=15)
ax2.set_xlabel("Group Size")
ax2.set_ylabel("Collision Count")
ax2.grid(True, color="white", alpha=0.15)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for line in ax2.lines:
    line.set_alpha(1)
    line.set_linewidth(3)
    line.set_markersize(9)
    line.set_zorder(3)

ax2.legend(
    title="Control Type",
    frameon=False,
    loc="best",
)

fig2.tight_layout()

# plt.show()

make the same plot as the scatter before but 
it has to be of different color for each bat
before it was positions = np.asarray(
            [
                entry["bat_positions"][0]
                for entry in sampled_history
            ],
            dtype=float,
        )
0 here because it was fro teh first bat, i want to you to do it for 50 bats
 its grey color for everyone except bat 0 which is red in color