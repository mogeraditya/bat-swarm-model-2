import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")
    # sns.set_context("talk")
    return mo, np, pd, plt, sns


@app.cell
def _(pd):
    scores_dataframe = pd.read_csv("./scripts/GroupExperiment/Data/AnalysisData/summary_merged_19_11.csv")
    scores_dataframe["seed"] = scores_dataframe["seed"].astype("category")
    # scores_dataframe = scores_dataframe[scores_dataframe["MEMORY_WINDOW_FOR_CONSISTENCY"] == 5]
    return (scores_dataframe,)


@app.cell
def _(np):
    varying_params = np.array([
        "NUM_BATS",
        "seed",
        "CONSISTENCY_TIME_DELAY_CAP",
        "MEMORY_WINDOW_FOR_CONSISTENCY",
        # "LOUDNESS_TIME_DELAY_CAP",
        "control_type",
        "arena_size_scaling",
        # "BAT_FRONTAL_RANGE",
        ])
    return


@app.cell
def _():
    # input_param = "seed"
    # score_cols = ["wall collision total", "interbat collision total","space_occupied", "duration"]
    # df=scores_dataframe.copy()
    # scores_dataframe[score_cols] = scores_dataframe.groupby([c for c in varying_params if c != input_param], dropna=False)[score_cols].transform("mean")
    return


@app.cell
def _():
    return


@app.cell
def _(scores_dataframe, sns):
    sns.pairplot(scores_dataframe[['wall collision total', 'space_occupied', 'NUM_BATS']])
    return


@app.cell
def _(scores_dataframe, sns):
    sns.lineplot(data=scores_dataframe, x="NUM_BATS", y="wall collision total", hue="control_type")
    return


@app.cell
def _(scores_dataframe, sns):
    sns.lineplot(data=scores_dataframe, x="NUM_BATS", y="interbat collision total", hue="control_type")
    return


@app.cell
def _(plt, scores_dataframe, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    sns.lineplot(data=scores_dataframe, x="NUM_BATS", y="wall collision total", hue="control_type")
    plt.subplot(1,2,2)
    sns.lineplot(data=scores_dataframe, x="NUM_BATS", y="interbat collision total", hue="control_type")
    return


@app.cell
def _(plt, scores_dataframe, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    sns.lineplot(data=scores_dataframe[scores_dataframe["NUM_BATS"]==100], x="control_type", y="wall collision total", hue="MEMORY_WINDOW_FOR_CONSISTENCY")
    plt.subplot(1,2,2)
    sns.lineplot(data=scores_dataframe, x="control_type", y="interbat collision total", hue="MEMORY_WINDOW_FOR_CONSISTENCY")
    return


@app.cell
def _():
    # plt.figure(figsize=(12,6))
    # plt.subplot(1,2,1)
    # sns.lineplot(data=scores_dataframe, x="control_type", y="distance travelled", hue="MEMORY_WINDOW_FOR_CONSISTENCY")
    # plt.subplot(1,2,2)
    # sns.lineplot(data=scores_dataframe, x="control_type", y="interbat collision total", hue="MEMORY_WINDOW_FOR_CONSISTENCY")
    return


@app.cell
def _(plt, scores_dataframe, sns):
    plt.figure(figsize=(12,6))
    normalized_df = scores_dataframe.copy()
    normalized_df["wall collision per bat"] = scores_dataframe["wall collision total"]/scores_dataframe["NUM_BATS"]
    normalized_df["interbat collision per bat"] = scores_dataframe["interbat collision total"]/scores_dataframe["NUM_BATS"]
    plt.subplot(1,2,1)
    sns.lineplot(data=normalized_df, x="NUM_BATS", y="wall collision per bat", hue="control_type")
    plt.subplot(1,2,2)
    sns.lineplot(data=normalized_df, x="NUM_BATS", y="interbat collision per bat", hue="control_type")
    return (normalized_df,)


@app.cell
def _(plt, scores_dataframe, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    sns.lineplot(data=scores_dataframe, x="NUM_BATS", y="distance_covered", hue="control_type")
    plt.subplot(1,2,2)
    sns.lineplot(data=scores_dataframe, x="NUM_BATS", y="time_spent_rotating", hue="control_type")
    return


@app.cell
def _(scores_dataframe, sns):
    sns.countplot(data=scores_dataframe,x="NUM_BATS", hue="arena_size_scaling")
    return


@app.cell
def _(normalized_df, sns):
    sns.lineplot(data=normalized_df[normalized_df["arena_size_scaling"]=="perimeter"], x="NUM_BATS", y="wall collision total", hue="control_type")
    return


@app.cell
def _(normalized_df, sns):
    sns.lineplot(data=normalized_df[normalized_df["arena_size_scaling"]=="perimeter"], x="NUM_BATS", y="interbat collision total", hue="control_type")
    return


@app.cell
def _(normalized_df, sns):
    sns.violinplot(data=normalized_df, x="control_type", y="wall collision per bat", hue="arena_size_scaling")
    return


@app.cell
def _(mo):
    arena_scaling = ["density", "perimeter", "fixed"]
    slider_param = mo.ui.slider(start=0, stop=len(arena_scaling)-1, step=1, label="arean scaling")
    slider_consistency = mo.ui.slider(start=1, stop=7, step=2, label="memory window for consistency", value=3)
    mo.vstack([slider_param, slider_consistency])
    return arena_scaling, slider_consistency, slider_param


@app.cell
def _(arena_scaling, scores_dataframe, slider_consistency, slider_param):
    df_slider = scores_dataframe[(scores_dataframe["arena_size_scaling"]==arena_scaling[slider_param.value])&(scores_dataframe["MEMORY_WINDOW_FOR_CONSISTENCY"]==slider_consistency.value)]
    # df_slider
    return (df_slider,)


@app.cell
def _(df_slider, plt, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    g1 = sns.lineplot(data=df_slider, x="NUM_BATS", y="wall collision total", hue="control_type", errorbar="pi")
    g1.set(yscale="log")
    plt.subplot(1,2,2)
    sns.lineplot(data=df_slider, x="NUM_BATS", y="interbat collision total", hue="control_type", errorbar="pi")
    return


@app.cell
def _(df_slider, plt, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    sns.lineplot(data=df_slider, x="NUM_BATS", y="duration", hue="control_type",  errorbar="pi")
    plt.subplot(1,2,2)
    sns.lineplot(data=df_slider, x="NUM_BATS", y="space_occupied", hue="control_type", errorbar="pi")
    return


@app.cell
def _(arena_scaling, mo, slider_consistency, slider_param):
    controls = ["null_control", "negative_control", "positive_control", "treatment"]
    slider_control = mo.ui.slider(start=0, stop=len(arena_scaling), step=1, label="control type")
    mo.vstack([slider_param, slider_consistency, slider_control])
    return controls, slider_control


@app.cell
def _(arena_scaling, scores_dataframe, slider_param):
    df_slider2 = scores_dataframe[(scores_dataframe["arena_size_scaling"]==arena_scaling[slider_param.value])]
    return (df_slider2,)


@app.cell
def _(df_slider2, plt, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    g3 = sns.lineplot(data=df_slider2, x="NUM_BATS", y="wall collision total", hue="MEMORY_WINDOW_FOR_CONSISTENCY", errorbar="pi")
    # g2.set(yscale="log")
    plt.subplot(1,2,2)
    sns.lineplot(data=df_slider2, x="NUM_BATS", y="duration", hue="MEMORY_WINDOW_FOR_CONSISTENCY", errorbar="pi")
    return


@app.cell
def _(df_slider, plt, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    g2 = sns.lineplot(data=df_slider, x="NUM_BATS", y="wall collision total", hue="control_type", errorbar="pi")
    # g2.set(yscale="log")
    plt.subplot(1,2,2)
    sns.lineplot(data=df_slider, x="NUM_BATS", y="interbat collision total", hue="control_type", errorbar="pi")
    return


@app.cell
def _(scores_dataframe):
    # import pandas as pd

    # Calculate mean and standard deviation for each control type, NUM_BATS,
    # and memory-window combination
    df = scores_dataframe[scores_dataframe["arena_size_scaling"]=="perimeter"]
    scores = (
        df.groupby(
            [
                "control_type",
                "NUM_BATS",
                "MEMORY_WINDOW_FOR_CONSISTENCY",
            ],
            as_index=False,
        )
        .agg(
            wall_collision_mean=("wall collision total", "mean"),
            wall_collision_std=("wall collision total", "std"),
        )
    )

    # Select the memory window with the lowest mean wall-collision score
    # for each control_type and NUM_BATS group
    best = (
        scores.sort_values(
            [
                "control_type",
                "NUM_BATS",
                "wall_collision_mean",
            ]
        )
        .drop_duplicates(
            subset=["control_type", "NUM_BATS"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    print(
        best[
            [
                "control_type",
                "NUM_BATS",
                "MEMORY_WINDOW_FOR_CONSISTENCY",
                "wall_collision_mean",
                "wall_collision_std",
            ]
        ].to_string(index=False)
    )
    return (df,)


@app.cell
def _():
    return


@app.cell
def _(df, pd):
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
    isolated_df
    return (isolated_df,)


@app.cell
def _(mo, slider_consistency, slider_control, slider_param):
    mo.vstack([slider_param, slider_consistency, slider_control])
    return


@app.cell
def _(arena_scaling, isolated_df, slider_param):
    df_slider3 = isolated_df[(isolated_df["arena_size_scaling"]==arena_scaling[slider_param.value])]
    return (df_slider3,)


@app.cell
def _(df_slider3, plt, sns):
    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    g4 = sns.lineplot(data=df_slider3, x="NUM_BATS", y="wall collision total", hue="control_type", errorbar="pi")
    # g4.set(yscale="log")
    plt.subplot(1,2,2)
    g5 = sns.lineplot(data=df_slider3, x="NUM_BATS", y="interbat collision total", hue="control_type", errorbar="pi")
    # g5.set(yscale="log")
    plt.show()
    return


@app.cell
def _(df_slider3):
    control_type_labels = {
        "positive_control": "Perfect self-echo",
        "negative_control": "No self-echo",
        "null_control": "No sounds",
        "treatment": "All sounds",
    }

    df_slider3["control_type_label"] = (
        df_slider3["control_type"].map(control_type_labels)
    )
    return


@app.cell
def _(df_slider3, plt, sns):
    # import matplotlib.pyplot as plt
    # import seaborn as sns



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

    plt.show()
    return


@app.cell
def _(df, plt, scores_dataframe, sns):
    cols = ["MEMORY_WINDOW_FOR_CONSISTENCY", "wall collision total", "duration", "NUM_BATS"]
    df['control_type'] = df['control_type'].astype('category').cat.codes

    # sns.heatmap(df[['col1', 'col2', 'treatment']].corr(), annot=True)
    sns.heatmap(scores_dataframe[cols].corr(), annot=True, cmap='coolwarm')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Heat map for visualizing the best params for consistency
    """)
    return


@app.cell
def _(mo, slider_consistency, slider_control, slider_param):
    # controls = ["null_control", "negative_control", "positive_control", "treatment"]
    # slider_control = mo.ui.slider(start=0, stop=len(arena_scaling), step=1, label="control type")
    mo.vstack([slider_param, slider_consistency, slider_control])
    return


@app.cell
def _(arena_scaling, controls, scores_dataframe, slider_control, slider_param):
    df_slider4 = scores_dataframe[(scores_dataframe["arena_size_scaling"]==arena_scaling[slider_param.value])&(scores_dataframe["control_type"]==controls[slider_control.value])]
    return (df_slider4,)


@app.cell
def _():
    return


@app.cell
def _(df_slider4, plt, sns):

    data = df_slider4.pivot_table(index='MEMORY_WINDOW_FOR_CONSISTENCY', columns='NUM_BATS', values='wall collision total', aggfunc='median')
    sns.heatmap(data, cmap='viridis')
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
