import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", auto_download=["html", "ipynb"])


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt

    return pd, plt, sns


@app.cell
def _(pd):
    # df_all_timeseries = pd.read_csv("/home/adityamoger/Documents/group_experiment_data_plotting/multirun/2026-12-29/19-20-35/timeseries_merged_29_12.csv")
    df_all_summary = pd.read_csv("/home/adityamoger/Documents/passive_experiment_optimization_comparision/run_simulation_fixed_setup_optima_pol_open_21_12/summary_merged_29_12.csv")
    return (df_all_summary,)


@app.cell
def _(df_all_summary):
    df_all_summary
    return


@app.cell
def _(df_all_summary, sns):
    sns.violinplot(data=df_all_summary, y="interbat collision total", x="ANGLE_RANGE_FOR_ATTRACTION")
    return


@app.cell
def _(df_all_summary, sns):
    sns.violinplot(data=df_all_summary, y="interbat collision total", x="ANGLE_RANGE_FOR_REPULSION")
    return


@app.cell
def _(df_all_summary, plt):
    plt.hist(df_all_summary["mean polarization"])
    return


@app.cell
def _(df_all_summary):
    df_all_summary[df_all_summary["mean polarization"]>0.75]
    return


if __name__ == "__main__":
    app.run()
