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
    df_all_timeseries = pd.read_csv("/home/adityamoger/Documents/passive_32_12/multirun/2026-12-31/02-55-08/timeseries_merged_32_12.csv")
    df_all_summary = pd.read_csv("/home/adityamoger/Documents/passive_32_12/multirun/2026-12-31/02-55-08/summary_merged_32_12.csv")
    return df_all_summary, df_all_timeseries


@app.cell
def _(df_all_summary):
    df_all_summary
    return


@app.cell
def _(df_all_timeseries, sns):
    sns.histplot(data=df_all_timeseries[df_all_timeseries["control_type"]=="treatment"], y="polarization", hue="LOUDNESS_TIME_DELAY_CAP", kde=True)
    return


@app.cell
def _(df_all_timeseries, sns):
    sns.histplot(data=df_all_timeseries[df_all_timeseries["LOUDNESS_TIME_DELAY_CAP"]==0.03], y="polarization", hue="control_type", kde=True)
    return


@app.cell
def _(df_all_timeseries, sns):
    sns.histplot(data=df_all_timeseries[df_all_timeseries["LOUDNESS_TIME_DELAY_CAP"]==0.00], y="local polarization, range 2", hue="control_type", kde=True)
    return


@app.cell
def _(df_all_summary, plt):
    plt.hist(df_all_summary["mean polarization"])
    return


@app.cell
def _(df_all_summary):
    df_all_summary[df_all_summary["mean polarization"]>0.75]
    return


@app.cell
def _(df_all_timeseries, sns):
    range = 3
    sns.jointplot(data=df_all_timeseries[(df_all_timeseries["control_type"]=="treatment") & (df_all_timeseries["LOUDNESS_TIME_DELAY_CAP"]==0.03)], x=f"local density, range {range}", y=f"local polarization, range {range}", kind="hex")
    return (range,)


@app.cell
def _(df_all_timeseries, range, sns):
    # range = 4
    sns.jointplot(data=df_all_timeseries[(df_all_timeseries["control_type"]=="treatment") & (df_all_timeseries["LOUDNESS_TIME_DELAY_CAP"]==0.00)], x=f"local density, range {range}", y=f"local polarization, range {range}", kind="hex")
    return


@app.cell
def _(df_all_timeseries, range, sns):
    sns.jointplot(data=df_all_timeseries[(df_all_timeseries["control_type"]=="null_control") & (df_all_timeseries["LOUDNESS_TIME_DELAY_CAP"]==0.00)], x=f"local density, range {range}", y=f"local polarization, range {range}", kind="hex")
    return


if __name__ == "__main__":
    app.run()
