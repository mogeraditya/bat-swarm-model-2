import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import seaborn as sns
    import matplotlib.pyplot as plt

    return pd, sns


@app.cell
def _(pd):
    df = pd.read_csv("outputs/2026-12-04/16-18-55/timeseries_dataframe_job_0ef2bbe2-1ee7-4344-94f3-77a6e5ad6a82_run0ef2bbe2-1ee7-4344-94f3-77a6e5ad6a82.csv")
    df
    return (df,)


@app.cell
def _(df, sns):
    sns.scatterplot(data=df, x="local polarization, range 2", y="local polarization, range 2")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
