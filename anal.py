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

    return (pd,)


@app.cell
def _(pd):
    df_all_timeseries = pd.read_csv("")
    return


if __name__ == "__main__":
    app.run()
