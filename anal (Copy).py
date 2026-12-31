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
    df = pd.read_csv("timeseries_dataframe_job_ab97bbb2-3916-40f4-96c6-57d8d9e1fe19_runab97bbb2-3916-40f4-96c6-57d8d9e1fe19.csv")
    return (df,)


@app.cell
def _(df, plt, sns):
    plt.figure(figsize=(16,10))
    sns.lineplot(data=df, x="frame index", y= "polarization", label="pol")
    local_pol_keys = [i for i in df.keys() if "local polarization" in i]
    local_den_keys = [i for i in df.keys() if "local density" in i]
    for i in local_pol_keys:
        sns.lineplot(data=df, x="frame index", y= i, label = i, alpha= 0.2)
    plt.legend()
    plt.show()
    return local_den_keys, local_pol_keys


@app.cell
def _(df, sns):
    sns.lineplot(data=df, x="frame index", y= "interbat collision cumulative", label="pol")
    return


@app.cell
def _():
    return


@app.cell
def _(df, local_den_keys, local_pol_keys, sns):
    sns.jointplot(data=df, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391")

    return


@app.cell
def _(pd):
    df2= pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-14/19-34-02/timeseries_dataframe_job_be83c053-6e2b-4ebf-95b3-b168329f717b_runbe83c053-6e2b-4ebf-95b3-b168329f717b.csv")
    return (df2,)


@app.cell
def _(df2, local_den_keys, sns):
    sns.jointplot(data=df2, x=local_den_keys[-1], y= "polarization", kind="hex", color="#4CB391")
    return


@app.cell
def _(pd):
    df_no_passive = pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-10/18-46-12/timeseries_dataframe_job_36d49255-8c7e-41c1-bfbf-6d0b77020905_run36d49255-8c7e-41c1-bfbf-6d0b77020905.csv")
    df_passive = pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-10/17-56-27/timeseries_dataframe_job_d211fba3-0e38-4aaf-9e26-8c51d27a8755_rund211fba3-0e38-4aaf-9e26-8c51d27a8755.csv")
    return df_no_passive, df_passive


@app.cell
def _(df_passive, local_den_keys, plt, sns):
    g0 = sns.jointplot(data=df_passive, x=local_den_keys[-1], y= "polarization", kind="hex", color="#4CB391", ylim=(0, 1))
    g0.refline(y=0.5)
    plt.show()
    return


@app.cell
def _(df_no_passive, local_den_keys, plt, sns):
    g1= sns.jointplot(data=df_no_passive, x=local_den_keys[-1], y= "polarization", kind="hex", color="#4CB391", ylim=(0, 1))
    g1.refline(y=0.5)
    plt.show()
    return


@app.cell
def _(pd):
    df_swarms =pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-17/passive_swarming/timeseries_dataframe_job_606a35f9-8acc-46d4-9e5a-180b9438c94f_run606a35f9-8acc-46d4-9e5a-180b9438c94f.csv")
    return (df_swarms,)


@app.cell
def _(df_swarms, local_den_keys, sns):
    sns.jointplot(data=df_swarms, x=local_den_keys[-1], y= "polarization", kind="hex", color="#4CB391")
    return


@app.cell
def _(pd):
    df_chains = pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-17/passive_chains/timeseries_dataframe_job_4a229317-764a-4afb-b441-e1fea2452c58_run4a229317-764a-4afb-b441-e1fea2452c58.csv")
    return (df_chains,)


@app.cell
def _(df_chains, local_den_keys, local_pol_keys, sns):
    sns.jointplot(data=df_chains, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391")
    # sns.lineplot(data=df_chains, x="frame index", y="nnd")
    return


@app.cell
def _(pd):
    df_null= pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-17/null/timeseries_dataframe_job_e879b7e2-a958-42aa-8ee7-c668bc1ebc44_rune879b7e2-a958-42aa-8ee7-c668bc1ebc44.csv")
    return (df_null,)


@app.cell
def _(df_null, local_den_keys, sns):
    sns.jointplot(data=df_null, x=local_den_keys[-1], y= "polarization", kind="hex", color="#4CB391")
    return


@app.cell
def _(df_null, sns):
    sns.lineplot(data=df_null, x="frame index", y="nnd")
    return


@app.cell
def _(pd):
    df_no_passive2= pd.read_csv("/home/adityamoger/Documents/GitHub/claude-bs/outputs/2026-12-17/no_passive/timeseries_dataframe_job_ba3b0ea4-6165-46cd-97e8-83855bb7a328_runba3b0ea4-6165-46cd-97e8-83855bb7a328.csv")
    return (df_no_passive2,)


@app.cell
def _(df_no_passive2, sns):
    sns.lineplot(data=df_no_passive2, x="frame index", y="nnd")
    return


@app.cell
def _(df_chains, df_no_passive2, df_null, df_swarms, plt, sns):
    sns.histplot(data=df_null, y="nnd", label = "null", alpha=0.5)
    sns.histplot(data=df_no_passive2, y="nnd", label="no passive", alpha=0.5)
    sns.histplot(data=df_swarms, y="nnd", label= "swarm", alpha=0.5)
    sns.histplot(data=df_chains, y="nnd", label= "chain", alpha=0.5)

    plt.legend()
    return


@app.cell
def _(df_chains, df_no_passive2, df_null, df_swarms, pd):
    merged_df = (pd.concat([df_swarms, df_chains, df_no_passive2, df_null], keys=["swarm", "chain", "no passive", "null"], names=['class', None])
       .reset_index('class')
    )
    return (merged_df,)


@app.cell
def _(merged_df, sns):
    sns.pairplot(merged_df[['class','polarization','milling','interbat collision cumulative']], hue="class")
    return


@app.cell
def _(merged_df, sns):
    sns.histplot(data=merged_df, y="nnd", hue="class")
    return


@app.cell
def _(merged_df, sns):
    sns.histplot(data=merged_df[merged_df["class"]!="null"], y="polarization", hue="class")
    return


@app.cell
def _(merged_df, plt, sns):
    plt.figure(figsize=(16,5))
    sns.lineplot(data=merged_df, x="frame index", y="polarization", hue="class")
    return


@app.cell
def _(local_pol_keys, merged_df, plt, sns):
    for pol_key in local_pol_keys:
        plt.figure(figsize=(25,5))
        sns.lineplot(data=merged_df, x="frame index", y=pol_key, hue="class")
        plt.title(f"polarization of {pol_key}")
        plt.ylim(0,1)
        plt.show()
    return


@app.cell
def _(df_chains, local_den_keys, local_pol_keys, sns):
    sns.jointplot(data=df_chains, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391")
    return


@app.cell
def _(merged_df, plt, sns):
    for it in range(1,200,20):
        sns.histplot(data=merged_df[(merged_df["class"]!="null") & (merged_df["frame index"]<it*1000)], y="polarization", hue="class", kde="true")
        plt.ylim(0,1)
        plt.show()
    return (it,)


@app.cell
def _(it, merged_df, plt, sns):
    plt.figure(figsize=(20,10))
    for ir, it_nnd in enumerate(range(1,200,20)):
        plt.subplot(2,5,ir+1)
        sns.histplot(data=merged_df[(merged_df["frame index"]<it*1000)], y="nnd", hue="class", kde="true")
        # plt.ylim(0,1)
    plt.show()
    return


@app.cell
def _(merged_df, plt, sns):
    plt.figure(figsize=(20,10))
    for ir_pol, it_pol in enumerate(range(1,200,20)):
        plt.subplot(2,5,ir_pol+1)
        sns.histplot(data=merged_df[(merged_df["frame index"]<it_pol*1000) & (merged_df["class"]!="null")], y="polarization", hue="class", kde="true")
        plt.ylim(0,1)
    plt.show()
    return


@app.cell
def _(df_chains, local_den_keys, local_pol_keys, plt, sns):
    sns.jointplot(data=df_chains, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391", gridsize=20, label="chains")
    plt.legend()
    plt.ylim(0,1)
    plt.show()
    return


@app.cell
def _(df_swarms, local_den_keys, local_pol_keys, plt, sns):
    sns.jointplot(data=df_swarms, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391", gridsize=20, label="swarms")
    plt.legend()
    plt.ylim(0,1)
    plt.show()
    return


@app.cell
def _(df_no_passive2, local_den_keys, local_pol_keys, plt, sns):
    sns.jointplot(data=df_no_passive2, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391", gridsize=20, label="no passive")
    plt.legend()
    plt.ylim(0,1)
    plt.show()
    return


@app.cell
def _(df_null, local_den_keys, local_pol_keys, plt, sns):
    sns.jointplot(data=df_null, x=local_den_keys[-1], y= local_pol_keys[-1], kind="hex", color="#4CB391", gridsize=20, label="null")
    plt.legend()
    plt.ylim(0,1)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
