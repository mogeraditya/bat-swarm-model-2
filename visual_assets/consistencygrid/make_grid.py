import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np 
    import pandas as pd
    import matplotlib as mpl

    plt.style.use('dark_background')
    return np, plt


@app.cell
def _(np, plt):
    fig, ax = plt.subplots(1, 1, figsize=(8, 8), subplot_kw={'projection': 'polar'},
                            layout='constrained')
    r= 0
    theta = 0
    ax.plot(theta, r)
    ax.set_rmax(14)
    ax.set_rmin(0)  # Change the radial axis to only go from 1 to 2
    ax.set_rorigin(0)  # Set the origin of the radial axis to 0
    ax.set_thetamin(-90)
    ax.set_thetamax(90)
    ax.set_rticks(np.arange(0,16,2))  # Fewer radial ticks
    ax.set_rlabel_position(-22.5)  # Move radial labels away from plotted line
    ax.set_xlabel("distance (in milliseconds)")
    ax.set_theta_direction(-1)
    ax.set_theta_offset(np.pi/2.0)

    plt.savefig("ref_radial_grid_delay.svg", transparent= True)
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
