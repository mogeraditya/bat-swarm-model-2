import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np, plt


@app.cell
def _():
    # distances = np.linspace(0.0001, 5, num=100)
    return


@app.cell
def _():
    SPL = 100
    TS= 10
    return SPL, TS


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    # def generate_receivedlevels(distance, hd, cd, theta1, theta2):
    #     rl_direct = SPL - (hd+cd)*(1-np.cos(theta1)) -20 * np.log10(distance)
    #     rl_echo = SPL - (hd+cd)*(1-np.cos(theta2)) -40 * np.log10(distance) - TS
    #     return rl_direct, rl_echo

    # hd=15; cd=7; theta1 = np.pi/2; theta2 = np.pi/2
    # rl_direct, rl_echo = generate_receivedlevels(distances, hd, cd, theta1, theta2)
    # plt.plot(distances, rl_direct, label="direct")
    # plt.plot(distances, rl_echo, label="echo")
    # plt.axhline(75, ls="-.", color="red")
    # plt.legend()
    return


@app.cell
def _():
    # hd=7; cd=15; theta=0
    # generate_receivedlevels(distances, hd, cd, theta)
    return


@app.cell
def _():
    # hd=15; cd=7; theta1 = np.pi/2; theta2 = np.pi/2
    # rl_direct, rl_echo = generate_receivedlevels(distances, hd, cd, theta1, theta2)
    # plt.plot(distances, rl_direct, label="direct")
    # plt.plot(distances, rl_echo, label="echo")
    # plt.axhline(75, ls="-.", color="red")
    # plt.legend()
    return


@app.cell
def _():
    # hd=15; cd=7

    # theta = np.linspace(0, 2 * np.pi, 720)
    # distance=0.5
    # # Evaluate each level around all angles
    # rl_direct, rl_echo = generate_receivedlevels(
    #     distance, hd, cd,
    #     theta1=theta,
    #     theta2=theta
    # )

    # # Polar plots require non-negative radial values.
    # # Offset levels only for display; labels retain the true dB reference.
    # reference_level = min(rl_direct.min(), rl_echo.min())
    # direct_radius = rl_direct - reference_level
    # echo_radius = rl_echo - reference_level

    # fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})

    # ax.plot(theta+np.pi, direct_radius, label="Direct path")
    # ax.plot(theta, echo_radius, label="Echo path")

    # # Mark the 75 dB threshold if it falls in the displayed range
    # threshold = 75 - reference_level
    # if threshold >= 0:
    #     ax.plot(theta, np.full_like(theta, threshold),
    #             color="red", linestyle="-.", label="75 dB threshold")

    # ax.set_theta_zero_location("N")   # 0° at top
    # ax.set_theta_direction(-1)        # clockwise angles
    # ax.set_title(f"Received Level vs. Angle at Distance = {distance} m")
    # ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.05))

    # plt.tight_layout()
    # plt.show()
    return


@app.cell
def _(mo, theta1):
    theta1_slider = mo.ui.slider(
        start=-180,
        stop=180,
        step=1,
        value=0,
        label="θ1: other-agent angle (degrees)"
    )
    theta1
    return


@app.cell
def _(SPL, TS, np, plt):

    hd, cd = 15, 7

    def generate_receivedlevels(distance, hd, cd, theta1, theta2):
        direct = SPL - (hd + cd) * (1 - np.cos(theta1)) - 20*np.log10(distance)
        echo   = SPL - (hd + cd) * (1 - np.cos(theta2)) - 40*np.log10(distance) - TS
        return direct, echo

    # polar coordinates:
    # theta = agent angle, radius = inter-agent distance
    distances = np.linspace(1, 5, 200)
    theta2 = np.linspace(-np.pi, np.pi, 200)

    # Result shapes are (angle, distance)
    D, T2 = np.meshgrid(distances, theta2)

    # Echo orientation held fixed at 180 degrees
    T1 = np.pi/2

    direct, echo = generate_receivedlevels(D, hd, cd, T1, T2)
    difference = direct - echo

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})

    # Each color is direct level minus echo level
    img = ax.pcolormesh(T2, D, difference, shading="auto", cmap="coolwarm")

    # Black contour: direct and echo have the same received level
    ax.contour(T2, D, difference, levels=[0], colors="black", linewidths=2)

    fig.colorbar(img, ax=ax, pad=0.1, label="Direct level − Echo level (dB)")

    ax.set_theta_zero_location("N")  # theta = 0 at top
    ax.set_theta_direction(-1)       # angles increase clockwise
    ax.set_title("Direct vs. echo tradeoff\nradius = agent distance")

    plt.show()
    return


if __name__ == "__main__":
    app.run()
