import subprocess

import optuna


def main():
    subprocess.run(
        [
            "python",
            "./src/run_simulation/run_simulation_fixed_setup_optima.py",
            "--multirun",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
