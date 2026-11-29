import subprocess

# import hydra

# Parameters to vary
NUM_BATS_VALUES = [1]
SEEDS = [9912, 99, 86, 67, 29, 384, 10, 109, 2020, 116256]
CALL_RATES_FAST = [20]
CALL_DIRECTIONALITYS = [7]
HEARING_THRESHOLDS = [60]
RADIAL_RESOLUTIONS = [0.002]
ANGULAR_RESOLUTIONS = [15]
BAT_FRONTAL_RANGES = [60]
CONSISTENCY_TIME_DELAY_CAPS = [0.014]
CONSISTENCY_WINDOWS = [1,3,5,7,9,11,13]
JAMMER_RESOLUTIONS = [1000, 28/5, 28/10, 28/10, 28/30, 28/50, 28/75, 28/100, 28/150]
CONTROLLER_TYPES = ["treatment", "positive_control"]
N_JOBS = 15


def main():
    subprocess.run(
        [
            "python",
            "./scripts/JammingExperiment/Scripts/ProcessingScripts/test_best_params/run_test_for_best_params.py",
            "-m",
            f"arena.NUM_BATS={','.join(map(str, NUM_BATS_VALUES))}",
            f"arena.seed={','.join(map(str, SEEDS))}",
            f"bat.CALL_RATE_FAST={','.join(map(str, CALL_RATES_FAST))}",
            f"bat.CALL_DIRECTIONALITY={','.join(map(str, CALL_DIRECTIONALITYS))}",
            f"bat.HEARING_THRESHOLD={','.join(map(str, HEARING_THRESHOLDS))}",
            f"bat.BAT_RADIAL_RESOLUTION={','.join(map(str, RADIAL_RESOLUTIONS))}",
            f"bat.BAT_ANGULAR_RESOLUTION={','.join(map(str, ANGULAR_RESOLUTIONS))}",
            f"bat.BAT_FRONTAL_RANGE={','.join(map(str, BAT_FRONTAL_RANGES))}",
            f"bat.CONSISTENCY_TIME_DELAY_CAP={','.join(map(str, CONSISTENCY_TIME_DELAY_CAPS))}",
            f"bat.MEMORY_WINDOW_FOR_CONSISTENCY={','.join(map(str, CONSISTENCY_WINDOWS))}",
            f"arena.JAMMER_RESOLUTION={','.join(map(str, JAMMER_RESOLUTIONS))}",
            f"arena.control_type={','.join(map(str, CONTROLLER_TYPES))}",
            f"hydra.launcher.n_jobs={N_JOBS}",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
