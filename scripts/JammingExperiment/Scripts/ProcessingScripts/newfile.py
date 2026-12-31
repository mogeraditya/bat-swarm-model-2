import sys

sys.path.extend(
    [
        "./src/bat-swarm-model/",
        "./src/bat-swarm-model/core/",
        "./src/bat-swarm-model/plot/",
    ]
)
from data_storage.combine_files_post_storage import merge_summary_files

data_storage_dir = (
    "/home/adityamoger/Documents/passive_experiment_optimization_comparision/run_simulation_fixed_setup_optima_pol_open_21_12/"
)
merge_summary_files(data_storage_dir, data_storage_dir + "timeseries_merged_29_12.csv")
