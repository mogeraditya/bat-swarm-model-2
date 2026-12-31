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
    "/home/adityamoger/Documents/group_experiment_data_plotting/multirun/2026-12-29/19-20-35/"
)
merge_summary_files(data_storage_dir, data_storage_dir + "timeseries_merged_29_12.csv")
