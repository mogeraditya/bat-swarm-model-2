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
    "/home/adityamoger/Documents/GitHub/claude-bs/multirun/2026-11-25/01-10-09/"
)
merge_summary_files(data_storage_dir, data_storage_dir + "summary_merged_25_11.csv")
