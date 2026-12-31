import os
import random
import sys
import uuid
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import omegaconf
import seaborn as sns
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from tqdm import tqdm

sys.path.extend(
    [
        "./src/bat-swarm-model/",
        "./src/bat-swarm-model/core/",
        "./src/bat-swarm-model/plot/",
    ]
)

# from plotting.sim_plotter_single_bat_acoustic_field import visualize

from data_storage.combine_files_post_storage import (
    stitch_together_pickle_history_lists_and_store,
)

# from plotting.arena_module import ArenaModule
# from plotting.info_text_module import InfoTextModule
# from plotting.polarization_milling_module import PolarizationMillingModule
# from plotting.sensory_volume_module import SensoryVolumeModule
from plotting.visualizer import visualize
from scores.run_score_calcs import (  # given_history_list_generate_score_files_for_sensitivity,
    given_history_list_generate_score_files,
)
from simulation.class_simulation import Simulation

SEEDS = [78467, 21, 646001, 1024, 777, 101920, 12121, 7520, 6458, 9230]

@hydra.main(version_base=None, config_path="../core/config/", config_name="optimization_config_pol")
def run_simulation(cfg: DictConfig) -> None:
   
    pol_scores = []
    collision_scores =[]
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        hydra_job_dir = HydraConfig.get().runtime.output_dir
        hydra_parent_dir = str(Path(hydra_job_dir).parent)
        job_uuid = uuid.uuid4()

        # fail safe for storage
        try:
            hydra_job_num = getattr(HydraConfig.get().job, "num", uuid.uuid4())
        except omegaconf.errors.MissingMandatoryValue:
            hydra_job_num = job_uuid

        OUTPUT_DIR = hydra_job_dir
        print(OUTPUT_DIR)
        print(cfg)
        print(hydra_parent_dir)

        sim = Simulation(
            cfg,
            OUTPUT_DIR,
            store_history=True,
            store_data_for_plotting=True,
            termination_criteria="time",
        )

        sim.run()

        history_list = stitch_together_pickle_history_lists_and_store(
            OUTPUT_DIR,
            hydra_parent_dir + "/data_file_storage/",
            f"job_number_{hydra_job_num}",
        )
        
        
        
        df_scores, interbat_col, wall_col = given_history_list_generate_score_files(
            history_list,
            hydra_job_dir,
            job_uuid,
            hydra_job_num,
            range_of_distance_for_local_score=np.arange(0.5, 4, 0.5),
        )
        mean_local_pol = df_scores["mean polarization"]
        print(f"col, pol = {interbat_col, mean_local_pol}")
        job_dir = hydra_job_dir
        for filepath in os.listdir(job_dir):
            if "history" in filepath or ".json" in filepath:
                os.remove(job_dir + "/" + filepath)
            elif "_initial.pkl" in filepath:
                os.remove(job_dir + "/" + filepath)
            elif ".pkl.gz" in filepath:
                os.remove(job_dir + "/" + filepath)

        if len(history_list)<110000:
            interbat_col = np.inf
            mean_local_pol = -np.inf

        collision_scores.append(interbat_col)
        pol_scores.append(mean_local_pol)
    return np.mean(collision_scores), np.mean(pol_scores)

if __name__ == "__main__":
    run_simulation()
