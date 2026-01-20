from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata, MultiLeRobotDataset
from lerobot.common.constants import HF_LEROBOT_HOME
from pathlib import Path
import shutil
import os

def get_trimmed_episode_indices(repo_id: str, root: str | Path | None = None, revision: str | None = None, last_is_good=False) -> list[int]:
    # Load metadata to know how many episodes exist
    root_path = Path(root) / repo_id if root else HF_LEROBOT_HOME / repo_id
    meta = LeRobotDatasetMetadata(repo_id, root_path, revision)
    
    if last_is_good:
        return list(range(meta.total_episodes))
    
    # Return all episodes except the last
    return list(range(meta.total_episodes - 1))


def load_combined_dataset(root_dir=None):
    """
    This function loads collected datasets into a single dataset using MultiLeRobotDataset.
    It assumes that each dataset ends with a failed episode.
    """
    # Dataset identifiers
    dataset_ids = [
        # "jatucker/dronevla_7_11_2025_gate_nav_0_good_last",
        # "jatucker/dronevla_7_11_2025_gate_nav_1",
        # "jatucker/dronevla_7_11_2025_gate_nav_2",
        # "jatucker/dronevla_7_11_2025_gate_nav_3",
        # "jatucker/dronevla_7_11_2025_gate_nav_4",
        # "jatucker/dronevla_7_11_2025_gate_nav_5",
        # "jatucker/dronevla_7_11_2025_gate_nav_6", # 23 left up to here
        # "jatucker/dronevla_7_11_2025_gate_nav_7", # 19 right
        # "jatucker/dronevla_7_11_2025_gate_nav_8", # 15 left
        # "jatucker/dronevla_7_11_2025_gate_nav_9", # 24 left, 62 total
        # "jatucker/dronevla_7_11_2025_gate_nav_10", # 12 left, 74 total
        # "jatucker/dronevla_7_11_2025_gate_nav_11", # 1 left, 75 total
        # "jatucker/dronevla_7_11_2025_gate_nav_12", # 1 right, 20 total
        # "jatucker/dronevla_7_11_2025_gate_nav_13", # 1 right, 21 total
        # "jatucker/dronevla_7_11_2025_gate_nav_14", # right
        # "jatucker/dronevla_7_11_2025_gate_nav_15", # right 25 total
        # "jatucker/dronevla_7_11_2025_gate_nav_16", # right
        # "jatucker/dronevla_7_11_2025_gate_nav_17", # right
        # "jatucker/dronevla_7_11_2025_gate_nav_18", # right 31 total
        # "jatucker/dronevla_7_11_2025_gate_nav_19_good_last", # right 43 total
        # "jatucker/dronevla_7_11_2025_gate_nav_20_good_last", # right
        # "jatucker/dronevla_7_11_2025_gate_nav_21_good_last", # right 59 total
        # "jatucker/dronevla_7_11_2025_gate_nav_22", # right 72 total
        # "jatucker/dronevla_7_11_2025_gate_nav_23_good_last", # right 75 total
        # "jatucker/dronevla_9_9_2025_chips_0_good_last",
        # "jatucker/dronevla_9_9_2025_chips_1",
        # "jatucker/dronevla_9_9_2025_chips_2",
        # "jatucker/dronevla_9_9_2025_chips_3_good_last",
        # "jatucker/dronevla_9_9_2025_chips_4_good_last",
        # "jatucker/dronevla_9_9_2025_chips_5_good_last",
        # "jatucker/dronevla_9_9_2025_chips_6_good_last",
        # "jatucker/dronevla_9_9_2025_chips_7",
        # "jatucker/dronevla_9_9_2025_chips_8",
        # "jatucker/dronevla_9_9_2025_chips_9",
        # "jatucker/dronevla_9_9_2025_chips_10_good_last",
        # "jatucker/dronevla_9_9_2025_chips_11",
        # "jatucker/dronevla_9_9_2025_chips_12",
        # "jatucker/dronevla_9_9_2025_chips_13",
        # "jatucker/dronevla_9_9_2025_chips_14",
        # "jatucker/dronevla_9_9_2025_chips_15_good_last",
        # "jatucker/dronevla_9_9_2025_chips_16_good_last",
        # "jatucker/dronevla_9_9_2025_chips_17_good_last",
        # "jatucker/dronevla_9_9_2025_chips_18_good_last",
        # "jatucker/dronevla_9_9_2025_chips_19_good_last",
        # "jatucker/dronevla_9_9_2025_chips_20_good_last",
        # "jatucker/dronevla_9_9_2025_chips_21_good_last",
        # "jatucker/dronevla_9_9_2025_chips_22_good_last",
        "jatucker/10_24_penguin_grasp_new_0",
        "jatucker/10_24_penguin_grasp_new_1",
        "jatucker/10_24_penguin_grasp_new_2",
        "jatucker/10_24_penguin_grasp_new_3",
        "jatucker/10_24_penguin_grasp_new_4",
        "jatucker/10_24_penguin_grasp_new_5",
        "jatucker/10_24_penguin_grasp_new_6",
        "jatucker/10_24_penguin_grasp_new_7",
        "jatucker/10_24_penguin_grasp_new_8",
        "jatucker/10_24_penguin_grasp_new_9",
        "jatucker/10_24_penguin_grasp_new_10_good_last",
        "jatucker/10_24_penguin_grasp_new_11",
        "jatucker/10_24_penguin_grasp_new_12",
        "jatucker/10_24_penguin_grasp_new_13",
        "jatucker/10_24_penguin_grasp_new_14",
        "jatucker/10_24_penguin_grasp_new_15_good_last",
        "jatucker/10_24_penguin_grasp_new_16",
        "jatucker/10_24_penguin_grasp_new_17",
        "jatucker/10_24_penguin_grasp_new_18",
        "jatucker/10_24_penguin_grasp_new_19",
        "jatucker/10_24_penguin_grasp_new_20",
        "jatucker/10_24_penguin_grasp_new_21",
        "jatucker/10_24_penguin_grasp_new_22",
        "jatucker/10_24_penguin_grasp_new_23",
        "jatucker/10_24_penguin_grasp_new_24",
        "jatucker/10_24_penguin_grasp_new_25", # this one has an awesome last demonstration
        "jatucker/10_24_penguin_grasp_new_26",
        "jatucker/10_24_penguin_grasp_new_27",
        "jatucker/10_24_penguin_grasp_new_28_good_last",
        "jatucker/10_24_penguin_grasp_new_29_good_last",
        "jatucker/10_24_penguin_grasp_new_30",
        "jatucker/10_24_penguin_grasp_new_31_good_last",
    ]
    episodes = {repo_id: get_trimmed_episode_indices(repo_id, root=root_dir, last_is_good="good_last" in repo_id) for repo_id in dataset_ids}
    multi_dataset = MultiLeRobotDataset(
        repo_ids=dataset_ids,
        root=root_dir,
        episodes=episodes,
    )
    return multi_dataset

if __name__ == "__main__":
    root_dir = "/home/javier/.cache/huggingface/lerobot"
    combined_dataset = load_combined_dataset(root_dir=root_dir)
    print(combined_dataset)
    pass
        
