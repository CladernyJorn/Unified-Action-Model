# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0 AND CC-BY-NC-4.0
# Upstream code remains under Apache-2.0.
# Modified by the UAM contributors. UAM changes are licensed under CC-BY-NC-4.0.

from .interleave_datasets.aloha_dataset import AlohaIterableDataset
from .interleave_datasets.calvin_dataset import CalvinIterableDataset
from .interleave_datasets.robotwin_dataset import RobotwinIterableDataset

# =========================
# Manual dataset paths.
# CALVIN: download the official CALVIN Task ABCD data and set the training/validation folders.
# ALOHA: set the dataset root and its data_info.jsonl.
# RoboTwin: keep the official data files, then build a JSON content index with
#   [{"data_path": ".../episode0.hdf5", "instruction_path": ".../episode0.json"}, ...].
# =========================
CALVIN_TRAIN_DIR = "data/calvin/task_ABC_D/training"
CALVIN_VAL_DIR = "data/calvin/task_ABC_D/validation"
ALOHA_DIR = "data/aloha/task30_1"
ALOHA_JSONL = "data/aloha/task30_1/data_info.jsonl"
ROBOTWIN_DIR = "data/robotwin"
ROBOTWIN_JSONL = "Robotwin_subset/robotwin_16_subset.jsonl"
ROBOTWIN16_JSONL = "Robotwin_subset/robotwin_16_subset.jsonl"

DATASET_REGISTRY = {
    "calvin": CalvinIterableDataset,
    "aloha_action": AlohaIterableDataset,
    "robotwin_action": RobotwinIterableDataset,
}

DATASET_INFO = {
    "calvin_action": {
        "calvin": {
            "data_dir": CALVIN_TRAIN_DIR,
            "jsonl_path": CALVIN_TRAIN_DIR,
            "num_total_samples": 1000,
        },
        "calvin_d": {
            "data_dir": CALVIN_VAL_DIR,
            "jsonl_path": CALVIN_VAL_DIR,
            "num_total_samples": 1000,
        }
    },
    "aloha_action": {
        "aloha": {
            "data_dir": ALOHA_DIR,
            "jsonl_path": ALOHA_JSONL,
            "num_total_samples": 1000,
        }
    },
    "robotwin_action": {
        "robotwin_collect_clean": {
            "data_dir": ROBOTWIN_DIR,
            "jsonl_path": ROBOTWIN_JSONL,
            "num_total_samples": 1000,
        },
    },
}
