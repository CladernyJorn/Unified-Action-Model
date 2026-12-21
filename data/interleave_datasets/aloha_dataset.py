import json
import os
import traceback
from PIL import Image
import numpy as np
import random
import imageio.v3 as iio
from scipy.spatial.transform import Rotation as R

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..distributed_iterable_dataset import DistributedIterableDataset

import pickle


class AlohaIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):

    def __init__(
            self,
            dataset_name,
            transform,
            tokenizer,
            vit_transform,
            jsonl_path_list,
            data_dir_list,
            num_used_data,
            local_rank=0,
            world_size=1,
            num_workers=8,
            data_status=None,
            shuffle_lines=True,
            shuffle_seed=0,
            step=24,
            use_proprio=False,
    ):
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.step = step
        self.use_action = True
        assert self.step == 24, "The public ALOHA config uses 24-step actions."
        stats_dir = data_dir_list[0]
        with open(os.path.join(stats_dir, "data_meta_2.jsonl"), 'r') as f:
            self.normalize_stats = json.load(f)
        self.use_proprio = use_proprio
        # self.image_prefix_dir = image_prefix_dir or ""

        self.start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.im_start = tokenizer.convert_tokens_to_ids('<|im_start|>')

        self.data_paths = self.get_data_paths(
            jsonl_path_list,
            num_used_data,
            shuffle_lines,
            shuffle_seed,
        )
        self.set_epoch()

    def get_data_paths(self, jsonl_path_list, num_used_data, shuffle_lines, shuffle_seed):
        # assert jsonl_path_list[0].is_dir()
        if not isinstance(num_used_data, list):
            num_used_data = [num_used_data] * len(jsonl_path_list)
        row_groups = []
        raw_data = []
        episode_lookup = []
        data_idx = 0

        for idx, (jsonl_path, num_data) in enumerate(zip(jsonl_path_list, num_used_data)):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # if shuffle_lines:
            #     self.rng.seed(shuffle_seed)
            #     self.rng.shuffle(data)
            new_data = []
            for item in data:
                if 'action_config' not in item:
                    new_data.append(item)
                else:
                    if len(item['action_config']) > 0:
                        new_data.append(item)
            if num_data == 'None':
                raw_data.extend(new_data)
                for j in range(len(new_data)):
                    row_groups.append((idx, data_idx))
                    data_idx += 1
            else:
                raw_data.extend(new_data * num_data)
                for j in range(len(new_data) * num_data):
                    row_groups.append((idx, data_idx))
                    data_idx += 1

        self.raw_data = raw_data

        return row_groups

    def compute_relative_rotation(self, rot):
        rotm = [R.from_quat(rot[i]).as_matrix() for i in range(len(rot))]
        rel_rotm = [rotm[0].T @ rotm[i + 1] for i in range(len(rotm) - 1)]
        return [R.from_matrix(rot).as_quat() for rot in rel_rotm]

    def get_rel_action(self, state):
        left_rot = state[:, 3:7]
        right_rot = state[:, 11:15]
        left_rel_rpy = self.compute_relative_rotation(left_rot)
        right_rel_rpy = self.compute_relative_rotation(right_rot)
        left_rel_xyz = [state[i + 1, 0:3] - state[0, 0:3] for i in range(len(state) - 1)]
        right_rel_xyz = [state[i + 1, 8:11] - state[0, 8:11] for i in range(len(state) - 1)]
        left_gripper = [state[i + 1, 7:8] for i in range(len(state) - 1)]
        right_gripper = [state[i + 1, 15:16] for i in range(len(state) - 1)]

        action = np.concatenate([left_rel_xyz, left_rel_rpy, left_gripper, right_rel_xyz, right_rel_rpy, right_gripper],
                                axis=1)  # (10,14)
        return action

    def prepare_raw_data(self, raw_data):
        """Prepare raw data for parsing"""
        overal_instruction = raw_data['overal_instruction']
        if isinstance(overal_instruction, list):
            overal_instruction = random.choice(overal_instruction)
        instruction = f"Move forward with instruction: <{overal_instruction}>"

        vr_1 = iio.imopen(raw_data['camera_1'], "r")
        vr_2 = iio.imopen(raw_data['camera_2'], "r")
        vr_3 = iio.imopen(raw_data['camera_3'], "r")

        frame_num = vr_1.read().shape[0]

        start_idx = random.choice(range(frame_num - (self.step * 2 // 3)))
        end_idx = min(start_idx + self.step, frame_num - 1)

        input_image_list = [
            Image.fromarray(vr_1.read(index=start_idx)),
            Image.fromarray(vr_2.read(index=start_idx)),
            Image.fromarray(vr_3.read(index=start_idx)),
        ]
        pred_image_list = [
            Image.fromarray(vr_1.read(index=frame_num - 1)),
            Image.fromarray(vr_2.read(index=frame_num - 1)),
            Image.fromarray(vr_3.read(index=frame_num - 1)),
        ]
        del vr_1
        del vr_2
        del vr_3

        action_file = np.load(Path(raw_data["actions"]), allow_pickle=True)
        mixed_dict = pickle.loads(action_file['dict_data'].item())
        assert mixed_dict["states"].shape[0] == mixed_dict["actions"].shape[0]
        assert mixed_dict["proprio"].shape[0] == mixed_dict["states"].shape[0]
        assert mixed_dict["states"].shape[0] == frame_num, (
            f"{raw_data['camera_1']} states: {mixed_dict['states'].shape}, "
            f"actions: {mixed_dict['actions'].shape}, proprio: {mixed_dict['proprio'].shape}, frames: {frame_num}"
        )

        state = mixed_dict["states"][start_idx:end_idx + 1]
        if state.shape[0] < self.step + 1:
            state = np.concatenate([state, state[-1:].repeat(self.step + 1 - state.shape[0], axis=0)], axis=0)
        action = self.get_rel_action(state)
        action = (action - self.normalize_stats['action']['mean']) / self.normalize_stats['action']['std']

        proprio_joint = mixed_dict["proprio"][start_idx:start_idx + 1]
        proprio = mixed_dict["states"][start_idx:start_idx + 1]
        proprio_joint = (proprio_joint - self.normalize_stats['proprio']['mean']) / self.normalize_stats['proprio'][
            'std']
        proprio = (proprio - self.normalize_stats['arm_pose']['mean']) / self.normalize_stats['arm_pose']['std']
        proprio[:, 7:8] = proprio_joint[:, 6:7]
        proprio[:, 15:16] = proprio_joint[:, 13:14]

        return instruction, input_image_list, pred_image_list, action, proprio

    def parse_row(self, data_idx):
        """Parse a single JSON line into the required format"""
        # end_idx = start_idx + self.step
        raw_data = self.raw_data[data_idx]

        instruction, input_image_list, pred_image_list, action, proprio = (self.prepare_raw_data(raw_data))

        data = self._init_data()
        data = self._add_text(
            data,
            instruction,
            need_loss=False,
            enable_cfg=False,
            next_token_label=self.start_of_image,
        )
        for image in input_image_list:
            data = self._add_image(
                data,
                image,
                need_loss=False,
                need_vae=False,
                need_vit=True,
                enable_cfg=False,
            )

        data = self._add_image(
            data,
            input_image_list[0],
            need_loss=False,
            need_vae=True,
            need_vit=False,
            enable_cfg=False,
        )
        data = self._add_image(
            data,
            pred_image_list[0],  # only predict front view
            need_loss=True,
            need_vae=True,
            need_vae_type="pure_noise",
            need_vit=False,
        )

        if self.use_proprio:
            data = self._add_proprio(data, proprio)

        data = self._add_action(data, action, need_loss=True)

        return data

    def __iter__(self):
        data_paths_per_worker, worker_id = self.get_data_paths_per_worker()
        if self.data_status is not None:
            row_start_id = self.data_status[worker_id] + 1
        else:
            row_start_id = 0

        print(f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
              f"resuming data at row#{row_start_id}")

        while True:
            data_paths_per_worker_ = data_paths_per_worker[row_start_id:]
            for row_idx, (idx, data_idx) in enumerate(data_paths_per_worker_, start=row_start_id):
                try:
                    data = self.parse_row(data_idx)
                    if len(data) == 0:
                        continue

                    # Check if we have any loss
                    has_loss = any(
                        (item['loss'] and item['type'] == 'vae_image') or (item['loss'] and item['type'] == 'action')
                        for item in data['sequence_plan'])
                    if not has_loss:
                        print('No loss defined, skipped.')
                        continue

                    data['data_indexes'] = {
                        "data_indexes": row_idx,
                        "worker_id": worker_id,
                        "dataset_name": self.dataset_name,
                    }
                    yield data

                except Exception as e:
                    print(f"Error processing row {row_idx}, data_path: {self.raw_data[data_idx]['camera_1']}: {e}")
                    traceback.print_exc()
                    continue

            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
