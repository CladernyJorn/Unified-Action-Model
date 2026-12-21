import json
import os
from PIL import Image
import numpy as np
import cv2
import random

from .interleave_t2i_dataset import (
    InterleavedBaseIterableDataset,
)
from ..distributed_iterable_dataset import DistributedIterableDataset
from torchvision import transforms
import h5py

def base64_2img(base64_str):
    img_arr = np.frombuffer(base64_str, dtype=np.uint8)
    img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    return img

class RobotwinIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):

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
            step="3x16",
            use_proprio=False,
    ):
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        assert isinstance(step, str) and step == "3x16", "The public RoboTwin config uses step='3x16'."
        self.interval = int(step.split("x")[0])
        self.chunksize = int(step.split("x")[1])
        self.step = self.interval * self.chunksize
        self.use_action = True
        assert self.interval == 3 and self.chunksize == 16, "The public RoboTwin config uses step='3x16'."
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

    def prepare_raw_data(self, raw_data):
        instruction_path = raw_data["instruction_path"]
        with open(instruction_path, "r", encoding="utf-8") as f:
            overal_instruction = json.load(f)
        overal_instruction = random.choice(overal_instruction["seen"])
        instruction = f"Move forward with instruction <{overal_instruction}> "

        h5_data_path = raw_data["data_path"]
        h5_data = h5py.File(h5_data_path, "r")
        vr_1 = h5_data["observation"]["head_camera"]["rgb"]
        vr_2 = h5_data["observation"]["left_camera"]["rgb"]
        vr_3 = h5_data["observation"]["right_camera"]["rgb"]
        frame_num = len(vr_1)
        assert frame_num == len(vr_2) and frame_num == len(vr_3)

        min_step_interval = 8
        start_idx = random.choice(range(frame_num - min_step_interval))
        end_idx = frame_num - 1

        input_image_list = [base64_2img(vr_1[start_idx]), base64_2img(vr_2[start_idx]), base64_2img(vr_3[start_idx])]
        pred_image_list = [base64_2img(vr_1[end_idx]), base64_2img(vr_2[end_idx]), base64_2img(vr_3[end_idx])]

        jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.)
        input_image_list_aug = []
        pred_image_list_aug = []
        for img_in, img_pred in zip(input_image_list, pred_image_list):
            w, h = img_in.size
            combined_img = Image.new("RGB", (w * 2, h))
            combined_img.paste(img_in, (0, 0))
            combined_img.paste(img_pred, (w, 0))
            combined_img = jitter(combined_img)
            input_image_list_aug.append(combined_img.crop((0, 0, w, h)))
            pred_image_list_aug.append(combined_img.crop((w, 0, w * 2, h)))

        qpos_left_arm = np.array(h5_data['joint_action']['left_arm'])
        qpos_left_gripper = np.array(h5_data['joint_action']['left_gripper']).reshape(-1, 1)
        qpos_right_arm = np.array(h5_data['joint_action']['right_arm'])
        qpos_right_gripper = np.array(h5_data['joint_action']['right_gripper']).reshape(-1, 1)
        qpos = np.concatenate([qpos_left_arm, qpos_left_gripper, qpos_right_arm, qpos_right_gripper], axis=1)

        proprio = qpos[start_idx].reshape(1, -1)
        action = qpos[start_idx + 1:min(start_idx + self.step + 1, frame_num - 1):self.interval]
        if action.shape[0] < self.chunksize:
            action = np.concatenate([action, action[-1:].repeat(self.chunksize - action.shape[0], axis=0)], axis=0)

        return instruction, input_image_list_aug, pred_image_list_aug, action, proprio

    def parse_row(self, data_idx):
        """Parse a single JSON line into the required format"""
        # end_idx = start_idx + self.step
        raw_data = self.raw_data[data_idx]
        instruction, input_image_list, pred_image_list, action, proprio = self.prepare_raw_data(raw_data)

        data = self._init_data()

        # data = self._add_text(data, prompt, need_loss=False, enable_cfg=True)
        data = self._add_text(
            data,
            instruction,
            need_loss=False,
            enable_cfg=False,
            next_token_label=self.start_of_image)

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
                # try:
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

                # except Exception as e:
                #    print(f"Error processing row {row_idx}, data_path: {self.raw_data[data_idx]['camera_1']}: {e}")
                #    traceback.print_exc()
                #    continue

            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
