import os
import re
from PIL import Image
import numpy as np
from typing import Dict, Tuple
from pathlib import Path

from .interleave_t2i_dataset import InterleavedBaseIterableDataset
from ..distributed_iterable_dataset import DistributedIterableDataset


def load_npz(filename: Path) -> Dict[str, np.ndarray]:
    return np.load(filename.as_posix())


def lookup_naming_pattern(dataset_dir: Path, save_format: str) -> Tuple[Tuple[Path, str], int]:
    """
    Check naming pattern of dataset files.

    Args:
        dataset_dir: Path to dataset.
        save_format: File format (CALVIN default is npz).

    Returns:
        naming_pattern: 'file_0000001.npz' -> ('file_', '.npz')
        n_digits: Zero padding of file enumeration.
    """
    it = os.scandir(dataset_dir)
    while True:
        filename = Path(next(it))
        if save_format in filename.suffix:
            break
    aux_naming_pattern = re.split(r"\d+", filename.stem)
    naming_pattern = (filename.parent / aux_naming_pattern[0], filename.suffix)
    n_digits = len(re.findall(r"\d+", filename.stem)[0])
    assert len(naming_pattern) == 2
    assert n_digits > 0
    return naming_pattern, n_digits


class CalvinIterableDataset(InterleavedBaseIterableDataset, DistributedIterableDataset):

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
        step=10,
        use_proprio=False,
    ):
        DistributedIterableDataset.__init__(self, dataset_name, local_rank, world_size, num_workers)
        self.transform = transform
        self.vit_transform = vit_transform
        self.tokenizer = tokenizer
        self.data_status = data_status
        self.step = step
        assert self.step == 10, "The public CALVIN config uses 10-step actions."
        self.use_proprio = use_proprio
        self.action_key = "rel_actions"

        self.start_of_image = tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.end_of_image = tokenizer.convert_tokens_to_ids('<|vision_end|>')
        self.im_start = tokenizer.convert_tokens_to_ids('<|im_start|>')

        self.lang_folder = "lang_clip_resnet50"

        self.data_paths = self.get_data_paths(
            jsonl_path_list,
            num_used_data,
            shuffle_lines,
            shuffle_seed,
        )
        self.naming_pattern, self.n_digits = lookup_naming_pattern(jsonl_path_list[0], "npz")
        self.set_epoch()

    def get_data_paths(self, jsonl_path_list, num_used_data, shuffle_lines, shuffle_seed):
        # assert jsonl_path_list[0].is_dir()
        row_groups = []
        episode_lookup = []

        try:
            print("trying to load lang data from: ",
                  os.path.join(jsonl_path_list[0], self.lang_folder, "auto_lang_ann.npy"))
            lang_data = np.load(
                os.path.join(jsonl_path_list[0], self.lang_folder, "auto_lang_ann.npy"), allow_pickle=True).item()
        except Exception:
            print("Exception, trying to load lang data from: ", jsonl_path_list[0] / "auto_lang_ann.npy")

        ep_start_end_ids = lang_data["info"]["indx"]  # each of them are 64
        episode_indexes = list(range(len(ep_start_end_ids)))

        # if shuffle_lines:
        #     self.rng.seed(shuffle_seed)
        #     self.rng.shuffle(episode_indexes)
        lang_ann = lang_data["language"]["emb"]  # length total number of annotations
        lang_text = lang_data["language"]["ann"]  # length total number of annotations
        lang_lookup = []
        assert len(episode_indexes) == len(
            lang_text), f"len(episode_indexes)={len(episode_indexes)}, len(lang_text)={len(lang_text)}"
        for i in episode_indexes:
            start_idx, end_idx = ep_start_end_ids[i]
            cnt = 0
            for idx in range(start_idx, end_idx + 2 - self.step):
                row_groups.append((idx, end_idx, lang_text[i]))

        return row_groups

    def _get_episode_name(self, file_idx: int) -> Path:
        """
        Convert file idx to file path.

        Args:
            file_idx: index of starting frame.

        Returns:
            Path to file.
        """
        return Path(f"{self.naming_pattern[0]}{file_idx:0{self.n_digits}d}{self.naming_pattern[1]}")

    def get_proprio(self, epi):
        # take index of [[0:7],[14:15]] of epi['robot_obs']
        proprio = epi['robot_obs'][[0, 1, 2, 3, 4, 5, 6, 14]]
        proprio = np.array(proprio).reshape(1, 8)  # (1, 8)
        return proprio

    def parse_row(self, start_idx, end_idx_episode, lang_text):
        """Parse a single JSON line into the required format"""
        end_idx = end_idx_episode
        episodes = [load_npz(self._get_episode_name(file_idx)) for file_idx in range(start_idx, end_idx + 1)]
        image_list = [Image.fromarray(epi['rgb_static']) for epi in episodes]

        data = self._init_data()
        data = self._add_image(
            data,
            image_list[0],
            need_loss=False,
            need_vae=False,
            need_vit=True,
            enable_cfg=True,
        )
        gripper_list = [Image.fromarray(epi["rgb_gripper"]) for epi in episodes]
        data = self._add_image(
            data,
            gripper_list[0],
            need_loss=False,
            need_vae=False,
            need_vit=True,
            enable_cfg=True,
        )

        wrapped_text = f"{lang_text}"
        # Determine what the im_end token should predict
        next_token_label = self.start_of_image
        data = self._add_text(data, wrapped_text, need_loss=False, enable_cfg=True, next_token_label=next_token_label)
        data = self._add_image(
            data,
            image_list[0],
            need_loss=False,
            need_vae=True,
            need_vit=False,
            enable_cfg=True,
        )
        data = self._add_image(
            data,
            image_list[-1],
            need_loss=True,
            need_vae=True,
            need_vae_type="pure_noise",
            need_vit=False,
        )

        if self.use_proprio:
            proprio = self.get_proprio(episodes[0])
            data = self._add_proprio(data, proprio)

        action = np.stack([epi[self.action_key] for epi in episodes[:self.step]])
        # print(action)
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
            for row_idx, (data_idx, end_idx, lang_text) in enumerate(data_paths_per_worker_, start=row_start_id):
                # try:
                data = self.parse_row(data_idx, end_idx, lang_text)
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
                #    print(f"Error processing row {row_idx}: {e}")
                #    traceback.print_exc()
                #    continue

            row_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
