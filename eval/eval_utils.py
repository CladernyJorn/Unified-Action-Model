from collections import Counter
import json
import math
import copy
import numpy as np
from pathlib import Path
import os
from PIL import Image, ImageDraw
from lightning.pytorch.strategies import DDPStrategy
import torch
from lightning.pytorch.loggers import TensorBoardLogger, CSVLogger
import collections
import matplotlib.pyplot as plt
import cv2
def init_trainer_config(configs):
    trainer_config = copy.deepcopy(configs["trainer"])
    trainer_config["devices"] = configs.get("gpus", "auto")
    trainer_config["num_nodes"] = configs.get("num_nodes", 1)
    trainer_config["gradient_clip_val"] = configs.get("gradient_clip_val", 0.0)
    exp_name = configs.get("exp_name", "default")

    if "strategy" not in trainer_config or trainer_config["strategy"] == "ddp":
        trainer_config["strategy"] = DDPStrategy(find_unused_parameters=True)

    loggers = None
    log_dir = Path(os.path.join(get_date_str(), exp_name))
    configs["log_dir"] = configs["log_root"] / log_dir
    if isinstance(trainer_config.get("logger"), list):
        loggers = []
        for logger in trainer_config.get("logger"):
            if logger == "tensorboard":
                loggers.append(TensorBoardLogger(configs["log_dir"].as_posix(), name=exp_name))
            elif logger == "csv":
                loggers.append(CSVLogger(configs["log_dir"].as_posix(), name=exp_name))
            else:
                raise NotImplementedError

    trainer_config["logger"] = loggers

    ckpt_dir = Path(os.path.join(get_date_str(), exp_name))
    configs["output_dir"] = configs["output_root"] / ckpt_dir

    configs["log_dir"].mkdir(parents=True, exist_ok=True)
    configs["output_dir"].mkdir(parents=True, exist_ok=True)
    configs["cache_root"].mkdir(parents=True, exist_ok=True)
    configs["log_dir"] = configs["log_dir"].as_posix()
    configs["output_dir"] = configs["output_dir"].as_posix()
    configs.pop("output_root")
    configs.pop("log_root")
    configs["cache_root"] = configs["cache_root"].as_posix()

    trainer_config["callbacks"] = [
        init_setup_callback(configs),
        init_lr_monitor_callback(),
        ModelCheckpoint(dirpath=configs["output_dir"], save_top_k=-1, every_n_epochs=1),
    ]

    return trainer_config

def count_success(results):
    try:
        count = Counter(results)
        step_success = []
        for i in range(1, 6):
            n_success = sum(count[j] for j in reversed(range(i, 6)))
            sr = n_success / len(results)
            step_success.append(sr)
    except:
        import pdb

        pdb.set_trace()
    return step_success

def print_and_save(results, sequences, eval_result_path, epoch=None):
    current_data = {}
    print(f"Results for Epoch {epoch}:")
    avg_seq_len = np.mean(results)
    chain_sr = {i + 1: sr for i, sr in enumerate(count_success(results))}
    print(f"Average successful sequence length: {avg_seq_len}")
    print("Success rates for i instructions in a row:")
    for i, sr in chain_sr.items():
        print(f"{i}: {sr * 100:.1f}%")

    cnt_success = Counter()
    cnt_fail = Counter()

    for result, (_, sequence) in zip(results, sequences):
        for successful_tasks in sequence[:result]:
            cnt_success[successful_tasks] += 1
        if result < len(sequence):
            failed_task = sequence[result]
            cnt_fail[failed_task] += 1

    total = cnt_success + cnt_fail
    task_info = {}
    for task in total:
        task_info[task] = {"success": cnt_success[task], "total": total[task]}
        print(f"{task}: {cnt_success[task]} / {total[task]} |  SR: {cnt_success[task] / total[task] * 100:.1f}%")

    data = {"avg_seq_len": avg_seq_len, "chain_sr": chain_sr, "task_info": task_info}

    current_data[epoch] = data

    print()
    previous_data = {}
    json_data = {**previous_data, **current_data}
    with open(eval_result_path, "w") as file:
        json.dump(json_data, file)
    print(f"Best model: epoch {max(json_data, key=lambda x: json_data[x]['avg_seq_len'])} "
          f"with average sequences length of {max(map(lambda x: x['avg_seq_len'], json_data.values()))}")

def alpha2rotm(a):
    """Alpha euler angle to rotation matrix."""
    rotm = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return rotm

def beta2rotm(b):
    """Beta euler angle to rotation matrix."""
    rotm = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rotm

def gamma2rotm(c):
    """Gamma euler angle to rotation matrix."""
    rotm = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rotm

def euler2rotm(euler_angles):
    """Euler angle (ZYX) to rotation matrix."""
    alpha = euler_angles[0]
    beta = euler_angles[1]
    gamma = euler_angles[2]

    rotm_a = alpha2rotm(alpha)
    rotm_b = beta2rotm(beta)
    rotm_c = gamma2rotm(gamma)

    rotm = rotm_c @ rotm_b @ rotm_a

    return rotm

def isRotm(R):
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6

def rotm2euler(R):
    assert isRotm(R)
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    while x > np.pi:
        x -= 2 * np.pi
    while x <= -np.pi:
        x += 2 * np.pi
    while y > np.pi:
        y -= 2 * np.pi
    while y <= -np.pi:
        y += 2 * np.pi
    while z > np.pi:
        z -= 2 * np.pi
    while z <= -np.pi:
        z += 2 * np.pi
    return np.array([x, y, z])

def world_info_from_env():
    local_rank = 0
    for v in (
            "LOCAL_RANK",
            "MPI_LOCALRANKID",
            "SLURM_LOCALID",
            "OMPI_COMM_WORLD_LOCAL_RANK",
    ):
        if v in os.environ:
            local_rank = int(os.environ[v])
            break
    global_rank = 0
    for v in ("RANK", "PMI_RANK", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK"):
        if v in os.environ:
            global_rank = int(os.environ[v])
            break
    world_size = 1
    for v in ("WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        if v in os.environ:
            world_size = int(os.environ[v])
            break

    return local_rank, global_rank, world_size

def combine_images(images, save_path, draw_text=None):
    problem_image = images[0]
    combine_width = problem_image.width * len(images)
    combined_image = Image.new("RGB", (combine_width, problem_image.height))
    for i, image in enumerate(images):
        image = image.resize(problem_image.size)
        combined_image.paste(image, (i * problem_image.width, 0))

    if draw_text:
        draw = ImageDraw.Draw(combined_image)
        text_width = combine_width
        text_height = problem_image.height // 10
        draw.rectangle([(0, 0), (combine_width, text_height)], fill=(255, 255, 255))
        draw.text((combine_width // 2 - text_width // 2, 0), draw_text, (0, 0, 0))
    combined_image.save(save_path)

class attnmap_visualize_manager:
    def __init__(self,model):
        self.attention_hooks = []
        self.attention_maps = []
        self.model = model

    def register_attention_hook(self):
        """
        Register a forward hook that will be called with the attention weights.
        Hook signature: hook(layer_idx, attn_weights)
        """
        print("Registering attention hooks...")
        self.attention_maps = collections.defaultdict(list)

        def attention_hook(layer_idx, attn_weights):
            """
            Hook function to capture attention weights.
            """
            assert len(attn_weights) == 1, "Only support single head attention"
            self.attention_maps[layer_idx].append(attn_weights[0].detach().cpu())

        if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'model'):
            for layer_idx, layer in enumerate(self.model.language_model.model.layers):
                if hasattr(layer, 'self_attn'):
                    if hasattr(layer.self_attn, 'register_attention_hook'):
                        layer.self_attn.register_attention_hook(attention_hook)
                        layer.self_attn.print_attn=True

    def save_attnmap(self, save_path):
        """
        Save the attention map to a file.
        """
        os.makedirs(save_path, exist_ok=True)

        last_layer_idx = len(self.attention_maps) - 1

        last_attn_maps = self.attention_maps[last_layer_idx][-1].float()

        self.draw_attention_map(last_attn_maps, os.path.join(save_path, f"layer_{last_layer_idx}_attn_heatmap.png"))

        self.attention_maps.clear()

        if hasattr(self.model, 'language_model') and hasattr(self.model.language_model, 'model'):
            for layer in self.model.language_model.model.layers:
                if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'clear_attention_maps'):
                    layer.self_attn.clear_attention_maps()

    def draw_attention_map(self, attn_weights, save_path, batch_idx=0, head_idx=None,):
        """
        Draw the attention map and save it to a file.
        """
        if isinstance(attn_weights, torch.Tensor):
            weights = attn_weights.detach().cpu().float().numpy()
        else:
            weights = attn_weights
        num_heads, q_len, k_len = weights.shape

        if head_idx is not None:

            if head_idx >= num_heads:
                raise ValueError(f"head_idx {head_idx} is out of range (num_heads: {num_heads})")
            data_to_plot = weights[head_idx]
            title = f"Batch {batch_idx} | Head {head_idx} Attention"
        else:

            data_to_plot = weights.mean(axis=0)
            title = f"Batch {batch_idx} | Average over {num_heads} Heads"

        plt.figure(figsize=(10, 8))

        import seaborn as sns

        sns.heatmap(
            data_to_plot, 
            cmap="viridis", 
            xticklabels=10 if k_len > 50 else 1,
            yticklabels=1 if q_len < 20 else 5,
            square=False,
            cbar_kws={'label': 'Attention Weight'}
        )
        plt.xlabel(f"Key Tokens (Length: {k_len})")
        plt.ylabel(f"Query Tokens (Length: {q_len})")
        plt.title(title)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            print(f"Saved attention heatmap to: {save_path}")
        else:
            plt.show()

    def overlay_attention_on_image(self, original_image, attention_weights, patch_grid_size, save_path):
        """Overlay token attention on the original image and save it."""

        if isinstance(original_image, Image.Image):
            img_np = np.array(original_image.convert("RGB"))
        else:
            img_np = original_image.copy()

        h, w = patch_grid_size
        assert len(attention_weights) == h * w, f"Attention weights length ({len(attention_weights)}) must match grid size ({h}x{w}={h*w})"
        attn_grid = attention_weights.reshape(h, w)

        attn_grid = attn_grid - np.min(attn_grid)
        attn_grid = attn_grid / (np.max(attn_grid) + 1e-8)
        attn_grid = np.uint8(255 * attn_grid)

        attn_resized = cv2.resize(attn_grid, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_CUBIC)

        heatmap = cv2.applyColorMap(attn_resized, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        alpha = 0.5
        overlayed_img = cv2.addWeighted(heatmap, alpha, img_np, 1 - alpha, 0)
        Image.fromarray(overlayed_img).save(save_path)
        print(f"Saved image attention overlay to: {save_path}")

    def visualize_action_to_images(self, save_dir, original_images_info, action_q_indices):
        """Project action-token attention back to each source image."""
        os.makedirs(save_dir, exist_ok=True)
        if not self.attention_maps:
            print("No attention maps were captured.")
            return

        last_layer_idx = 16
        last_attn_maps = self.attention_maps[last_layer_idx][-1].float()

        avg_attn = last_attn_maps.mean(dim=0).detach().cpu().numpy()
        for img_info in original_images_info:
            img_name = img_info["name"]
            img = img_info["img"]
            k_start, k_end = img_info["k_range"]
            grid_size = img_info["grid_size"]

            action_to_img_attn = avg_attn[action_q_indices, k_start:k_end]

            if len(action_to_img_attn.shape) > 1 and action_to_img_attn.shape[0] > 1:
                final_attn_weights = action_to_img_attn.mean(axis=0)
            else:
                final_attn_weights = action_to_img_attn.squeeze()
            save_path = os.path.join(save_dir, f"action_attn_on_{img_name}.png")
            self.overlay_attention_on_image(img, final_attn_weights, grid_size, save_path)
