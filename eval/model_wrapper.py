import json
import os.path
from copy import deepcopy
import torch
from PIL import Image
from typing import Literal
import numpy as np
import functools

from inferencer_uam import InterleaveInferencer
from queue import Queue
import torch.distributed as dist
import os
import json
from datetime import datetime
from copy import deepcopy
from typing import (
    Any,
    AsyncIterable,
    Callable,
    Dict,
    Generator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)
import yaml
import numpy as np
import requests
from io import BytesIO
import subprocess

from skimage.metrics import peak_signal_noise_ratio
from PIL import Image
import torch
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

from data.transforms import ImageTransform
from data.data_utils import pil_img2rgb, add_special_tokens
from modeling.uam import (UAMConfig, UAM, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.uam.qwen2_navit import NaiveCache
from modeling.autoencoder import load_ae
from safetensors.torch import load_file
import argparse
import sys
from pathlib import Path
import torch
import copy
from eval.eval_utils import combine_images

class CustomModel:
    def __init__(
            self,
            ckpt_path,
            rank,
            save_dir=None,
            debug=False,
            input_size=(200, 200),
            execute_step=10,
            use_relative=True,
            basemodel_dir="hf/BAGEL-7B-MoT",
    ):
        ckpt_dir = os.path.dirname(ckpt_path)
        if ckpt_path.endswith("bf16.safetensors"):
            ckpt_path = ckpt_path
        else:
            if not os.path.exists(ckpt_path.replace(".safetensors", "_bf16.safetensors")):
                if dist.get_rank() == 0:
                    print("=================transfer ckpt to bf16=================")
                    subprocess.run(["python3", "transfer_fp32_bf16.py", ckpt_path], check=True)
            dist.barrier()
            ckpt_path = ckpt_path.replace(".safetensors", "_bf16.safetensors")
        assert os.path.exists(ckpt_path), f"generating ckpt {ckpt_path} failed"
        if debug:
            self.predicted_images_dir = os.path.join(save_dir, f"predicted_images_rank{rank}")
            os.makedirs(self.predicted_images_dir, exist_ok=True)
        model_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "model_args.json"), "r"))
        data_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "data_args.json"), "r"))
        training_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "training_args.json"), "r"))
        dataset_args = yaml.safe_load(open(data_args["dataset_config_file"], "r"))["calvin_wm"]
        self.multi_view = dataset_args.get("multi_view", True)

        assert training_args["action_pred"], "action_pred must be True"

        llm_config = Qwen2Config.from_json_file(os.path.join(basemodel_dir, "llm_config.json"))
        llm_config.qk_norm = model_args["llm_qk_norm"]
        llm_config.tie_word_embeddings = model_args["tie_word_embeddings"]
        llm_config.layer_module = model_args["layer_module"]

        llm_config.moe_act = model_args["moe_act"]
        llm_config.action_dim = model_args["action_dim"]
        try:
            llm_config.use_proprio = model_args["use_proprio"]
            llm_config.proprio_dim = model_args["proprio_dim"]
            self.use_proprio = model_args["use_proprio"]
        except:
            llm_config.use_proprio = False
            llm_config.proprio_dim = 0
            self.use_proprio = False
        llm_config.action_intermediate_size = model_args["action_intermediate_size"]
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(basemodel_dir, "vit_config.json"))
        vit_config.rope = model_args["vit_rope"]
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

        vae_model, vae_config = load_ae(local_path=os.path.join(basemodel_dir, "ae.safetensors"))
        config = UAMConfig(
            visual_gen=training_args["visual_gen"],
            visual_und=training_args["visual_und"],
            action_pred=training_args["action_pred"],
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=model_args["vit_max_num_patch_per_side"],  # 70
            connector_act=model_args["connector_act"],
            latent_patch_size=model_args["latent_patch_size"],  # 2
            max_latent_size=model_args["max_latent_size"],  # 64
            max_action_lens=model_args["max_action_lens"],  # 10
        )
        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            self.model = UAM(language_model, vit_model, config)
            self.model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

        tokenizer = Qwen2Tokenizer.from_pretrained(basemodel_dir)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
        if "512" in ckpt_path:
            print("=" * 10 + "Using 512x512 VAE and 224x224 ViT transforms" + "=" * 10)
            vae_transform = ImageTransform(512, 512, 16)
            vit_transform = ImageTransform(224, 224, 14)
        else:
            print("=" * 10 + "Using 256x256 VAE and 256x256 ViT transforms" + "=" * 10)
            vae_transform = ImageTransform(256, 256, 16)
            vit_transform = ImageTransform(256, 256, 14)
        max_mem_per_gpu = "80GiB"

        print("Setting up device mapping...")
        device_map = infer_auto_device_map(
            self.model,
            max_memory={rank: max_mem_per_gpu},
            no_split_module_classes=["UAM", "Qwen2MoTDecoderLayer"],
            dtype=torch.bfloat16,  # Use bf16 for device mapping
        )
        print("Device map:", device_map)

        same_device_modules = [
            'language_model.model.embed_tokens',
            'time_embedder',
            'latent_pos_embed',
            'vae2llm',
            'llm2vae',
            'connector',
            'vit_pos_embed',
            "act2llm",
            "llm2act",
            "act_time_embedder",
            "action_pos_embed",
        ]
        first_device = device_map.get(same_device_modules[0])
        if first_device is not None:
            for k in same_device_modules:
                if k in device_map:
                    device_map[k] = first_device

        print("Final device map:", device_map)
        print(f"Loading checkpoint directly in bfloat16: {ckpt_path}")
        self.model = load_checkpoint_and_dispatch(
            self.model,
            checkpoint=ckpt_path,
            device_map=device_map,
            offload_buffers=False,
            dtype=torch.bfloat16,  # Load directly as bf16
            force_hooks=True,
            strict=True,
        )

        self.model = self.model.eval()
        print('Model loaded directly in bfloat16!')
        print(f"Model dtype: {next(self.model.parameters()).dtype}")
        print("Model loading completed successfully!")
        self.inferencer = InterleaveInferencer(
            model=self.model,
            vae_model=vae_model,
            tokenizer=tokenizer,
            vae_transform=vae_transform,
            vit_transform=vit_transform,
            new_token_ids=new_token_ids,
            use_proprio=self.use_proprio,
        )
        self.inference_hyper = dict(
            cfg_text_scale=1.0,
            cfg_img_scale=1.0,
            cfg_interval=[0.0, 1.0],
            timestep_shift=1.0,  # consistent with training
            cfg_renorm_min=0.0,
            cfg_renorm_type="text_channel",
        )
        if dist.get_rank() == 0:
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, "inference_hyper.json"), "w") as f:
                gen_config = copy.deepcopy(self.inference_hyper)
                gen_config["ckpt_path"] = ckpt_path
                json.dump(gen_config, f, indent=4)

        self.rank = rank
        self.device = torch.device(f"cuda:{self.rank}")
        self.ckpt_path = ckpt_path
        self.save_dir = save_dir
        self.debug = debug
        self.execute_step = execute_step
        self.use_relative = use_relative
        if not self.use_relative:
            print("#" * 10 + "Warning using absolute action space" + "#" * 10)
        self.action_dim = model_args["action_dim"]
        self.input_size = input_size
        print("=" * 10 + f"Using input_size={self.input_size}" + "=" * 10)
        self.rollout_step_counter = 0
        self.action_hist_list = []

    def reset(self):
        self.rollout_step_counter = 0
        self.action_hist_list = []

    def step(self, obs, goal, execute_step=None):
        if execute_step is None:
            execute_step = self.execute_step
        if self.rollout_step_counter % execute_step == 0:
            """Step function."""
            image = obs["rgb_obs"]["rgb_static"]
            image = Image.fromarray(image).resize(self.input_size)
            if self.multi_view:
                image_gripper = obs["rgb_obs"]["rgb_gripper"]
                image_gripper = Image.fromarray(image_gripper).resize(self.input_size)

            if self.debug:
                print(goal)

            input_list = [image, image_gripper, goal, image] if self.multi_view else [image, goal, image]
            if self.use_proprio:
                input_list.append(np.array(obs['robot_obs'][[0, 1, 2, 3, 4, 5, 6, 14]]).reshape(1, 8))
            output_list = self.inferencer.interleave_inference_w_action(
                input_lists=input_list,
                action_shape=(10, self.action_dim),
                show_tqdm=False,
                num_timesteps=10,
                action_image_index=2 if not self.multi_view else 3,
                **self.inference_hyper,
            )

            action = output_list[1]
            if self.debug:
                combine_images([image, image_gripper] if self.multi_view else [image],
                               os.path.join(
                                   self.predicted_images_dir,
                                   f"{self.rollout_step_counter}_{goal}_uam.png".replace("/", "-")))
                print(action)

            action = action.squeeze()
            assert len(self.action_hist_list) == 0
            assert action.shape[0] == self.execute_step
            self.action_hist_list = list(action)
            action = self.action_hist_list.pop(0)  # (7,)
        else:
            action = self.action_hist_list.pop(0)

        if isinstance(action, torch.Tensor):
            action = action.squeeze()
            if action.ndim == 2:
                action = action[0]

        if not self.use_relative:
            action_tensor = action
            if action_tensor.shape[-1] == 7:
                slice_ids = [3, 6]
            elif action_tensor.shape[-1] == 8:
                slice_ids = [3, 7]
            else:
                raise NotImplementedError
            action = np.split(action_tensor.squeeze().cpu().detach().numpy(), slice_ids)

        action[-1] = 1 if action[-1] > 0 else -1

        self.rollout_step_counter += 1
        return action
