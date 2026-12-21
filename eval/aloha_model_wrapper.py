import json
from PIL import Image
import numpy as np

from inferencer_uam import InterleaveInferencer
import torch.distributed as dist
import os
import json
import torch
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights

from scipy.spatial.transform import Rotation as R

from data.transforms import ImageTransform
from data.data_utils import add_special_tokens
from modeling.uam import (UAMConfig, UAM, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.autoencoder import load_ae
from eval.eval_utils import combine_images


def recover_absolute_quats(rel_quat, initial_abs_quat):
    """Recover an absolute quaternion from a relative quaternion and the initial pose."""

    current_abs_rot = R.from_quat(initial_abs_quat)

    rel_rot = R.from_quat(rel_quat)

    abs_rot = current_abs_rot * rel_rot

    return np.array(abs_rot.as_quat())


class CustomModel:

    def __init__(
        self,
        ckpt_path,
        rank,
        save_dir=None,
        debug=False,
        input_size=(200, 200),
        execute_step=10,
        action_type="relative",
        proprio_type="proprio",
        basemodel_dir="hf/BAGEL-7B-MoT",
        normalize_stats_path="data/aloha/data_meta.jsonl",
        hirt_freq=1,
    ):
        ckpt_dir = os.path.dirname(ckpt_path)
        if ckpt_path.endswith("bf16.safetensors"):
            ckpt_path = ckpt_path
        else:
            if not os.path.exists(ckpt_path.replace(".safetensors", "_bf16.safetensors")):
                if dist.get_rank() == 0:
                    print("=================transfer ckpt to bf16=================")
                    os.system(f"python3 transfer_fp32_bf16.py {ckpt_path}")
            dist.barrier()
            ckpt_path = ckpt_path.replace(".safetensors", "_bf16.safetensors")
        assert os.path.exists(ckpt_path), f"generating ckpt {ckpt_path} failed"
        if debug:
            self.predicted_images_dir = os.path.join(save_dir, f"predicted_images_rank{rank}")
            os.makedirs(self.predicted_images_dir, exist_ok=True)
        model_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "model_args.json"), "r"))
        training_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "training_args.json"), "r"))
        assert training_args["action_pred"], "action_pred must be True"

        with open(normalize_stats_path, 'r') as f:
            self.normalize = json.load(f)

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

        self.rank = rank
        self.device = torch.device(f"cuda:{self.rank}")
        self.ckpt_path = ckpt_path
        self.save_dir = save_dir
        self.debug = debug
        self.execute_step = execute_step
        self.action_type = action_type
        self.proprio_type = proprio_type
        self.action_lens = 24

        self.action_dim = model_args["action_dim"]
        self.input_size = input_size
        print("=" * 10 + f"Using input_size={self.input_size}" + "=" * 10)
        self.rollout_step_counter = 0
        self.action_hist_list = []
        self.output_chunck = True
        self.hirt_freq = hirt_freq
        if not self.use_proprio:
            assert self.hirt_freq == 1, "hirt_freq must be 1 when not using proprio"

    def reset(self):
        self.rollout_step_counter = 0
        self.action_hist_list = []
        self.hirt_cnt = 0

    def step(self, obs, execute_step=None):
        if execute_step is None:
            execute_step = self.execute_step
        if self.rollout_step_counter % execute_step == 0 or self.output_chunck:
            print('start inference')
            print('using hirt freq:', self.hirt_freq)
            """Step function."""
            if self.hirt_cnt % self.hirt_freq == 0:
                image_1 = obs["images"]["cam_high"]  # cam_front
                image_2 = obs["images"]["cam_left_wrist"]  # cam_left
                image_3 = obs["images"]["cam_right_wrist"]  # cam_right
                image_1 = image_1.transpose(1, 2, 0)  # HWC
                image_2 = image_2.transpose(1, 2, 0)  # HWC
                image_3 = image_3.transpose(1, 2, 0)
                image_1 = Image.fromarray(image_1)
                image_2 = Image.fromarray(image_2)
                image_3 = Image.fromarray(image_3)
                goal = obs["prompt"]

                if self.debug:
                    print(goal)
                input_list = [goal, image_1, image_2, image_3, image_1]
            else:
                input_list = []
            self.hirt_cnt += 1

            if self.use_proprio:
                print('propio shape:', obs['proprio'].shape)
                if self.proprio_type == "proprio":
                    input_list.append(np.expand_dims(np.array(obs['proprio']), axis=0))  # (1, proprio_dim)
                elif self.proprio_type == "endpose" or self.proprio_type == "endpose_norm":
                    proprio_joint = np.array(obs['proprio'])
                    proprio = np.array(obs['state'])
                    if self.proprio_type == "endpose_norm":
                        proprio = (proprio - self.normalize['arm_pose']['mean']) / self.normalize['arm_pose']['std']
                        proprio_joint = (proprio_joint -
                                         self.normalize['proprio']['mean']) / self.normalize['proprio']['std']
                    proprio[7:8] = proprio_joint[6:7]
                    proprio[15:16] = proprio_joint[13:14]
                    input_list.append(np.expand_dims(proprio, axis=0))  # (1, proprio_dim)

            output_list = self.inferencer.interleave_inference_w_action(
                input_lists=input_list,
                action_shape=(self.action_lens, self.action_dim),
                show_tqdm=False,
                num_timesteps=10,
                action_image_index=4,
                hirt_proprio=True,
                **self.inference_hyper)

            action = output_list[1]
            if self.debug:
                combine_images([image_1, image_2, image_3],
                               os.path.join(self.predicted_images_dir,
                                            f"{self.rollout_step_counter}_{goal}_uam.png".replace("/", "-")))
                print(action)

            action = action.squeeze()
            if self.action_type == "relative":
                action = action.cpu().numpy()
                action = action * self.normalize['action']['std'] + self.normalize['action']['mean']
                action[0, 0:3] = obs['state'][0:3] + action[0, 0:3]
                action[0, 8:11] = obs['state'][8:11] + action[0, 8:11]
                action[0, 3:7] = recover_absolute_quats(action[0, 3:7], obs['state'][3:7])
                action[0, 11:15] = recover_absolute_quats(action[0, 11:15], obs['state'][11:15])
                for i in range(1, action.shape[0]):
                    action[i, 0:3] = action[i - 1, 0:3] + action[i, 0:3]
                    action[i, 8:11] = action[i - 1, 8:11] + action[i, 8:11]
                    action[i, 3:7] = recover_absolute_quats(action[i, 3:7], action[i - 1, 3:7])
                    action[i, 11:15] = recover_absolute_quats(action[i, 11:15], action[i - 1, 11:15])
            elif self.action_type == "accumulate_relative":
                action = action.cpu().numpy()
                action = action * self.normalize['action']['std'] + self.normalize['action']['mean']
                for i in range(0, action.shape[0]):
                    action[i, 0:3] = obs['state'][0:3] + action[i, 0:3]
                    action[i, 8:11] = obs['state'][8:11] + action[i, 8:11]
                    action[i, 3:7] = recover_absolute_quats(action[i, 3:7], obs['state'][3:7])
                    action[i, 11:15] = recover_absolute_quats(action[i, 11:15], obs['state'][11:15])
            print('action:', action)
            if self.output_chunck:
                return {"actions": action}
            assert len(self.action_hist_list) == 0
            self.action_hist_list = list(action)
            action = self.action_hist_list.pop(0)  # (7,)
        else:
            action = self.action_hist_list.pop(0)

        self.rollout_step_counter += 1
        return {"actions": action}
