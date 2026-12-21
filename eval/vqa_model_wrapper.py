import copy
import json
import os
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch
from PIL import Image

from data.data_utils import add_special_tokens
from data.transforms import ImageTransform
from inferencer_uam import InterleaveInferencer
from modeling.autoencoder import load_ae
from modeling.qwen2 import Qwen2Tokenizer
from modeling.uam import (
    Qwen2Config,
    Qwen2ForCausalLM,
    SiglipVisionConfig,
    SiglipVisionModel,
    UAM,
    UAMConfig,
)


def _is_rank0():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _resolve_run_dir(ckpt_dir):
    candidates = [Path(ckpt_dir).parent, Path(ckpt_dir)]
    required = ["model_args.json", "data_args.json", "training_args.json"]
    for candidate in candidates:
        if all((candidate / name).exists() for name in required):
            return candidate
    raise FileNotFoundError(
        f"Cannot find UAM run config files near checkpoint directory: {ckpt_dir}"
    )


def _maybe_use_bf16_checkpoint(ckpt_path):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.name.endswith(".safetensors"):
        return ckpt_path

    if "bf16" in ckpt_path.name:
        return ckpt_path

    bf16_path = ckpt_path.with_name(ckpt_path.stem + "_bf16.safetensors")
    if bf16_path.exists():
        return bf16_path

    transfer_script = "transfer_fp32_bf16.py"
    if Path(transfer_script).exists() and _is_rank0():
        print("================= transfer checkpoint to bf16 =================")
        subprocess.run(["python3", transfer_script, str(ckpt_path)], check=True)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    return bf16_path if bf16_path.exists() else ckpt_path


def _load_json(path):
    with open(path, "r") as f:
        return json.load(f)


class CustomModel:
    """UAM wrapper for VLM/VQA evaluation."""

    def __init__(
        self,
        ckpt_path,
        save_dir=None,
        debug=False,
        input_size=(980, 378),
        basemodel_dir="hf/BAGEL-7B-MoT",
    ):
        ckpt_path = _maybe_use_bf16_checkpoint(ckpt_path)
        assert ckpt_path.exists(), f"checkpoint not found: {ckpt_path}"

        ckpt_dir = ckpt_path.parent
        run_dir = _resolve_run_dir(ckpt_dir)
        model_args = _load_json(run_dir / "model_args.json")
        training_args = _load_json(run_dir / "training_args.json")

        self.use_proprio = model_args.get("use_proprio", False)
        self.ckpt_path = str(ckpt_path)
        self.save_dir = save_dir
        self.debug = debug
        self.input_size = input_size

        print("using UAM")
        print("=" * 10 + f"Using input_size={self.input_size}" + "=" * 10)

        llm_config = Qwen2Config.from_json_file(os.path.join(basemodel_dir, "llm_config.json"))
        llm_config.qk_norm = model_args["llm_qk_norm"]
        llm_config.tie_word_embeddings = model_args["tie_word_embeddings"]
        llm_config.layer_module = model_args["layer_module"]
        llm_config.moe_act = model_args["moe_act"]
        llm_config.action_dim = model_args["action_dim"]
        llm_config.action_intermediate_size = model_args["action_intermediate_size"]
        llm_config.use_proprio = self.use_proprio
        llm_config.proprio_dim = model_args.get("proprio_dim", 0)

        vit_config = SiglipVisionConfig.from_json_file(os.path.join(basemodel_dir, "vit_config.json"))
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
        vit_config.rope = model_args["vit_rope"]

        vae_model, vae_config = load_ae(local_path=os.path.join(basemodel_dir, "ae.safetensors"))
        config = UAMConfig(
            visual_gen=training_args.get("visual_gen", True),
            visual_und=training_args.get("visual_und", True),
            action_pred=training_args.get("action_pred", True),
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=model_args["vit_max_num_patch_per_side"],
            connector_act=model_args["connector_act"],
            latent_patch_size=model_args["latent_patch_size"],
            max_latent_size=model_args["max_latent_size"],
            max_action_lens=model_args["max_action_lens"],
        )

        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            self.model = UAM(language_model, vit_model, config)
            self.model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(
                vit_config, meta=True
            )

        tokenizer = Qwen2Tokenizer.from_pretrained(basemodel_dir)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

        vae_transform = ImageTransform(input_size[0], input_size[1], 14)
        vit_transform = ImageTransform(input_size[0], input_size[1], 14)

        print("Setting up device mapping...")
        max_mem_per_gpu = "80GiB"
        device_map = infer_auto_device_map(
            self.model,
            max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
            no_split_module_classes=["UAM", "Qwen2MoTDecoderLayer"],
            dtype=torch.bfloat16,
        )

        same_device_modules = [
            "language_model.model.embed_tokens",
            "time_embedder",
            "latent_pos_embed",
            "vae2llm",
            "llm2vae",
            "connector",
            "vit_pos_embed",
            "act2llm",
            "llm2act",
            "act_time_embedder",
            "action_pos_embed",
        ]
        first_device = device_map.get(same_device_modules[0])
        if first_device is not None:
            for module_name in same_device_modules:
                if module_name in device_map:
                    device_map[module_name] = first_device

        print("Final device map:", device_map)
        print(f"Loading checkpoint directly in bfloat16: {ckpt_path}")
        self.model = load_checkpoint_and_dispatch(
            self.model,
            checkpoint=str(ckpt_path),
            device_map=device_map,
            offload_buffers=False,
            dtype=torch.bfloat16,
            force_hooks=True,
            strict=True,
        )

        self.model = self.model.eval()
        print("Model loaded directly in bfloat16!")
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
            timestep_shift=1.0,
            cfg_renorm_min=0.0,
            cfg_renorm_type="text_channel",
        )

        if save_dir and _is_rank0():
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, "inference_hyper.json"), "w") as f:
                gen_config = copy.deepcopy(self.inference_hyper)
                gen_config["ckpt_path"] = str(ckpt_path)
                json.dump(gen_config, f, indent=4)

    def reset(self):
        pass

    def chat(self, question, images, dataset=None):
        input_lists = []
        for image in images or []:
            input_lists.append(Image.open(image).convert("RGB"))
        input_lists.append(question)

        output = self.inferencer.interleave_inference_wo_action(
            input_lists,
            understanding_output=True,
            system_prompt=None,
            use_vae_for_understanding_output=False,
            **self.inference_hyper,
        )

        text = output[0] if isinstance(output, (list, tuple)) else output
        if "<|im_start|>" in text:
            text = text.split("<|im_start|>", 1)[1]
        if "<|im_end|>" in text:
            text = text.split("<|im_end|>", 1)[0]
        return text.strip()
