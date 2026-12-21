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
import time
from scipy.spatial.transform import Rotation as R
import numpy as np
import requests
from io import BytesIO
import subprocess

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
import yaml


def resolve_dataset_config_path(config_path):
    return config_path


def recover_absolute_quats(rel_quat, initial_abs_quat):
    """Recover an absolute quaternion from a relative quaternion and the initial pose."""

    current_abs_rot = R.from_quat(initial_abs_quat)

    rel_rot = R.from_quat(rel_quat)

    abs_rot = current_abs_rot * rel_rot

    return np.array(abs_rot.as_quat())


def main():
    """Run single-step UAM image and action inference on ALOHA examples."""
    parser = argparse.ArgumentParser(description="Run single-step UAM inference on ALOHA samples.")
    parser.add_argument("ckpt_path", help="Checkpoint directory (with model_bf16.safetensors)")
    parser.add_argument("--vqa", default=True, action="store_false", help="whether to test vqa cases")
    parser.add_argument(
        "--basemodel_dir",
        default="hf/BAGEL-7B-MoT",
        help="Path to the pretrained base model directory.",
    )
    parser.add_argument(
        "--test_sample_dir",
        default="samples/action-case",
        help="Directory containing cot.jsonl and image/ for open-loop future-image and action inference.",
    )
    parser.add_argument(
        "--normalize_stats_dir",
        default=None,
        help="Directory containing data_meta.jsonl for normalized ALOHA actions.",
    )
    parser.add_argument(
        "--vqa_json_dir",
        default="samples/VQA-case",
        help="Directory containing prompt.json and VQA images.",
    )
    args = parser.parse_args()
    basemodel_dir = args.basemodel_dir
    ckpt_dir = os.path.dirname(args.ckpt_path)
    if args.ckpt_path.endswith("bf16.safetensors"):
        ckpt_path = args.ckpt_path
    else:
        ckpt_path = args.ckpt_path.replace(".safetensors", "_bf16.safetensors")
        if not os.path.exists(ckpt_path):
            print("=================transfer ckpt to bf16=================")
            subprocess.run(["python3", "transfer_fp32_bf16.py", args.ckpt_path], check=True)
    assert os.path.exists(ckpt_path), f"generating ckpt {ckpt_path} failed"

    test_sample_dir = args.test_sample_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    case_dir = args.vqa_json_dir if args.vqa else test_sample_dir
    output_folder = f"{ckpt_dir}_{os.path.basename(os.path.normpath(case_dir))}_output_{timestamp}"

    model_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "model_args.json"), "r"))
    data_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "data_args.json"), "r"))
    training_args = json.load(open(os.path.join(os.path.dirname(ckpt_dir), "training_args.json"), "r"))
    assert training_args["action_pred"], "action_pred must be True"

    print(f"Available GPUs: {torch.cuda.device_count()}")
    print(f"GPU memory per device:")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB")

    llm_config = Qwen2Config.from_json_file(os.path.join(basemodel_dir, "llm_config.json"))
    llm_config.qk_norm = model_args["llm_qk_norm"]
    llm_config.tie_word_embeddings = model_args["tie_word_embeddings"]
    llm_config.layer_module = model_args["layer_module"]

    llm_config.moe_act = model_args["moe_act"]
    llm_config.action_dim = model_args["action_dim"]
    llm_config.action_intermediate_size = model_args["action_intermediate_size"]
    try:
        llm_config.use_proprio = model_args["use_proprio"]
        llm_config.proprio_dim = model_args["proprio_dim"]
    except:
        llm_config.use_proprio = False
        llm_config.proprio_dim = 0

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
        model = UAM(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(basemodel_dir)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    if "512" in args.ckpt_path:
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
        model,
        max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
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

    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device
            else:
                device_map[k] = "cuda:0"
    else:
        first_device = device_map.get(same_device_modules[0])
        if first_device is not None:
            for k in same_device_modules:
                if k in device_map:
                    device_map[k] = first_device

    print("Final device map:", device_map)

    print(f"Loading checkpoint directly in bfloat16: {ckpt_path}")
    print("Loading model from safetensors file...")

    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=ckpt_path,
        device_map=device_map,
        offload_buffers=False,
        dtype=torch.bfloat16,  # Load directly as bf16
        force_hooks=True,
        strict=True,
    )

    model = model.eval()

    print('Model loaded directly in bfloat16!')
    print(f"Model dtype: {next(model.parameters()).dtype}")
    print("Model loading completed successfully!")

    print("GPU memory usage after loading:")
    for i in range(torch.cuda.device_count()):
        if torch.cuda.memory_allocated(i) > 0:
            allocated = torch.cuda.memory_allocated(i) / 1e9
            cached = torch.cuda.memory_reserved(i) / 1e9
            print(f"  GPU {i}: {allocated:.1f}GB allocated, {cached:.1f}GB cached")

    from inferencer_uam import InterleaveInferencer

    inferencer = InterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
        use_proprio=model_args["use_proprio"],
    )

    import random
    import numpy as np

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dataset_args = yaml.safe_load(open(resolve_dataset_config_path(data_args["dataset_config_file"]),
                                       'r'))["aloha_action"]

    normalize_stats_dir = args.normalize_stats_dir or test_sample_dir
    normalize_stats_path = os.path.join(normalize_stats_dir, "data_meta.jsonl")
    if os.path.exists(normalize_stats_path):
        with open(normalize_stats_path, 'r') as f:
            normalize_stats = json.load(f)
    else:
        print(f"Normalization stats not found at {normalize_stats_path}; using identity stats for sample inference.")
        normalize_stats = {
            "action": {
                "mean": [0.0] * model_args["action_dim"],
                "std": [1.0] * model_args["action_dim"],
            },
            "arm_pose": {
                "mean": [0.0] * model_args.get("proprio_dim", model_args["action_dim"]),
                "std": [1.0] * model_args.get("proprio_dim", model_args["action_dim"]),
            },
            "proprio": {
                "mean": [0.0] * model_args.get("proprio_dim", model_args["action_dim"]),
                "std": [1.0] * model_args.get("proprio_dim", model_args["action_dim"]),
            },
        }

    inference_hyper = dict(
        cfg_text_scale=1.0,
        cfg_img_scale=1.0,
        cfg_interval=[0.0, 1.0],
        timestep_shift=1.0,  # consistent with training
        cfg_renorm_min=0.0,
        cfg_renorm_type="text_channel",
    )

    os.makedirs(output_folder, exist_ok=True)
    with open(os.path.join(output_folder, "inference_hyper.json"), "w") as f:
        gen_config = copy.deepcopy(inference_hyper)
        gen_config["ckpt_path"] = ckpt_path
        json.dump(gen_config, f, indent=4)

    if args.vqa:
        vqa_json_dir = args.vqa_json_dir
        with open(os.path.join(vqa_json_dir, "prompt.json"), "r") as f:
            vqa_case = json.load(f)
        reasoning = []
        for case in vqa_case:
            image = Image.open(os.path.join(vqa_json_dir, case["image"]))
            prompt = case["prompt"]
            output = inferencer.interleave_inference_wo_action(
                input_lists=[image, prompt],  #
                understanding_output=True,
                system_prompt=None,
                use_vae_for_understanding_output=False,
                **inference_hyper,
            )
            extracted_text = output[0].split('<|im_end|>')[0].split('<|im_start|>')[1]
            print(extracted_text)
            reasoning.append({
                "input": prompt,
                "image": case["image"],
                "output_text": extracted_text,
            })
        with open(os.path.join(output_folder, f"uam.json".replace("/", "-")), "w") as f:
            json.dump(reasoning, f, indent=4)
        # return

    jsonl_path = os.path.join(test_sample_dir, 'cot.jsonl')
    with open(jsonl_path, 'r') as f:
        raw_data = f.readlines()
    image_prefix_dir = os.path.join(test_sample_dir, 'image')

    for j, json_line in enumerate(raw_data):
        data_item = json.loads(json_line.strip())
        overal_instruction = data_item["Question"][0]
        prompt = f"Move forward with instruction: <{overal_instruction}>"
        image_1 = Image.open(os.path.join(image_prefix_dir, data_item[f"problem_image_1"]))
        image_2 = Image.open(os.path.join(image_prefix_dir, data_item[f"problem_image_2"]))
        image_3 = Image.open(os.path.join(image_prefix_dir, data_item[f"problem_image_3"]))
        images_folder = os.path.join(output_folder, "images")
        os.makedirs(images_folder, exist_ok=True)

        print('-' * 50)
        print(prompt)

        input_list = [prompt, image_1, image_2, image_3]

        time_start = time.time()
        print("1. Generating image without action...")
        output_list = inferencer.interleave_inference_wo_action(
            input_lists=input_list, num_timesteps=10, image_noise_mode="noise", image_noise=None, **inference_hyper)
        output_image_wo_action = output_list[0]
        print(output_image_wo_action.size)  # (256, 256)
        output_image_wo_action = output_image_wo_action.resize(image_1.size)

        print("2. Generating action...")
        input_list += [image_1]
        time_start = time.time()
        if model_args.get("use_proprio", False):
            proprio_joint = np.array(data_item["proprio"])
            proprio = np.array(data_item['end_pose'][0])
            proprio_joint = proprio_joint * normalize_stats['proprio']['std'] + normalize_stats['proprio']['mean']
            proprio = proprio * normalize_stats['arm_pose']['std'] + normalize_stats['arm_pose']['mean']
            proprio[7:8] = proprio_joint[7:8]
            proprio[15:16] = proprio_joint[13:14]
            proprio = np.expand_dims(proprio, axis=0)

            input_list += [proprio]

        output_list = inferencer.interleave_inference_w_action(
            input_lists=input_list,
            action_shape=(dataset_args["step"], model_args["action_dim"]),
            action_image_index=4,  # (text, image1, image2,image3, action_image, (proprio))
            **inference_hyper,
        )
        time_end = time.time()
        print("action inference time:", time_end - time_start)

        output_image_w_action = output_list[0]
        action = output_list[1].cpu().numpy()
        action = action * normalize_stats['action']['std'] + normalize_stats['action']['mean']

        if output_image_w_action is not None:
            combine_images([image_2, image_3, image_1, output_image_wo_action, output_image_w_action],
                           os.path.join(images_folder, f"{j}_{prompt}_uam.png".replace("/", "-")))
        else:
            combine_images([image_2, image_3, image_1, output_image_wo_action],
                           os.path.join(images_folder, f"{j}_{prompt}_uam.png".replace("/", "-")))
        print("action:", action)  # (step, action_dim)

        state = np.array(data_item['end_pose'][0]).reshape(1, -1)  # (1, action_dim)
        abs_action = np.concatenate((state, action), axis=0)  # (step+1, action_dim)
        for i in range(1, abs_action.shape[0]):
            abs_action[i, 0:3] = abs_action[0, 0:3] + abs_action[i, 0:3]
            abs_action[i, 8:11] = abs_action[0, 8:11] + abs_action[i, 8:11]
            abs_action[i, 3:7] = recover_absolute_quats(abs_action[i, 3:7], abs_action[0, 3:7])
            abs_action[i, 11:15] = recover_absolute_quats(abs_action[i, 11:15], abs_action[0, 11:15])

        reasoning_data = {
            "prompt": prompt,
            "action": action.tolist(),
            "gt_action": data_item["rel_end_pose"],
            "abs_action": abs_action.tolist(),
            "gt_abs_action": data_item["end_pose"],
        }

        os.makedirs(os.path.join(output_folder, "reasoning_data"), exist_ok=True)
        json_path = os.path.join(output_folder, "reasoning_data", f"{j}_reasoning_data.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(reasoning_data, f, indent=2, ensure_ascii=False)


def combine_images(images, save_path):
    problem_image = images[0]
    combine_width = problem_image.width * len(images)
    combined_image = Image.new('RGB', (combine_width, problem_image.height))
    for i, image in enumerate(images):
        image = image.resize(problem_image.size)
        combined_image.paste(image, (i * problem_image.width, 0))
    combined_image.save(save_path)


if __name__ == '__main__':
    main()
