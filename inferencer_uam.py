# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0 AND CC-BY-NC-4.0
# Upstream code remains under Apache-2.0.
# Modified by the UAM contributors. UAM changes are licensed under CC-BY-NC-4.0.

from copy import deepcopy
from typing import List, Dict, Optional, Union, Any

from PIL import Image
import torch
import numpy as np
from data.data_utils import pil_img2rgb
from modeling.uam.qwen2_navit import NaiveCache
from modeling.uam import UAM

VLM_THINK_SYSTEM_PROMPT = '''Generation Instructions: You should first think about the reasoning process in the mind and then provide the user with the answer. 
The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> answer here'''

GEN_THINK_SYSTEM_PROMPT = '''Generation Instructions: You should first think about the planning process in the mind and then generate the image. 
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here'''


class InterleaveInferencer:

    def __init__(self,
                 model: UAM,
                 vae_model,
                 tokenizer,
                 vae_transform,
                 vit_transform,
                 new_token_ids,
                 use_proprio=False):
        self.model = model
        self.vae_model = vae_model
        self.tokenizer = tokenizer
        self.vae_transform = vae_transform
        self.vit_transform = vit_transform
        self.new_token_ids = new_token_ids
        self.use_proprio = use_proprio

    def init_gen_context(self):
        gen_context = {
            'kv_lens': [0],
            'ropes': [0],
            'past_key_values': NaiveCache(self.model.config.llm_config.num_hidden_layers),
        }
        if self.use_proprio:
            gen_context['proprio_latent'] = None
        return gen_context

    @torch.no_grad()
    def update_context_text(self, text, gen_context, debug=False):

        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        generation_input, kv_lens, ropes = self.model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[text],
            tokenizer=self.tokenizer,
            new_token_ids=self.new_token_ids,
        )

        past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        if debug:
            self.model.print_debug_info(generation_input)

        return gen_context

    @torch.no_grad()
    def update_context_image(self, image, gen_context, vae=True, vit=True, debug=False, need_vae_type="clean"):

        assert vae or vit
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        if vae:
            if need_vae_type == "pure_noise":
                timestep = 1
            elif need_vae_type == "clean":
                timestep = 0
            elif need_vae_type == "frame1":
                timestep = 1  # timestep =1 but not adding noise to input frame
            else:
                raise ValueError(f"Unknown need_vae_type: {need_vae_type}")
            generation_input, kv_lens, ropes = self.model.prepare_vae_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=self.vae_transform,
                new_token_ids=self.new_token_ids,
                timestep=timestep,
            )
            past_key_values = self.model.forward_cache_update_vae(
                self.vae_model, past_key_values, need_vae_type=need_vae_type, **generation_input)
            if debug:
                self.model.print_debug_info(generation_input)

        if vit:
            generation_input, kv_lens, ropes = self.model.prepare_vit_images(
                curr_kvlens=kv_lens,
                curr_rope=ropes,
                images=[image],
                transforms=self.vit_transform,
                new_token_ids=self.new_token_ids,
            )
            past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)
            if debug:
                self.model.print_debug_info(generation_input)

        gen_context['kv_lens'] = kv_lens
        gen_context['ropes'] = ropes
        gen_context['past_key_values'] = past_key_values

        return gen_context

    @torch.no_grad()
    def gen_image(
            self,
            image_shape,
            gen_context,
            cfg_text_scale=4.0,
            cfg_img_scale=1.5,
            cfg_text_precontext=None,
            cfg_img_precontext=None,
            cfg_interval=(0.4, 1.0),
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            num_timesteps=50,
            timestep_shift=3.0,
            debug=False,
            show_tqdm=True,
            image_noise=None,  # [None, Image.Image], default none for noise
    ):
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        if image_noise is not None:
            if isinstance(image_noise, list):
                image_noise = [self.vae_transform.resize_transform(pil_img2rgb(img)) for img in image_noise]
            else:
                image_noise = self.vae_transform.resize_transform(pil_img2rgb(image_noise))
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            image_sizes=[image_shape],
            new_token_ids=self.new_token_ids,
            image_noises=[image_noise],
            transforms=self.vae_transform,
            vae_model=self.vae_model,
        )
        if debug:
            self.model.print_debug_info(generation_input)

        cfg_text_past_key_values = cfg_text_precontext['past_key_values']
        kv_lens_cfg = cfg_text_precontext['kv_lens']
        ropes_cfg = cfg_text_precontext['ropes']
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        if debug:
            self.model.print_debug_info(generation_input_cfg_text)

        cfg_img_past_key_values = cfg_img_precontext['past_key_values']
        kv_lens_cfg = cfg_img_precontext['kv_lens']
        ropes_cfg = cfg_img_precontext['ropes']
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=kv_lens_cfg,
            curr_rope=ropes_cfg,
            image_sizes=[image_shape],
        )
        if debug:
            self.model.print_debug_info(generation_input_cfg_img)

        unpacked_latent = self.model.generate_image(
            past_key_values=past_key_values,
            cfg_text_past_key_values=cfg_text_past_key_values,
            cfg_img_past_key_values=cfg_img_past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            **generation_input,
            cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
            cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
            cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
            cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
            cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
            cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
            cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
            cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            show_tqdm=show_tqdm,
        )

        image = self.decode_image(unpacked_latent[0], image_shape)
        return image

    def decode_image(self, latent, image_shape):
        H, W = image_shape
        h, w = H // self.model.latent_downsample, W // self.model.latent_downsample

        latent = latent.reshape(1, h, w, self.model.latent_patch_size, self.model.latent_patch_size,
                                self.model.latent_channel)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, self.model.latent_channel, h * self.model.latent_patch_size,
                                w * self.model.latent_patch_size)
        image = self.vae_model.decode(latent)
        image = (image * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255
        image = Image.fromarray((image).to(torch.uint8).cpu().numpy())

        return image

    @torch.no_grad()
    def gen_text(self,
                 gen_context,
                 max_length: int = 500,
                 do_sample: bool = True,
                 temperature: float = 1.0,
                 debug=False):
        gen_context = deepcopy(gen_context)
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']

        generation_input = self.model.prepare_start_tokens(kv_lens, ropes, self.new_token_ids)
        if debug:
            self.model.print_debug_info(generation_input)
        unpacked_latent = self.model.generate_text(
            past_key_values=past_key_values,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            end_token_id=self.new_token_ids['eos_token_id'],
            **generation_input,
        )

        output = self.tokenizer.decode(unpacked_latent[:, 0])
        return output

    @torch.no_grad()
    def gen_action(
        self,
        action_shape,
        gen_context,
        image_shape=None,
        cfg_text_scale=1.0,
        cfg_img_scale=1.0,
        cfg_text_precontext=None,
        cfg_img_precontext=None,
        cfg_interval=(0.0, 1.0),
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        num_timesteps=10,
        timestep_shift=1.0,
        debug=False,
        show_tqdm=True,
    ):
        past_key_values = gen_context['past_key_values']
        kv_lens = gen_context['kv_lens']
        ropes = gen_context['ropes']
        assert cfg_text_scale == 1.0 and cfg_img_scale == 1.0, "action cfg not supported"

        generation_input = self.model.prepare_action_latent(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            action_shapes=[action_shape],
            new_token_ids=self.new_token_ids,
            proprio_latent=[gen_context['proprio_latent']] if self.use_proprio else None,
        )
        if debug:
            self.model.print_debug_info(generation_input)

        unpacked_latent = self.model.generate_action(
            past_key_values=past_key_values,
            num_timesteps=num_timesteps,
            cfg_text_scale=cfg_text_scale,
            cfg_img_scale=cfg_img_scale,
            cfg_interval=cfg_interval,
            cfg_renorm_min=cfg_renorm_min,
            cfg_renorm_type=cfg_renorm_type,
            timestep_shift=timestep_shift,
            show_tqdm=show_tqdm,
            **generation_input,
        )
        action = unpacked_latent[0]
        return [None, action]

    @torch.no_grad()
    def interleave_inference_wo_action(
        self,
        input_lists: List[Union[str, Image.Image]],
        understanding_output=False,
        system_prompt=None,
        max_think_token_n=1000,
        do_sample=False,
        text_temperature=0.3,
        cfg_text_scale=3.0,
        cfg_img_scale=1.5,
        cfg_interval=[0.4, 1.0],
        timestep_shift=3.0,
        num_timesteps=50,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        image_shapes=(1024, 1024),
        debug=False,
        show_tqdm=True,
        image_noise_mode="noise",  # [noise, frame1], default noise
        image_noise=None,
        use_vae_for_understanding_output=False,
    ) -> List[Union[str, Image.Image]]:
        """Run interleaved text-image inference for VLM answers or image generation."""

        output_list = []
        gen_context = self.init_gen_context()
        cfg_text_context = deepcopy(gen_context)
        cfg_img_context = deepcopy(gen_context)
        if image_noise_mode == "noise":
            assert image_noise is None, f"image_noise must be None when image_noise_mode is 'noise', but got {image_noise_mode}"
        elif image_noise_mode == "frame1":
            assert image_noise is not None, f"image_noise must not be None when image_noise_mode is 'frame1', but got {image_noise_mode}"
        else:
            raise ValueError(f"image_noise_mode must be in ['noise', 'frame1'], but got {image_noise_mode}")
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if system_prompt:
                gen_context = self.update_context_text(system_prompt, gen_context, debug=debug)
                cfg_img_context = self.update_context_text(system_prompt, cfg_img_context, debug=debug)

            for i, input_term in enumerate(input_lists):

                if isinstance(input_term, str):

                    cfg_text_context = deepcopy(gen_context)
                    gen_context = self.update_context_text(input_term, gen_context, debug=debug)
                    cfg_img_context = self.update_context_text(input_term, cfg_img_context, debug=debug)

                elif isinstance(input_term, Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context = self.update_context_image(
                        input_term,
                        gen_context,
                        vae=False,
                        debug=debug,
                    )

                    image_shapes = input_term.size[::-1]
                    cfg_text_context = deepcopy(gen_context)

                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")
                if debug:
                    print("gen_context", gen_context)

            if understanding_output:
                gen_text = self.gen_text(
                    gen_context,
                    do_sample=do_sample,
                    temperature=text_temperature,
                    max_length=max_think_token_n,
                    debug=debug)
                output_list.append(gen_text)

            else:
                if isinstance(input_lists[0], Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_lists[0]))
                else:
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_lists[1]))
                print("#" * 10, "Make sure the image to be generated is the first image in input_lists")
                gen_context = self.update_context_image(
                    input_term,
                    gen_context,
                    vit=False,
                    vae=True,
                    debug=debug,
                )

                image_shapes = input_term.size[::-1]
                cfg_text_context = deepcopy(gen_context)

                img = self.gen_image(
                    image_shapes,
                    gen_context,
                    cfg_text_precontext=cfg_text_context,
                    cfg_img_precontext=cfg_img_context,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_interval=cfg_interval,
                    timestep_shift=timestep_shift,
                    num_timesteps=num_timesteps,
                    cfg_renorm_min=cfg_renorm_min,
                    cfg_renorm_type=cfg_renorm_type,
                    debug=debug,
                    show_tqdm=show_tqdm,
                    image_noise=image_noise,
                )

                output_list.append(img)

        return output_list

    def interleave_inference_w_action(
        self,
        input_lists: List[Union[str, Image.Image]],
        system_prompt=None,
        cfg_text_scale=1.0,
        cfg_img_scale=1.0,
        cfg_interval=[0.0, 1.0],
        timestep_shift=1.0,
        num_timesteps=10,
        cfg_renorm_min=0.0,
        cfg_renorm_type="global",
        action_shape=(10, 7),
        debug=False,
        show_tqdm=True,
        action_image_index=-1,
        hirt_proprio=False,
    ) -> List[Union[str, Image.Image]]:
        """Run UAM action inference from interleaved language, images, and optional proprioception."""

        if hirt_proprio:
            if len(input_lists) == 1 and isinstance(input_lists[0], torch.Tensor) or isinstance(
                    input_lists[0], np.ndarray):

                assert hasattr(self,
                               "hirt_gen_context"), "hirt_gen_context must be initialized when hirt_proprio is True"
                gen_context = self.hirt_gen_context
                print("Hirt: Using past gen_context and new proprio for action")
            else:
                gen_context = self.init_gen_context()
                cfg_text_context = deepcopy(gen_context)
                cfg_img_context = deepcopy(gen_context)
                print("Hirt: Update gen_context for action")

        else:
            gen_context = self.init_gen_context()
            cfg_text_context = deepcopy(gen_context)
            cfg_img_context = deepcopy(gen_context)

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            if system_prompt:
                gen_context = self.update_context_text(system_prompt, gen_context, debug=debug)
                cfg_img_context = self.update_context_text(system_prompt, cfg_img_context, debug=debug)

            for i, input_term in enumerate(input_lists):
                if i == action_image_index:
                    if isinstance(input_lists[0], Image.Image):
                        input_term_0 = self.vae_transform.resize_transform(pil_img2rgb(input_lists[0]))
                    else:
                        input_term_0 = self.vae_transform.resize_transform(pil_img2rgb(input_lists[1]))
                    gen_context = self.update_context_image(
                        input_term_0,
                        gen_context,
                        vae=True,
                        vit=False,
                        debug=debug,
                    )

                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context = self.update_context_image(
                        input_term,
                        gen_context,
                        vae=True,
                        vit=False,
                        debug=debug,
                        need_vae_type="pure_noise",
                    )
                    cfg_text_context = deepcopy(gen_context)
                    # print(gen_context["kv_lens"])
                    continue

                if isinstance(input_term, str):

                    cfg_text_context = deepcopy(gen_context)
                    gen_context = self.update_context_text(input_term, gen_context, debug=debug)
                    cfg_img_context = self.update_context_text(input_term, cfg_img_context, debug=debug)
                    # print(gen_context["kv_lens"])

                elif isinstance(input_term, Image.Image):
                    input_term = self.vae_transform.resize_transform(pil_img2rgb(input_term))
                    gen_context = self.update_context_image(
                        input_term,
                        gen_context,
                        vae=False,
                        vit=True,
                        debug=debug,
                    )
                    cfg_text_context = deepcopy(gen_context)
                    image_shape = input_term.size[::-1]
                    # print(gen_context["kv_lens"])

                elif isinstance(input_term, torch.Tensor) or isinstance(input_term, np.ndarray):
                    assert self.use_proprio and i == len(
                        input_lists) - 1, "use_proprio should be True when input_term is proprio"
                    gen_context['proprio_latent'] = input_term if isinstance(
                        input_term, torch.Tensor) else torch.from_numpy(input_term)

                else:
                    raise ValueError(f"Unsupported input type: {type(input_term)}")
                if debug:
                    print("gen_context", gen_context)

            if hirt_proprio:
                self.hirt_gen_context = gen_context

            output_list = self.gen_action(
                action_shape,
                gen_context,
                image_shape=image_shape,
                cfg_text_precontext=cfg_text_context,
                cfg_img_precontext=cfg_img_context,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_interval=cfg_interval,
                timestep_shift=timestep_shift,
                num_timesteps=num_timesteps,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                debug=debug,
                show_tqdm=show_tqdm,
            )

        return output_list
