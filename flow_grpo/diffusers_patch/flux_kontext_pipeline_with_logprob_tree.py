# Copied from https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux/pipeline_flux_kontext.py

from typing import Any, Dict, List, Optional, Union, Callable
import torch
import numpy as np
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.utils import logging
from .sd3_sde_with_logprob import sde_step_with_logprob
import networkx as nx
import random
logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

PREFERRED_KONTEXT_RESOLUTIONS = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]

# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img.retrieve_latents
def retrieve_latents(
    encoder_output: torch.Tensor, generator: Optional[torch.Generator] = None, sample_mode: str = "sample"
):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")

def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu

@torch.no_grad()
def pipeline_with_logprob(
    self,
    image: Optional[PipelineImageInput] = None,
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    negative_prompt: Union[str, List[str]] = None,
    negative_prompt_2: Optional[Union[str, List[str]]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 28,
    sigmas: Optional[List[float]] = None,
    guidance_scale: float = 3.5,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 512,
    max_area: int = 1024**2,
    _auto_resize: bool = True,
    noise_level: float = 0.7,
    return_pt=False,
    branch_config=None
):
    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor

    original_height, original_width = height, width
    aspect_ratio = width / height
    width = round((max_area * aspect_ratio) ** 0.5)
    height = round((max_area / aspect_ratio) ** 0.5)

    multiple_of = self.vae_scale_factor * 2
    width = width // multiple_of * multiple_of
    height = height // multiple_of * multiple_of

    if height != original_height or width != original_width:
        logger.warning(
            f"Generation `height` and `width` have been adjusted to {height} and {width} to fit the model requirements."
        )

    # 1. Check inputs. Raise error if not correct
    self.check_inputs(
        prompt,
        prompt_2,
        height,
        width,
        negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        max_sequence_length=max_sequence_length,
    )

    self._guidance_scale = guidance_scale
    self._joint_attention_kwargs = joint_attention_kwargs
    self._current_timestep = None
    self._interrupt = False

    # 2. Define call parameters
    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = self._execution_device

    lora_scale = (
        self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
    )
    (
        prompt_embeds,
        pooled_prompt_embeds,
        text_ids,
    ) = self.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=max_sequence_length,
        lora_scale=lora_scale,
    )

    # 3. Preprocess image
    if image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
        image = self.image_processor.resize(image, height, width)
        image = self.image_processor.preprocess(image, height, width)
    # 4. Prepare latent variables
    num_channels_latents = self.transformer.config.in_channels // 4
    latents, image_latents, latent_ids, image_ids = self.prepare_latents(
        image.float(),
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
    )
    if image_ids is not None:
        latent_ids = torch.cat([latent_ids, image_ids], dim=0)  # dim 0 is sequence dimension
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        self.scheduler.config.get("base_image_seq_len", 256),
        self.scheduler.config.get("max_image_seq_len", 4096),
        self.scheduler.config.get("base_shift", 0.5),
        self.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, num_inference_steps = retrieve_timesteps(
        self.scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
    self._num_timesteps = len(timesteps)

    def run_one_step_denoising(latents, step_index):
        latent_model_input = latents
        if image_latents is not None:
            latent_model_input = torch.cat([latents, image_latents], dim=1)

        t = timesteps[step_index]
        timestep = t.expand(latents.shape[0]).to(latents.dtype)

        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None
        # === 调用 transformer 模型 ===
        noise_pred = self.transformer(
            hidden_states=latent_model_input,
            timestep=timestep / 1000,
            guidance=guidance,
            pooled_projections=pooled_prompt_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_ids,
            joint_attention_kwargs=self.joint_attention_kwargs,
            return_dict=False,
        )[0]  # (B, latent_dim)
        if noise_pred.isnan().any():
            breakpoint()
            print("log_prob is nan")
        # === 裁剪多余维度（针对 concat 的情况）===
        noise_pred = noise_pred[:, : latents.shape[1]]
        noise_pred = noise_pred.to(prompt_embeds.dtype)
        # === 执行 scheduler 的一步更新（SDE）===
        latents_dtype = latents.dtype
        latents, log_prob, _, _ = sde_step_with_logprob(
            self.scheduler,
            noise_pred.float(),
            t.unsqueeze(0).repeat(latents.shape[0]),
            latents.float(),
            noise_level=noise_level,
        )

        if latents.dtype != latents_dtype:
            latents = latents.to(latents_dtype)

        return latents, log_prob

    global node_id_counter, G
    G = nx.DiGraph()
    node_id_counter = 0

    def add_node_to_graph(latent_tensor, step, parent_id=None):
        global node_id_counter
        node_id = node_id_counter
        node_id_counter += 1
        label = f"step={step}"
        G.add_node(node_id, label=label)
        if parent_id is not None:
            G.add_edge(parent_id, node_id)
        return node_id

    def compute_entropy(latent):
        return latent.var().item()

    if branch_config:
        step_nodes = {i: [] for i in branch_config.keys()}
        all_latents_tree = []
        all_node_ids_tree = []
        all_log_probs_tree = []
        final_latents = []

        # === 主路径推理 ===
        latents = latents.clone()
        parent_id = None

        latents_main_path = [latents.clone()]  # step=0，初始 latent
        logprobs_main_path = []
        node_ids_main_path = []

        # 添加初始 latent 的节点
        node_id = add_node_to_graph(latents, 0, parent_id)
        node_ids_main_path.append(node_id)
        if 0 in step_nodes:
            step_nodes[0].append((latents.clone(), parent_id))
        parent_id = node_id

        for i in range(num_inference_steps):  # i = 0 ~ N-1
            latents, logprob = run_one_step_denoising(latents, i)
            latents_main_path.append(latents.clone())
            logprobs_main_path.append(logprob)

            node_id = add_node_to_graph(latents, i + 1, parent_id)  # step=i+1
            node_ids_main_path.append(node_id)
            if (i + 1) in step_nodes:
                step_nodes[i + 1].append((latents.clone(), parent_id))
            parent_id = node_id

        # final_latent = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        # final_latent = final_latent.to(dtype=self.vae.dtype)
        # if final_latent.dim() == 3:
        #     final_latent = final_latent.unsqueeze(0)
        final_latents.append(latents)

        all_latents_tree.append(latents_main_path)
        all_node_ids_tree.append(node_ids_main_path)
        all_log_probs_tree.append(logprobs_main_path)

        # === 分支路径推理 ===
        with self.progress_bar(total=sum(branch_config.values())) as progress_bar:
            for step, num_to_select in branch_config.items():
                candidates = step_nodes[step]
                if not candidates:
                    continue

                scored = [(compute_entropy(lat), lat.clone(), pid) for lat, pid in candidates]
                scored.sort(reverse=True, key=lambda x: x[0])
                top_k = scored[:num_to_select]

                for _, latents_start, parent_id in top_k:
                    latents = latents_start.clone()
                    current_parent = parent_id

                    # 拷贝前缀
                    latents_path = [x.clone() for x in latents_main_path[:step + 1]]  # step 0 ~ step
                    logprobs_path = logprobs_main_path[:step].copy()    # step 0 ~ step-1
                    node_ids_path = node_ids_main_path[:step + 1].copy()

                    # 从 step+1 开始 denoising（第一步单独写）
                    i = step + 1
                    latents, logprob = run_one_step_denoising(latents, i)
                    current_id = add_node_to_graph(latents, i, current_parent)
                    if i in step_nodes:
                        step_nodes[i].append((latents.clone(), current_parent))
                    current_parent = current_id

                    latents_path.append(latents.clone())
                    logprobs_path.append(logprob)
                    node_ids_path.append(current_id)

                    # 后续 step+2 ~ N-1
                    for i in range(step + 2, num_inference_steps + 1):
                        latents, logprob = run_one_step_denoising(latents, i - 1)
                        current_id = add_node_to_graph(latents, i, current_parent)
                        if i in step_nodes:
                            step_nodes[i].append((latents.clone(), current_parent))
                        current_parent = current_id

                        latents_path.append(latents.clone())
                        logprobs_path.append(logprob)
                        node_ids_path.append(current_id)

                    # final_latent = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
                    # final_latent = final_latent.to(dtype=self.vae.dtype)
                    # if final_latent.dim() == 3:
                    #     final_latent = final_latent.unsqueeze(0)
                    final_latents.append(latents)

                    all_latents_tree.append(latents_path)
                    all_node_ids_tree.append(node_ids_path)
                    all_log_probs_tree.append(logprobs_path)
                    progress_bar.update(1)

        final_latents = torch.cat(final_latents, dim=0)  # shape: (B, C, H, W)
        final_latents = self._unpack_latents(final_latents, height, width, self.vae_scale_factor)
        final_latents = (final_latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        final_latents = final_latents.to(dtype=self.vae.dtype)
        image = self.vae.decode(final_latents, return_dict=False)[0]
        all_images = self.image_processor.postprocess(image, output_type=output_type)
        self.maybe_free_model_hooks()

        #print('run_one_step_denoising_counter: ', run_one_step_denoising_counter)
        return (
            all_images,
            all_latents_tree,
            all_log_probs_tree,
            all_node_ids_tree,
            G
        )
        
    else:
        # 6. Prepare image embeddings
        all_latents = [latents]
        all_log_probs = []
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None
        # 7. Denoising loop
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue
                self._current_timestep = t
                latent_model_input = latents
                if image_latents is not None:
                    latent_model_input = torch.cat([latents, image_latents], dim=1)
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                noise_pred = self.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_ids,
                    joint_attention_kwargs=self.joint_attention_kwargs,
                    return_dict=False,
                )[0]
                if noise_pred.isnan().any():
                    breakpoint()
                    print("log_prob is nan")
                noise_pred = noise_pred[:, : latents.size(1)]

                noise_pred = noise_pred.to(prompt_embeds.dtype)
                latents_dtype = latents.dtype

                latents, log_prob, prev_latents_mean, std_dev_t = sde_step_with_logprob(
                    self.scheduler, 
                    noise_pred.float(), 
                    t.unsqueeze(0).repeat(latents.shape[0]), 
                    latents.float(),
                    noise_level=noise_level,
                )
                
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)
                all_latents.append(latents)
                all_log_probs.append(log_prob)
                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        latents = latents.to(dtype=self.vae.dtype)
        decoded = self.vae.decode(latents, return_dict=False)[0]  # torch.Tensor, shape [B, 3, H, W]

        if return_pt:
            pt_image = self.image_processor.postprocess(decoded, output_type='pt')
            image = self.image_processor.postprocess(decoded, output_type=output_type)
            return image, all_latents, latent_ids, text_ids, all_log_probs, image_latents, pt_image
        else:
            image = self.image_processor.postprocess(decoded, output_type=output_type)
            return image, all_latents, latent_ids, text_ids, all_log_probs, image_latents

