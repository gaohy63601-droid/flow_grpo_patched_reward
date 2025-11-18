# Copied from https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/stable_diffusion_3/pipeline_stable_diffusion_3.py
# with the following modifications:
# - It uses the patched version of `sde_step_with_logprob` from `sd3_sde_with_logprob.py`.
# - It returns all the intermediate latents of the denoising process as well as the log probs of each denoising step.
from typing import Any, Dict, List, Optional, Union
import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from .sd3_sde_with_logprob import sde_step_with_logprob
import networkx as nx
import hashlib
import random

node_id_counter = 0
def get_latent_id(latent_tensor,step):
    return f"{latent_tensor.data_ptr()}_{step}" if step is not None else str(latent_tensor.data_ptr())

run_one_step_denoising_counter = 0
@torch.no_grad()
def pipeline_with_logprob(
    self,
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    prompt_3: Optional[Union[str, List[str]]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 28,
    sigmas: Optional[List[float]] = None,
    guidance_scale: float = 7.0,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    negative_prompt_2: Optional[Union[str, List[str]]] = None,
    negative_prompt_3: Optional[Union[str, List[str]]] = None,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    clip_skip: Optional[int] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 256,
    skip_layer_guidance_scale: float = 2.8,
    noise_level: float = 0.7,
    branch_config = None
):
    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor

    # 1. Check inputs. Raise error if not correct
    self.check_inputs(
        prompt,
        prompt_2,
        prompt_3,
        height,
        width,
        negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2,
        negative_prompt_3=negative_prompt_3,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        max_sequence_length=max_sequence_length,
    )

    self._guidance_scale = guidance_scale
    self._skip_layer_guidance_scale = skip_layer_guidance_scale
    self._clip_skip = clip_skip
    self._joint_attention_kwargs = joint_attention_kwargs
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
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
    ) = self.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        prompt_3=prompt_3,
        negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2,
        negative_prompt_3=negative_prompt_3,
        do_classifier_free_guidance=self.do_classifier_free_guidance,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        device=device,
        clip_skip=self.clip_skip,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=max_sequence_length,
        lora_scale=lora_scale,
    )
    if self.do_classifier_free_guidance:
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
        pooled_prompt_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)

    # 4. Prepare latent variables
    num_channels_latents = self.transformer.config.in_channels
    latents = self.prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
    )

    # 5. Prepare timesteps
    scheduler_kwargs = {}
    timesteps, num_inference_steps = retrieve_timesteps(
        self.scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        **scheduler_kwargs,
    )
    num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
    self._num_timesteps = len(timesteps)
        
    def run_one_step_denoising(latents, step_index):
        global run_one_step_denoising_counter
        run_one_step_denoising_counter += 1

        t = timesteps[step_index]
        if self.interrupt:
            return latents, latents, 0.0  # 跳过时返回原样

        latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
        timestep = t.expand(latent_model_input.shape[0])

        noise_pred = self.transformer(
            hidden_states=latent_model_input,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            joint_attention_kwargs=self.joint_attention_kwargs,
            return_dict=False,
        )[0]
        noise_pred = noise_pred.to(prompt_embeds.dtype)

        if self.do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

        latents_dtype = latents.dtype
        latents_next, log_prob, _, _ = sde_step_with_logprob(
            self.scheduler, noise_pred.float(), t.unsqueeze(0), latents.float(), noise_level=noise_level
        )
        if latents_next.dtype != latents_dtype:
            latents_next = latents_next.to(latents_dtype)

        return latents_next, log_prob
    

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

    # def compute_entropy(latent):
    #     return latent.var().item()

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

        final_latent = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        final_latent = final_latent.to(dtype=self.vae.dtype)
        final_latents.append(final_latent)

        all_latents_tree.append(latents_main_path)
        all_node_ids_tree.append(node_ids_main_path)
        all_log_probs_tree.append(logprobs_main_path)

        # === 分支路径推理 ===
        with self.progress_bar(total=sum(branch_config.values())) as progress_bar:
            for step, num_to_select in branch_config.items():
                candidates = step_nodes[step]
                if not candidates:
                    continue

                selected_candidates = random.sample(candidates, num_to_select)

                for latents_start, parent_id in selected_candidates:
                    latents = latents_start.clone()
                    current_parent = parent_id

                    # 拷贝前缀
                    latents_path = latents_main_path[:step + 1]  # step 0 ~ step
                    logprobs_path = logprobs_main_path[:step]    # step 0 ~ step-1
                    node_ids_path = node_ids_main_path[:step + 1]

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

                    final_latent = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
                    final_latent = final_latent.to(dtype=self.vae.dtype)
                    final_latents.append(final_latent)

                    all_latents_tree.append(latents_path)
                    all_node_ids_tree.append(node_ids_path)
                    all_log_probs_tree.append(logprobs_path)
                    progress_bar.update(1)

        final_latents = torch.cat(final_latents, dim=0)  # shape: (B, C, H, W)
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

        # 7. Denoising loop
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                # expand the latents if we are doing classifier free guidance
                latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latent_model_input.shape[0])
                noise_pred = self.transformer(
                    hidden_states=latent_model_input,
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled_prompt_embeds,
                    joint_attention_kwargs=self.joint_attention_kwargs,
                    return_dict=False,
                )[0]
                noise_pred = noise_pred.to(prompt_embeds.dtype)
                # perform guidance
                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
                    
                latents_dtype = latents.dtype

                latents, log_prob, prev_latents_mean, std_dev_t = sde_step_with_logprob(
                    self.scheduler, 
                    noise_pred.float(), 
                    t.unsqueeze(0), 
                    latents.float(),
                    noise_level=noise_level,
                )
                
                all_latents.append(latents)
                all_log_probs.append(log_prob)
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)
                
                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

        latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
        latents = latents.to(dtype=self.vae.dtype)
        image = self.vae.decode(latents, return_dict=False)[0]
        image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        return image, all_latents, all_log_probs
