# Copied from https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux/pipeline_flux_kontext.py

from typing import Any, Dict, List, Optional, Union, Callable,Tuple
from einops import rearrange
import torch
import numpy as np
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.utils import logging
from .sd3_sde_with_logprob import sde_step_with_logprob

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


def randn_tensor(
    shape: Union[Tuple, List],
    generator: Optional[Union[List["torch.Generator"], "torch.Generator"]] = None,
    device: Optional[Union[str, "torch.device"]] = None,
    dtype: Optional["torch.dtype"] = None,
    layout: Optional["torch.layout"] = None,
):
    """A helper function to create random tensors on the desired `device` with the desired `dtype`. When
    passing a list of generators, you can seed each batch size individually. If CPU generators are passed, the tensor
    is always created on the CPU.
    """
    # device on which tensor is created defaults to device
    if isinstance(device, str):
        device = torch.device(device)
    rand_device = device
    batch_size = shape[0]

    layout = layout or torch.strided
    device = device or torch.device("cpu")

    if generator is not None:
        gen_device_type = generator.device.type if not isinstance(generator, list) else generator[0].device.type
        if gen_device_type != device.type and gen_device_type == "cpu":
            rand_device = "cpu"
            if device != "mps":
                logger.info(
                    f"The passed generator was created on 'cpu' even though a tensor on {device} was expected."
                    f" Tensors will be created on 'cpu' and then moved to {device}. Note that one can probably"
                    f" slightly speed up this function by passing a generator that was created on the {device} device."
                )
        elif gen_device_type != device.type and gen_device_type == "cuda":
            raise ValueError(f"Cannot generate a {device} tensor from a generator of type {gen_device_type}.")

    # make sure generator list of length 1 is treated like a non-list
    if isinstance(generator, list) and len(generator) == 1:
        generator = generator[0]

    if isinstance(generator, list):
        shape = (1,) + shape[1:]
        latents = [
            torch.randn(shape, generator=generator[i], device=rand_device, dtype=dtype, layout=layout)
            for i in range(batch_size)
        ]
        latents = torch.cat(latents, dim=0).to(device)
    else:
        latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype, layout=layout).to(device)

    return latents


def prepare_latents(
    self,
    image: Optional[torch.Tensor],
    reference: Optional[List[List[torch.Tensor]]],
    batch_size: int,
    num_channels_latents: int,
    height: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.Tensor] = None,
):
    if isinstance(generator, list) and len(generator) != batch_size:
        raise ValueError(
            f"You have passed a list of generators of length {len(generator)}, "
            f"but requested an effective batch size of {batch_size}."
        )

    assert reference is not None and len(reference) == batch_size, \
        f"reference 应为 List[List[Tensor[C,H,W]]]，且长度为 batch_size={batch_size}"

    # ====== 计算 latent shape ======
    height = 2 * (int(height) // (self.vae_scale_factor * 2))
    width = 2 * (int(width) // (self.vae_scale_factor * 2))
    shape = (batch_size, num_channels_latents, height, width)

    image_latents = reference_latents = image_ids = ref_ids = None
    # ====== image latent 编码 ======
    if image is not None:
        image = image.to(device=device, dtype=dtype)
        if image.shape[1] != self.latent_channels:
            image_latents = self._encode_vae_image(image=image, generator=generator)
        else:
            image_latents = image
        if batch_size > image_latents.shape[0] and batch_size % image_latents.shape[0] == 0:
            # expand init_latents for batch_size
            additional_image_per_prompt = batch_size // image_latents.shape[0]
            image_latents = torch.cat([image_latents] * additional_image_per_prompt, dim=0)
        elif batch_size > image_latents.shape[0] and batch_size % image_latents.shape[0] != 0:
            raise ValueError(
                f"Cannot duplicate `image` of batch size {image_latents.shape[0]} to {batch_size} text prompts."
            )
        else:
            image_latents = torch.cat([image_latents], dim=0)

        image_latent_height, image_latent_width = image_latents.shape[2:]
        image_latents = self._pack_latents(
            image_latents, batch_size, num_channels_latents, image_latent_height, image_latent_width
        )
        image_ids = self._prepare_latent_image_ids(
            batch_size, image_latent_height // 2, image_latent_width // 2, device, dtype
        )
        # image ids are the same as latent ids with the first dimension set to 1 instead of 0
        image_ids[..., 0] = 1
    # ====== reference latent 拼接（不包含 image） ======
    concat_latents = []
    concat_ids = []

    for b in range(len(reference)):
        x_b = None
        id_b = None

        ref_list = reference[b] if reference is not None else []
        for i, ref in enumerate(ref_list):
            ref = ref.to(device=device, dtype=dtype)
            print('ref: ', ref.shape)
            # vae 编码
            if ref.shape[1] != self.latent_channels:
                ref_latent = self._encode_vae_image(image=ref, generator=generator)
            else:
                ref_latent = ref

            _, c, h, w = ref_latent.shape
            # flatten 成 token
            ref_token = rearrange(
                ref_latent,
                "b c (h ph) (w pw) -> (b h w) (c ph pw)",
                ph=2, pw=2
            )
            ref_id = self._prepare_latent_image_ids(1, h // 2, w // 2, device, dtype)
            ref_id[:, 0] = i + 2  # reference 编号从 2 开始

            if x_b is None:
                x_b = ref_token
                id_b = ref_id
            else:
                x_b = torch.cat([x_b, ref_token], dim=0)
                id_b = torch.cat([id_b, ref_id], dim=0)

        concat_latents.append(x_b)
        concat_ids.append(id_b)

    # ====== padding 对齐 ======
    max_len = max(x.shape[0] for x in concat_latents)
    padded_latents, padded_ids = [], []

    for x, ids in zip(concat_latents, concat_ids):
        pad_len = max_len - x.shape[0]
        if pad_len > 0:
            pad_x = torch.zeros((pad_len, x.shape[1]), dtype=dtype, device=device)
            pad_ids = torch.zeros((pad_len, 3), dtype=ids.dtype, device=device)
            x = torch.cat([x, pad_x], dim=0)
            ids = torch.cat([ids, pad_ids], dim=0)
        padded_latents.append(x)
        padded_ids.append(ids)

    reference_latents = torch.stack(padded_latents, dim=0)  # [B, max_len, dim]
    ref_ids = padded_ids[0] # [max_len, 3]

    latent_ids = self._prepare_latent_image_ids(batch_size, height // 2, width // 2, device, dtype)

    if latents is None:
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)
    else:
        latents = latents.to(device=device, dtype=dtype)

    return latents, image_latents, reference_latents, latent_ids, image_ids, ref_ids


@torch.no_grad()
def pipeline_with_logprob(
    self,
    image: Optional[PipelineImageInput] = None,
    reference: Optional[PipelineImageInput] = None,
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
    return_pt=False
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
    # print("scheduler type:", type(self.scheduler))
    # 3. Preprocess image
    if image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
        image = self.image_processor.resize(image, height, width)
        image = self.image_processor.preprocess(image, height, width)
    reference_list_processed = []

    for i, ref_group in enumerate(reference):  # 外层循环，遍历 batch 中每一组 reference（List[Image]）
        processed_group = []
        for j, ref in enumerate(ref_group):   # 内层循环，处理每一个 patch 图像
            if ref is not None and not (isinstance(ref, torch.Tensor) and ref.size(1) == self.latent_channels):
                original_width, original_height = ref.size

                multiple_of = self.vae_scale_factor * 2
                # ref_width = original_width // multiple_of * multiple_of
                # ref_height = original_height // multiple_of * multiple_of
                ref_width = int(round(original_width / multiple_of) * multiple_of)
                ref_height = int(round(original_height / multiple_of) * multiple_of)

                if ref_height != original_height or ref_width != original_width:
                    logger.warning(
                        f"[ref-{i}-{j}] Generation height and width adjusted from "
                        f"({original_width}, {original_height}) to ({ref_width}, {ref_height})"
                    )

                ref = self.image_processor.resize(ref, ref_height, ref_width)
                ref = self.image_processor.preprocess(ref, ref_height, ref_width)
            processed_group.append(ref)
        reference_list_processed.append(processed_group)
    # 4. Prepare latent variables
    num_channels_latents = self.transformer.config.in_channels // 4
    #print('generator: ', generator)
    latents, image_latents, reference_latents, latent_ids, image_ids, ref_ids = prepare_latents(
        self,
        image.float(),
        reference_list_processed,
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
    if ref_ids is not None:
        latent_ids = torch.cat([latent_ids, ref_ids], dim=0)
    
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

    # handle guidance
    if self.transformer.config.guidance_embeds:
        guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
        guidance = guidance.expand(latents.shape[0])
    else:
        guidance = None
    
    # 6. Prepare image embeddings
    all_latents = [latents]
    all_log_probs = []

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
            if reference_latents is not None:
                latent_model_input = torch.cat([latent_model_input, reference_latents], dim=1)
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

