# Copied from https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux/pipeline_flux_kontext.py

from typing import Any, Dict, List, Optional, Tuple, Union, Callable
import torch
import numpy as np
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.utils import logging
from .sd3_sde_with_logprob import sde_step_with_logprob
import einops
import random
import cv2
logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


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

def prepare_img_ids_new_single_patch(
        batch_size: int,
        packed_latent_height_layout: int,
        packed_latent_width_layout: int,
        packed_latent_height_img: int,
        packed_latent_width_img: int,
        position_list: list,     # 单个 patch 的全 src/dst 块
):
    """
    处理单个 ref patch
    返回:
       img_ids_layout: [HW, 3]
    """

    # ===== base grid =====
    img_ids = torch.zeros(packed_latent_height_img, packed_latent_width_img, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(packed_latent_height_img)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(packed_latent_width_img)[None, :]
    img_ids_np = img_ids.numpy().copy()

    # ===== base layout =====
    layout_width = packed_latent_width_layout
    layout_height = packed_latent_height_layout
    img_ids_layout = torch.zeros(layout_height, layout_width, 3)
    img_ids_np_layout = img_ids_layout.numpy()

    # ===== pad to width=80 =====
    target_width_ = 80
    pad_width = target_width_ - packed_latent_width_img
    if pad_width > 0:
        img_ids_np = np.pad(img_ids_np, ((0, 0), (0, pad_width), (0, 0)), mode='constant')

    # ===== 对这个 patch 的每个 block 做 TPS warp =====
    for src_pts_list, dst_pts_2_list in position_list:

        src_pts = np.array(src_pts_list, dtype=np.float32)
        dst_top_left = np.array(dst_pts_2_list[0], dtype=np.float32)
        dst_bottom_right = np.array(dst_pts_2_list[1], dtype=np.float32)

        # latent 空间缩放
        src_pts = src_pts // 16
        dst_top_left //= 16
        dst_bottom_right //= 16

        # rect
        dst_pts_2 = np.array([
            dst_top_left,
            [dst_bottom_right[0], dst_top_left[1]],
            dst_bottom_right,
            [dst_top_left[0], dst_bottom_right[1]],
        ], dtype=np.float32)

        # TPS warp
        tps = cv2.createThinPlateSplineShapeTransformer()
        matches = [cv2.DMatch(i, i, 0) for i in range(4)]
        tps.estimateTransformation(dst_pts_2.reshape(1, -1, 2),
                                   src_pts.reshape(1, -1, 2),
                                   matches)
        warped_img = tps.warpImage(img_ids_np)

        # paste into layout
        x_min, y_min = map(int, dst_top_left)
        x_max, y_max = map(int, dst_bottom_right)

        warped_crop = warped_img[y_min:y_max + 1, x_min:x_max + 1]
        tgt_crop = img_ids_np_layout[y_min:y_max + 1, x_min:x_max + 1]

        # 尺寸不一致裁剪
        if warped_crop.shape != tgt_crop.shape:
            warped_crop = warped_crop[:tgt_crop.shape[0], :tgt_crop.shape[1], :]

        img_ids_np_layout[y_min:y_max + 1, x_min:x_max + 1] = warped_crop

    # ===== reshape to [1, HW, 3] =====
    img_ids_final = torch.from_numpy(img_ids_np_layout).float()
    img_ids_final = img_ids_final.reshape(1, -1, 3)

    return img_ids_final[0]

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

def prepare_img_ids_new(batch_size: int, packed_latent_height_layout: int, packed_latent_width_layout: int,packed_latent_height_img:int, packed_latent_width_img:int,position_lists: list):
    all_img_ids_layout = []
    for position_list in [position_lists]: #bs=1
        img_ids = torch.zeros(packed_latent_height_img, packed_latent_width_img, 3)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(packed_latent_height_img)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(packed_latent_width_img)[None, :]

        ctrl_ids = img_ids.clone()
        ctrl_ids[..., 0] = 1

        img_ids_np = img_ids.numpy().copy()
        target_width_ = 80
        pad_width = target_width_ - packed_latent_width_img
        img_ids_np = np.pad(img_ids_np, ((0, 0), (0, pad_width), (0, 0)), mode='constant')
        layout_width = packed_latent_width_layout#256//16
        layout_height =  packed_latent_height_layout#3*64//16
        img_ids_layout = torch.zeros(layout_height, layout_width, 3)
        #img_ids_layout[..., 2] += packed_latent_width_img
        img_ids_np_layout = img_ids_layout.numpy()
        # print('position_list: ', position_list)
        for src_pts_list, dst_pts_2_list in position_list:
            src_pts = np.array(src_pts_list, dtype=np.float32)
            dst_top_left = np.array(dst_pts_2_list[0], dtype=np.float32)
            dst_bottom_right = np.array(dst_pts_2_list[1], dtype=np.float32)
            src_pts = src_pts // 16
            dst_top_left //= 16
            dst_bottom_right //= 16

            if len(src_pts)==8:
                width = dst_bottom_right[0] - dst_top_left[0]
                height = dst_bottom_right[1] - dst_top_left[1]
                dst_pts_2 = np.array([
                    [dst_top_left[0], dst_top_left[1]],
                    [dst_top_left[0] + width // 3, dst_top_left[1]],
                    [dst_top_left[0] + 2 * width // 3, dst_top_left[1]],
                    [dst_bottom_right[0], dst_top_left[1]],
                    [dst_bottom_right[0], dst_bottom_right[1]],
                    [dst_top_left[0] + 2 * width // 3, dst_bottom_right[1]],
                    [dst_top_left[0] + width // 3, dst_bottom_right[1]],
                    [dst_top_left[0], dst_bottom_right[1]],
                ], dtype=np.float32)
            else:
                dst_pts_2 = np.array([
                    dst_top_left,
                    [dst_bottom_right[0], dst_top_left[1]],
                    dst_bottom_right,
                    [dst_top_left[0], dst_bottom_right[1]]
                ], dtype=np.float32)

            # create TPS
            tps = cv2.createThinPlateSplineShapeTransformer()

            sourceshape = src_pts.reshape(1, -1, 2)
            targetshape = dst_pts_2.reshape(1, -1, 2)

            matches = [cv2.DMatch(i, i, 0) for i in range(len(src_pts))]

            tps.estimateTransformation(targetshape, sourceshape, matches)
            warped_img = tps.warpImage(img_ids_np)
            # M = cv2.getPerspectiveTransform(src_pts, dst_pts_2)
            # warped_img = cv2.warpPerspective(
            #     img_ids_np,
            #     M,
            #     (img_ids_np.shape[1], img_ids_np.shape[0]),
            #     flags=cv2.INTER_LINEAR,
            #     borderMode=cv2.BORDER_CONSTANT,
            #     borderValue=0
            # )
            x_min, y_min = map(int, dst_top_left)
            x_max, y_max = map(int, dst_bottom_right)

            warped_crop = warped_img[y_min:y_max+1, x_min:x_max+1]
            target_crop = img_ids_np_layout[y_min:y_max+1, x_min:x_max+1]

            # 如果 warp 出来的 patch 尺寸比目标大，就截掉多余边界
            if warped_crop.shape != target_crop.shape:
                warped_crop = warped_crop[:target_crop.shape[0], :target_crop.shape[1], :]
            img_ids_np_layout[y_min:y_max+1, x_min:x_max+1] = warped_crop

        img_ids_tensor = torch.from_numpy(img_ids_np_layout).float()
        all_img_ids_layout.append(img_ids_tensor)
    img_ids = einops.repeat(img_ids, "h w c -> b (h w) c", b=batch_size)
    img_ctrl_ids = einops.repeat(ctrl_ids, "h w c -> b (h w) c", b=batch_size)
    img_ids_batch = torch.stack(all_img_ids_layout, dim=0)
    img_ids_batch = img_ids_batch.view(batch_size, -1, 3)
    img_ids = torch.cat((img_ids, img_ctrl_ids, img_ids_batch), dim=1)
    img_ids = img_ids.squeeze(0)

    return img_ids



def prepare_latents(
    self,
    image: Optional[torch.Tensor],
    reference: Optional[torch.Tensor],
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
            f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
            f" size of {batch_size}. Make sure the batch size matches the length of the generators."
        )

    # VAE applies 8x compression on images but we must also account for packing which requires
    # latent height and width to be divisible by 2.
    height = 2 * (int(height) // (self.vae_scale_factor * 2))
    width = 2 * (int(width) // (self.vae_scale_factor * 2))
    shape = (batch_size, num_channels_latents, height, width)

    image_latents = reference_latents = image_ids = ref_ids = None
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
        
    if reference is not None:
        reference = reference.to(device=device, dtype=dtype)
        if reference.shape[1] != self.latent_channels:
            reference_latents = self._encode_vae_image(image=reference, generator=generator)
        else:
            reference_latents = reference
        if batch_size > reference_latents.shape[0] and batch_size % reference_latents.shape[0] == 0:
            # expand init_latents for batch_size
            additional_image_per_prompt = batch_size // reference_latents.shape[0]
            reference_latents = torch.cat([reference_latents] * additional_image_per_prompt, dim=0)
        elif batch_size > reference_latents.shape[0] and batch_size % reference_latents.shape[0] != 0:
            raise ValueError(
                f"Cannot duplicate `image` of batch size {reference_latents.shape[0]} to {batch_size} text prompts."
            )
        else:
            reference_latents = torch.cat([reference_latents], dim=0)

        reference_latent_height, reference_latent_width = reference_latents.shape[2:]
        reference_latents = self._pack_latents(
            reference_latents, batch_size, num_channels_latents, reference_latent_height, reference_latent_width
        )
        ref_ids = self._prepare_latent_image_ids(
            batch_size, reference_latent_height // 2, reference_latent_width // 2, device, dtype
        )
        # image ids are the same as latent ids with the first dimension set to 1 instead of 0
        ref_ids[..., 0] = 2
    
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
    ref_image: Optional[PipelineImageInput] = None,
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
    return_pt: bool = False,
    position_lists: List = None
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
    
    if ref_image is not None and not (isinstance(ref_image, torch.Tensor) and ref_image.size(1) == self.latent_channels):
        ref_image = self.image_processor.resize(ref_image, height, width)
        ref_image = self.image_processor.preprocess(ref_image, height, width)
    # 4. Prepare latent variables
    num_channels_latents = self.transformer.config.in_channels // 4


    latent_ids = prepare_img_ids_new(batch_size, 64, 64, 64, 64, position_lists=position_lists)
    latents, image_latents, reference_latents, _,_,_  = prepare_latents(
        self,
        image.float(),
        ref_image.float(),
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
        position_lists
    )

    latent_ids = latent_ids.to(device=latents.device, dtype=latents.dtype)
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
    image = self.vae.decode(latents, return_dict=False)[0]
    image_pt = self.image_processor.postprocess(image, output_type='pt')
    image = self.image_processor.postprocess(image, output_type=output_type)


    # Offload all models
    self.maybe_free_model_hooks()
    if return_pt:
        return image, all_latents, latent_ids, text_ids, all_log_probs, image_latents, image_pt
    else:
        return image, all_latents, latent_ids, text_ids, all_log_probs, image_latents   