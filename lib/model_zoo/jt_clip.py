import os
from typing import List, Optional, Union

import jittor as jt

from lib.model_zoo.common.jt_get_model import register


def _torch_device_from_jittor() -> str:
    try:
        import torch
    except Exception:
        return "cpu"

    if jt.flags.use_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_torch_device(torch_device: Optional[str]) -> str:
    """Resolve torch device for HF models.

    Priority:
    1) explicit ctor arg `torch_device`
    2) env var `VD_TORCH_DEVICE`
    3) follow jittor cuda flag
    """
    requested = torch_device or os.environ.get("VD_TORCH_DEVICE")
    if requested is None:
        return _torch_device_from_jittor()
    requested = str(requested).lower()
    if requested not in ("cpu", "cuda"):
        return _torch_device_from_jittor()

    if requested == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
        except Exception:
            return "cpu"
    return requested


def _infer_local_files_only(local_files_only: Optional[bool]) -> bool:
    if local_files_only is not None:
        return bool(local_files_only)
    # HuggingFace standard offline toggles
    if os.environ.get("HF_HUB_OFFLINE") in ("1", "true", "True"):
        return True
    if os.environ.get("TRANSFORMERS_OFFLINE") in ("1", "true", "True"):
        return True
    return False


def _jt_from_torch(x):
    """Convert torch.Tensor -> jt.Var (preserving dtype as much as practical)."""
    if isinstance(x, jt.Var):
        return x
    import numpy as np
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    arr = x.numpy() if not isinstance(x, np.ndarray) else x
    # jittor defaults to float32 for numpy inputs; preserve fp16/fp32 explicitly.
    if isinstance(arr, np.ndarray) and arr.dtype == np.float16:
        v = jt.array(arr, dtype=jt.float16)
    elif isinstance(arr, np.ndarray) and arr.dtype == np.float32:
        v = jt.array(arr, dtype=jt.float32)
    else:
        v = jt.array(arr)
    if jt.flags.use_cuda:
        v = v.cuda()
    return v


class AbstractEncoder(object):
    def encode(self, *args, **kwargs):
        raise NotImplementedError


@register('clip_text_context_encoder')
class CLIPTextContextEncoder(AbstractEncoder):
    """Text context encoder.

    Implementation note:
    - Uses HuggingFace transformers (torch) for CLIP.
    - Returns jt.Var so downstream Jittor diffusion can consume it.
    """

    def __init__(
        self,
        version: str = "openai/clip-vit-large-patch14",
        max_length: int = 77,
        fp16: bool = False,
        local_files_only: Optional[bool] = None,
        torch_device: Optional[str] = None,
    ):
        import torch
        from transformers import CLIPTokenizer, CLIPModel

        self.version = version
        self.max_length = int(max_length)
        self.fp16 = bool(fp16)
        self.local_files_only = _infer_local_files_only(local_files_only)

        self._torch_device = _resolve_torch_device(torch_device)

        # Respect HF cache if user set it.
        self.tokenizer = CLIPTokenizer.from_pretrained(version, local_files_only=self.local_files_only)
        self.model = CLIPModel.from_pretrained(version, local_files_only=self.local_files_only)
        self.model.eval()
        self.model.to(self._torch_device)

        # Ensure no grad.
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, text: Union[str, List[str]]):
        import torch

        if isinstance(text, str):
            text = [text]

        batch_encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_length=True,
            return_overflowing_tokens=False,
            padding="max_length",
            return_tensors="pt",
        )
        tokens = batch_encoding["input_ids"].to(self._torch_device)

        with torch.no_grad():
            outputs = self.model.text_model(input_ids=tokens)
            z = self.model.text_projection(outputs.last_hidden_state)
            z_pooled = self.model.text_projection(outputs.pooler_output)
            # normalize like original repo
            z = z / torch.norm(z_pooled.unsqueeze(1), dim=-1, keepdim=True)
            if self.fp16:
                z = z.half()

        return _jt_from_torch(z)


@register('clip_image_context_encoder')
class CLIPImageContextEncoder(AbstractEncoder):
    """Image context encoder.

    For Text-to-Image you mainly need CLIPTextContextEncoder.
    This is provided for completeness and future Image-Variation.
    """

    def __init__(
        self,
        version: str = "openai/clip-vit-large-patch14",
        fp16: bool = False,
        local_files_only: Optional[bool] = None,
        torch_device: Optional[str] = None,
    ):
        import torch
        from transformers import CLIPProcessor, CLIPModel

        self.version = version
        self.fp16 = bool(fp16)
        self.local_files_only = _infer_local_files_only(local_files_only)
        self._torch_device = _resolve_torch_device(torch_device)

        self.processor = CLIPProcessor.from_pretrained(version, local_files_only=self.local_files_only)
        self.model = CLIPModel.from_pretrained(version, local_files_only=self.local_files_only)
        self.model.eval()
        self.model.to(self._torch_device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, images, masks: Optional[object] = None):
        # masks path is not implemented in jt adapter yet.
        if masks is not None:
            raise NotImplementedError("jt_clip: masks support not implemented yet")

        import torch
        inputs = self.processor(images=images, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self._torch_device)
        if self.fp16:
            pixels = pixels.half()

        with torch.no_grad():
            outputs = self.model.vision_model(pixel_values=pixels)
            z = outputs.last_hidden_state
            z = self.model.vision_model.post_layernorm(z)
            z = self.model.visual_projection(z)
            z_pooled = z[:, 0:1]
            z = z / torch.norm(z_pooled, dim=-1, keepdim=True)

        return _jt_from_torch(z)
