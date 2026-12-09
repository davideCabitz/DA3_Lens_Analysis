"""Enhancement #8, ray_lora (docs/RAY_LORA.md): the released DA3 with a switchable LoRA (rank 16) on the L_g blocks
and the Dual-DPT's 1x1 convolutions, and a zero-initialised ray-angle embedding from known intrinsics added at the
first L_g block; trained on mixed-scale synthetic groups (wide views + a zoomed view of one of them, one image size).
Off (or untrained) = the released model bit-identically; the virtual-zoom control trains the same adapter on zoom
views rendered from the wide image. Gate RL0 compares real vs virtual vs the wide reference on held-out synthetic
scenes, after a zero-training check C0 (the true FOV and poses through DA3's own camera encoder E_c).
"""

from .attach import (RayLoraConfig, attach, enabled, is_attached, load_adapter, load_trainable, released,
                     save_adapter, set_rays, trainable, trainable_state)
from .layers import LoRAConv1x1, RayEmbed
from .spec import ARMS, PROTOCOL_INPUT, RayLoraSpec

__all__ = ["ARMS", "LoRAConv1x1", "PROTOCOL_INPUT", "RayEmbed", "RayLoraConfig", "RayLoraSpec", "attach", "enabled",
           "is_attached", "load_adapter", "load_trainable", "released", "save_adapter", "set_rays", "trainable",
           "trainable_state"]
