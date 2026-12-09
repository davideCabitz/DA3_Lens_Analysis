"""Shared pieces of the trained zoom enhancements (#7 zoom_residual, #8 ray_lora): synthetic wide + zoom training
groups with a token-matched virtual-zoom control (`pairs`), and the Kaggle 2x T4 runtime: DDP or single process,
wall-clock checkpoints, a clean stop before the session limit (`runtime`)."""

from .pairs import PairConfig, ZoomPairSampler, crop_K, fit14, make_group, render_box, scale_K, split_scenes, zoom_box
from .runtime import Clock, Dist, all_mean, any_flag, dist_cleanup, dist_setup, load_state, save_state, unwrap

__all__ = ["Clock", "Dist", "PairConfig", "ZoomPairSampler", "all_mean", "any_flag", "crop_K", "dist_cleanup",
           "dist_setup", "fit14", "load_state", "make_group", "render_box", "save_state", "scale_K", "split_scenes",
           "unwrap", "zoom_box"]
