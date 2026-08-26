"""Offload-compatibility validation hook (Pennyroyal).

Rejects combinations of the Qwen4 PLE pinned-embedding offload with generic
layer offload: the latter would stage the pinned PLE embedding back to the
device. Runs early (explicit-input clash, before downloads) and late (after
override resolution may have enabled the flag).
"""

from sglang.srt.arg_groups.overrides import resolving_view


def handle_offload_compatibility(server_args) -> None:
    cfg = resolving_view(server_args)
    if cfg.ple_offload_embedding and (
        cfg.cpu_offload_gb > 0 or cfg.offload_group_size > 0
    ):
        raise ValueError(
            "--ple-offload-embedding cannot be combined with "
            "--cpu-offload-gb or --offload-group-size: generic layer offload "
            "would stage the pinned PLE embedding back to the device."
        )
