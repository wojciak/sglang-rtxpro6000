"""Config-time override declarations for qwen3_5.

Architectures: InternS2MobiusForConditionalGeneration, InternS2PreviewForConditionalGeneration, Qwen3NextForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration, Qwen4ExpForConditionalGeneration.
"""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    get_default_attn_backend,
    mamba_extra_buffer_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)


@_register_for(
    "Qwen3NextForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "InternS2PreviewForConditionalGeneration",
    "InternS2MobiusForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
)
def _qwen3_5_hybrid_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if not get_platform().is_sm100 or cfg.attention_backend is not None:
        return {}
    sm100_default_attn_backend = "triton"
    # trtllm_mha requires speculative_eagle_topk == 1 and page_size > 1.
    # get_default_attn_backend handles the eagle_topk check.
    # There is only one case where page_size=1 is required,
    # which is when radix cache is enabled and both extra_buffer
    # and spec decoding are disabled.
    default_attn_backend = get_default_attn_backend(
        server_args,
        use_mla_backend=use_mla_backend(server_args),
        model_config=model_config_of(server_args),
    )
    # The mamba radix-cache pass runs before this dispatch: read the
    # declared strategy through the view (the legacy branch observed the
    # already-written field here).
    if default_attn_backend == "trtllm_mha" and not (
        not mamba_extra_buffer_of(resolved_view(server_args))
        and not cfg.disable_radix_cache
        and cfg.speculative_algorithm is None
    ):
        sm100_default_attn_backend = "trtllm_mha"
    return {
        "attention_backend": sm100_default_attn_backend,
        "page_size": 64 if sm100_default_attn_backend == "trtllm_mha" else 1,
    }


@_register_for("Qwen4ExpForConditionalGeneration")
def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
    """Qwen4-Exp keeps the MoE config under ``text_config``; every layer is
    sparse, so a dense-MLP TP size of 1 only stalls the DP MoE path.

    Compressed QSA additionally pins page_size=64 (overriding the hybrid
    family's triton default of 1, last-writer-wins): its compressed cache is
    addressed as ``full_slot // compress_ratio`` (the DSV4 scheme), which
    requires page-aligned full-KV allocation with the page a multiple of the
    compress ratio, and page-granular prefix sharing so shared pages share
    their compressed slots. MambaRadixCache supports page_size > 1 only with
    the mamba extra-buffer strategy, so fall back to the family default when
    neither that nor --disable-radix-cache holds (the QSA pool then fails
    fast at boot).
    """
    overrides: Dict[str, Any] = {}
    if server_args.ple_offload_embedding is None:
        import torch

        overrides["ple_offload_embedding"] = (
            is_cuda() and model_config_of(server_args).dtype == torch.bfloat16
        )

    text_config = getattr(hf_config, "text_config", hf_config)
    if (
        getattr(text_config, "num_experts", None) is not None
        and server_args.moe_dense_tp_size == 1
    ):
        overrides["moe_dense_tp_size"] = None

    from sglang.srt.layers.attention.qsa.config import (
        QSA_VARIANT_COMPRESSED,
        parse_qsa_profile,
    )

    profile = parse_qsa_profile(hf_config)
    if profile is not None and profile.variant == QSA_VARIANT_COMPRESSED:
        # Unconditional, like DeepSeek-V4's page-256 declaration: compressed
        # addressing is full_slot // ratio and requires page-aligned
        # allocation on every backend. Do not gate this on
        # mamba_radix_cache_strategy — that field resolves in a later pass
        # (mid-resolution it still holds the unresolved default, which made
        # this declaration silently skip on non-SM100 boxes); if the finally
        # resolved strategy cannot support page > 1, MambaRadixCache's own
        # boot assertion reports it.
        overrides["page_size"] = 64
        logger.info(
            "Setting page size to 64 for compressed QSA "
            "(full//ratio compressed addressing)."
        )
    return overrides
