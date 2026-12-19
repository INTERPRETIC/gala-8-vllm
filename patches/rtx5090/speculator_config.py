# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 DSpark speculator configuration patch for vLLM v0.35.0 (SM120)."""

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig


class Inkling2DSparkSpeculatorConfig(DSparkSpeculatorConfig):
    speculator_class = "vllm.models.inkling2.speculator.Inkling2DSparkSpeculator"

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        text_cfg = spec.target_model_config.hf_config.get_text_config()
        has_compressed_kv = bool(getattr(text_cfg, "latent_dims", None))
        if has_compressed_kv:
            if spec.kv_cache_dtype is not None and spec.kv_cache_dtype not in (
                "auto",
                "bfloat16",
                "fp8",
                "fp8_e4m3",
            ):
                raise ValueError(
                    "Inkling2 DSpark draft KV supports auto/bfloat16/fp8/fp8_e4m3"
                )
            return

        if spec.kv_cache_dtype is None:
            spec.kv_cache_dtype = "auto"
        elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
            raise ValueError("Inkling2 DSpark requires BF16 draft KV")
