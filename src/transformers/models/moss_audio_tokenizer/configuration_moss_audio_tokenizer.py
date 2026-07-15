# Copyright 2026 OpenMOSS and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MossAudioTokenizer model configuration."""

import math
from dataclasses import field
from typing import Any

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...utils import auto_docstring


@auto_docstring(checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer")
@strict
class MossAudioTokenizerQuantizerConfig(PreTrainedConfig):
    r"""
    input_hidden_size (`int`, *optional*, defaults to 768):
        Input hidden size of the quantizer projection.
    hidden_size (`int`, *optional*, defaults to 512):
        Hidden size used inside the residual quantizer.
    output_hidden_size (`int`, *optional*, defaults to 768):
        Output hidden size of the quantizer projection.
    n_codebooks (`int`, *optional*, defaults to 32):
        Number of residual quantizers.
    codebook_size (`int`, *optional*, defaults to 1024):
        Number of entries in each codebook.
    codebook_dim (`int`, *optional*, defaults to 8):
        Dimensionality of each codebook entry.
    """

    model_type = "moss-audio-tokenizer-quantizer"
    base_config_key = "quantizer_config"

    input_hidden_size: int = 768
    hidden_size: int = 512
    output_hidden_size: int = 768
    n_codebooks: int = 32
    codebook_size: int = 1024
    codebook_dim: int = 8


@auto_docstring(checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer")
@strict
class MossAudioTokenizerConfig(PreTrainedConfig):
    r"""
    sampling_rate (`int`, *optional*, defaults to 24000):
        Sampling rate of the tokenizer.
    sliding_window_duration (`float`, *optional*, defaults to 10.0):
        Sliding-window attention duration in seconds.
    downsampling_ratios (`List[int]`, *optional*, defaults to `[240, 2, 2, 2]`):
        Downsampling ratios for each encoder stage.
    transformer_first (`bool`, *optional*, defaults to `False`):
        Whether transformer stages are ordered before downsampling stages.
    input_hidden_sizes (`List[int]`, *optional*):
        Input hidden sizes for transformer stages.
    output_hidden_sizes (`List[int]`, *optional*):
        Output hidden sizes for transformer stages.
    hidden_sizes (`List[int]`, *optional*):
        Hidden sizes for transformer stages.
    num_attention_heads (`List[int]`, *optional*):
        Number of attention heads for transformer stages.
    max_position_embeddings (`int`, *optional*, defaults to 2048):
        Maximum sequence length used to cache rotary position embeddings.
    num_hidden_layers (`List[int]`, *optional*):
        Number of layers for transformer stages.
    intermediate_sizes (`List[int]`, *optional*):
        Feed-forward dimensions for transformer stages.
    layer_scale_init_value (`float`, *optional*, defaults to 0.01):
        Layer scale initialization for transformer stages.
    rope_parameters (`dict`, *optional*):
        Dictionary containing the RoPE parameters used in the attention layers.
    quantizer_config (`dict` or `MossAudioTokenizerQuantizerConfig`, *optional*):
        Residual LFQ quantizer configuration.
    """

    model_type = "moss-audio-tokenizer"
    sub_configs = {"quantizer_config": MossAudioTokenizerQuantizerConfig}

    sampling_rate: int = 24000
    sliding_window_duration: int | float = 10.0
    downsampling_ratios: list[int] | tuple[int, ...] = (240, 2, 2, 2)
    transformer_first: bool = False
    input_hidden_sizes: list[int] | tuple[int, ...] = (240, 768, 768, 1280)
    output_hidden_sizes: list[int] | tuple[int, ...] = (384, 384, 640, 768)
    hidden_sizes: list[int] | tuple[int, ...] = (768, 768, 768, 1280)
    num_attention_heads: list[int] | tuple[int, ...] = (12, 12, 12, 20)
    max_position_embeddings: int = 2048
    num_hidden_layers: list[int] | tuple[int, ...] = (12, 12, 12, 32)
    intermediate_sizes: list[int] | tuple[int, ...] = (3072, 3072, 3072, 5120)
    layer_scale_init_value: float = 0.01
    rope_parameters: RopeParameters | dict | None = None
    quantizer_config: dict[str, Any] | MossAudioTokenizerQuantizerConfig = field(
        default_factory=MossAudioTokenizerQuantizerConfig
    )

    def __post_init__(self, **kwargs):
        if isinstance(self.quantizer_config, dict):
            self.quantizer_config = MossAudioTokenizerQuantizerConfig(**self.quantizer_config)

        super().__post_init__(**kwargs)

    @property
    def hop_length(self):
        return int(math.prod(self.downsampling_ratios))


__all__ = [
    "MossAudioTokenizerConfig",
    "MossAudioTokenizerQuantizerConfig",
]
