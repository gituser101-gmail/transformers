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

from typing import Any

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer")
@strict
class MossAudioTokenizerBackboneConfig(PreTrainedConfig):
    r"""
    transformer_first (`bool`, *optional*, defaults to `False`):
        Whether transformer stages are ordered before sampling-ratio stages.
    input_hidden_sizes (`List[int]`, *optional*):
        Input hidden sizes for transformer stages.
    output_hidden_sizes (`List[int]`, *optional*):
        Output hidden sizes for transformer stages.
    hidden_sizes (`List[int]`, *optional*):
        Hidden dimensions for transformer stages.
    num_attention_heads (`List[int]`, *optional*):
        Number of attention heads for transformer stages.
    num_hidden_layers (`List[int]`, *optional*):
        Number of layers for transformer stages.
    intermediate_sizes (`List[int]`, *optional*):
        Feed-forward dimensions for transformer stages.
    layer_scale_init_value (`float`, *optional*, defaults to 0.01):
        Layer scale initialization for transformer stages.
    """

    model_type = "moss-audio-tokenizer-backbone"

    transformer_first: bool = False
    input_hidden_sizes: list[int] | tuple[int, ...] = ()
    output_hidden_sizes: list[int] | tuple[int, ...] = ()
    hidden_sizes: list[int] | tuple[int, ...] = ()
    num_attention_heads: list[int] | tuple[int, ...] = ()
    num_hidden_layers: list[int] | tuple[int, ...] = ()
    intermediate_sizes: list[int] | tuple[int, ...] = ()
    layer_scale_init_value: float = 0.01

    def __post_init__(self, **kwargs):
        self.input_hidden_sizes = list(self.input_hidden_sizes)

        num_transformer_stages = len(self.input_hidden_sizes)
        for field_name in (
            "output_hidden_sizes",
            "hidden_sizes",
            "num_attention_heads",
            "num_hidden_layers",
            "intermediate_sizes",
        ):
            value = list(getattr(self, field_name))
            if len(value) != num_transformer_stages:
                raise ValueError(f"`{field_name}` must have length {num_transformer_stages}, got {len(value)}.")
            setattr(self, field_name, value)

        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer")
@strict
class MossAudioTokenizerEncoderConfig(MossAudioTokenizerBackboneConfig):
    r"""
    This is the configuration class for the MossAudioTokenizer encoder stack.

    downsampling_ratios (`List[int]`, *optional*):
        Ratios for each downsampling stage.
    transformer_first (`bool`, *optional*, defaults to `False`):
        Whether transformer stages are ordered before downsampling stages.
    input_hidden_sizes (`List[int]`, *optional*):
        Input hidden sizes for transformer stages.
    output_hidden_sizes (`List[int]`, *optional*):
        Output hidden sizes for transformer stages.
    hidden_sizes (`List[int]`, *optional*):
        Hidden dimensions for transformer stages.
    num_attention_heads (`List[int]`, *optional*):
        Number of attention heads for transformer stages.
    num_hidden_layers (`List[int]`, *optional*):
        Number of layers for transformer stages.
    intermediate_sizes (`List[int]`, *optional*):
        Feed-forward dimensions for transformer stages.
    layer_scale_init_value (`float`, *optional*, defaults to 0.01):
        Layer scale initialization for transformer stages.
    """

    model_type = "moss-audio-tokenizer-encoder"
    base_config_key = "encoder_config"

    downsampling_ratios: list[int] | tuple[int, ...] = (240, 2, 2, 2)
    transformer_first = False
    input_hidden_sizes = (240, 768, 768, 1280)
    output_hidden_sizes = (384, 384, 640, 768)
    hidden_sizes = (768, 768, 768, 1280)
    num_attention_heads = (12, 12, 12, 20)
    num_hidden_layers = (12, 12, 12, 32)
    intermediate_sizes = (3072, 3072, 3072, 5120)

    def __post_init__(self, **kwargs):
        self.downsampling_ratios = list(self.downsampling_ratios)
        super().__post_init__(**kwargs)


@auto_docstring(checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer")
@strict
class MossAudioTokenizerDecoderConfig(MossAudioTokenizerBackboneConfig):
    r"""
    This is the configuration class for the MossAudioTokenizer decoder stack.

    upsampling_ratios (`List[int]`, *optional*):
        Ratios for each upsampling stage.
    transformer_first (`bool`, *optional*, defaults to `True`):
        Whether transformer stages are ordered before upsampling stages.
    input_hidden_sizes (`List[int]`, *optional*):
        Input hidden sizes for transformer stages.
    output_hidden_sizes (`List[int]`, *optional*):
        Output hidden sizes for transformer stages.
    hidden_sizes (`List[int]`, *optional*):
        Hidden dimensions for transformer stages.
    num_attention_heads (`List[int]`, *optional*):
        Number of attention heads for transformer stages.
    num_hidden_layers (`List[int]`, *optional*):
        Number of layers for transformer stages.
    intermediate_sizes (`List[int]`, *optional*):
        Feed-forward dimensions for transformer stages.
    layer_scale_init_value (`float`, *optional*, defaults to 0.01):
        Layer scale initialization for transformer stages.
    """

    model_type = "moss-audio-tokenizer-decoder"
    base_config_key = "decoder_config"

    upsampling_ratios: list[int] | tuple[int, ...] = (2, 2, 2, 240)
    transformer_first = True
    input_hidden_sizes = (768, 640, 384, 384)
    output_hidden_sizes = (1280, 768, 768, 240)
    hidden_sizes = (1280, 768, 768, 768)
    num_attention_heads = (20, 12, 12, 12)
    num_hidden_layers = (32, 12, 12, 12)
    intermediate_sizes = (5120, 3072, 3072, 3072)

    def __post_init__(self, **kwargs):
        self.upsampling_ratios = list(self.upsampling_ratios)
        super().__post_init__(**kwargs)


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
        Dimension of each codebook entry.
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
        The sampling rate at which the audio waveform should be digitalized expressed in hertz (Hz).
    hop_length (`int`, *optional*, defaults to 1920):
        Number of waveform samples between consecutive audio code frames.
    sliding_window_duration (`float`, *optional*, defaults to 10.0):
        Sliding-window attention duration in seconds.
    encoder_config (`dict` or `MossAudioTokenizerEncoderConfig`, *optional*):
        Encoder stack configuration.
    decoder_config (`dict` or `MossAudioTokenizerDecoderConfig`, *optional*):
        Decoder stack configuration.
    quantizer_config (`dict` or `MossAudioTokenizerQuantizerConfig`, *optional*):
        Residual LFQ quantizer configuration.

    Example:

    ```python
    >>> from transformers import MossAudioTokenizerModel, MossAudioTokenizerConfig

    >>> configuration = MossAudioTokenizerConfig()
    >>> model = MossAudioTokenizerModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "moss-audio-tokenizer"
    sub_configs = {
        "encoder_config": MossAudioTokenizerEncoderConfig,
        "decoder_config": MossAudioTokenizerDecoderConfig,
        "quantizer_config": MossAudioTokenizerQuantizerConfig,
    }

    sampling_rate: int = 24000
    hop_length: int = 1920
    sliding_window_duration: int | float = 10.0
    encoder_config: dict[str, Any] | MossAudioTokenizerEncoderConfig | None = None
    decoder_config: dict[str, Any] | MossAudioTokenizerDecoderConfig | None = None
    quantizer_config: dict[str, Any] | MossAudioTokenizerQuantizerConfig | None = None

    def __post_init__(self, **kwargs):
        if isinstance(self.encoder_config, dict):
            self.encoder_config = MossAudioTokenizerEncoderConfig(**self.encoder_config)
        elif self.encoder_config is None:
            self.encoder_config = MossAudioTokenizerEncoderConfig()

        if isinstance(self.decoder_config, dict):
            self.decoder_config = MossAudioTokenizerDecoderConfig(**self.decoder_config)
        elif self.decoder_config is None:
            self.decoder_config = MossAudioTokenizerDecoderConfig()

        if isinstance(self.quantizer_config, dict):
            self.quantizer_config = MossAudioTokenizerQuantizerConfig(**self.quantizer_config)
        elif self.quantizer_config is None:
            self.quantizer_config = MossAudioTokenizerQuantizerConfig()

        super().__post_init__(**kwargs)

    @property
    def codebook_size(self) -> int:
        return self.quantizer_config.codebook_size

    @property
    def frame_rate(self) -> float:
        return self.sampling_rate / self.hop_length


__all__ = [
    "MossAudioTokenizerBackboneConfig",
    "MossAudioTokenizerConfig",
    "MossAudioTokenizerDecoderConfig",
    "MossAudioTokenizerEncoderConfig",
    "MossAudioTokenizerQuantizerConfig",
]
