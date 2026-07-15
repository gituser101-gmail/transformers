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
"""PyTorch MossAudioTokenizer model."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...cache_utils import DynamicSlidingWindowLayer
from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedAudioTokenizerBase
from ...utils import ModelOutput, auto_docstring, logging
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from .configuration_moss_audio_tokenizer import MossAudioTokenizerConfig


logger = logging.get_logger(__name__)


@dataclass
@auto_docstring
class MossAudioTokenizerEncoderOutput(ModelOutput):
    r"""
    audio_codes (`torch.LongTensor` of shape `(batch_size, num_quantizers, sequence_length)`, *optional*):
        Discrete audio codes computed using the encoder and quantizer.
    audio_codes_lengths (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
        Valid lengths for each sample's audio codes.
    encoder_hidden_states (`torch.FloatTensor` of shape `(batch_size, hidden_size, sequence_length)`, *optional*):
        Hidden states from the encoder before quantization.
    """

    audio_codes: torch.Tensor | None = None
    audio_codes_lengths: torch.Tensor | None = None
    encoder_hidden_states: torch.Tensor | None = None


@dataclass
@auto_docstring
class MossAudioTokenizerDecoderOutput(ModelOutput):
    r"""
    audio (`torch.FloatTensor` of shape `(batch_size, channels, sequence_length)`, *optional*):
        Decoded audio waveform.
    audio_lengths (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
        Valid lengths for each sample's audio.
    """

    audio: torch.Tensor | None = None
    audio_lengths: torch.Tensor | None = None


@dataclass
@auto_docstring
class MossAudioTokenizerOutput(ModelOutput):
    r"""
    audio (`torch.FloatTensor` of shape `(batch_size, channels, sequence_length)`, *optional*):
        Decoded audio waveform.
    audio_lengths (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
        Valid lengths for each sample's audio.
    audio_codes (`torch.LongTensor` of shape `(batch_size, num_quantizers, sequence_length)`, *optional*):
        Discrete audio codes computed using the encoder and quantizer.
    audio_codes_lengths (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
        Valid lengths for each sample's audio codes.
    """

    audio: torch.Tensor | None = None
    audio_lengths: torch.Tensor | None = None
    audio_codes: torch.Tensor | None = None
    audio_codes_lengths: torch.Tensor | None = None


@dataclass
class StreamingState:
    """Base state for streaming modules."""

    batch_size: int
    device: torch.device

    def __post_init__(self):
        self.exec_mask = torch.ones(self.batch_size, dtype=torch.bool, device=self.device)

    def set_exec_mask(self, exec_mask: torch.Tensor):
        self.exec_mask[:] = exec_mask

    def reset(self, reset_mask: torch.Tensor) -> None:
        self.exec_mask[:] = torch.where(reset_mask, torch.ones_like(self.exec_mask), self.exec_mask)

    def __enter__(self):
        # ExitStack expects a context manager; returning self is conventional and useful for debugging.
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        pass


class StreamingModule(nn.Module):
    """Base class for streaming components."""

    def __init__(self) -> None:
        super().__init__()
        self._streaming_state: StreamingState | None = None
        self._streaming_detached: bool = False
        self._cached_children: list[tuple[str, nn.Module]] | None = None

    @property
    def is_streaming(self):
        return self._streaming_state is not None

    def _apply_named_streaming(self, fn):
        def _handle_module(prefix: str, module: nn.Module):
            if isinstance(module, StreamingModule) or getattr(module, "_supports_streaming", False):
                if getattr(module, "_streaming_detached", False) and prefix != "":
                    return
                if self._cached_children is None:
                    raise RuntimeError("Internal error: _cached_children should be initialized before traversal.")
                self._cached_children.append((prefix, module))
            for name, child in module.named_children():
                new_prefix = f"{prefix}.{name}" if prefix else name
                _handle_module(new_prefix, child)

        if self._cached_children is None:
            self._cached_children = []
            _handle_module("", self)
        for name, child in self._cached_children:
            fn(name, child)

    def _start_streaming(self, batch_size: int, exit_stack: ExitStack):
        def _start_streaming_fn(name: str, module):
            if module._streaming_state is not None:
                raise RuntimeError(f"{name} is already streaming!")
            state = module._init_streaming_state(batch_size)
            exit_stack.enter_context(state)
            module._streaming_state = state

        self._apply_named_streaming(_start_streaming_fn)

    def _stop_streaming(self) -> None:
        def _stop_streaming_fn(name: str, module):
            module._streaming_state = None

        self._apply_named_streaming(_stop_streaming_fn)

    def _init_streaming_state(self, batch_size: int) -> StreamingState:
        device = next(iter(self.parameters())).device
        return StreamingState(batch_size, device)

    def streaming(self, batch_size: int) -> ExitStack:
        """Context manager to enter streaming mode."""
        exit_stack = ExitStack()
        self._start_streaming(batch_size, exit_stack)
        exit_stack.callback(self._stop_streaming)
        return exit_stack


class StreamingContainer(StreamingModule):
    """Container for streaming modules."""

    pass


class MossAudioTokenizerLayerScale(nn.Module):
    """Layer scale from Touvron et al. 2021."""

    def __init__(
        self,
        channels: int,
        init: float = 1e-4,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels,), init, requires_grad=True, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor):
        return self.scale * x


class MossAudioTokenizerRotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(self, config: PreTrainedConfig, device=None):
        super().__init__(config, device=device)

    @staticmethod
    def compute_default_rope_parameters(
        config: PreTrainedConfig | None = None,
        device: torch.device | None = None,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

        attention_factor = 1.0  # Unused in this type of RoPE

        # Compute the inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor


def _create_rope_config(
    hidden_size: int,
    num_attention_heads: int,
    max_position_embeddings: int,
    rope_parameters: RopeParameters | dict | None,
) -> PreTrainedConfig:
    rope_parameters = dict(rope_parameters or {})
    rope_parameters.setdefault("rope_type", rope_parameters.get("type", "default"))
    rope_parameters.setdefault("rope_theta", 10000.0)

    return PreTrainedConfig(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        head_dim=hidden_size // num_attention_heads,
        max_position_embeddings=max_position_embeddings,
        rope_parameters=rope_parameters,
    )


@dataclass
class MHAState(StreamingState):
    kv_cache: DynamicSlidingWindowLayer
    offset: torch.Tensor

    def reset(self, reset_mask: torch.Tensor):
        super().reset(reset_mask)
        self.offset[:] = torch.where(reset_mask, torch.zeros_like(self.offset), self.offset)
        if self.kv_cache is not None:
            self.kv_cache.reset()


class MossAudioTokenizerAttention(LlamaAttention):
    """Multi-head attention with streaming support."""

    _supports_streaming = True

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        context: int,
        rope: MossAudioTokenizerRotaryEmbedding,
        device=None,
        dtype=None,
    ):
        nn.Module.__init__(self)
        self._streaming_state: MHAState | None = None
        self._streaming_detached: bool = False
        factory_kwargs = {"device": device, "dtype": dtype}

        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads, "
                f"got hidden_size={hidden_size}, num_attention_heads={num_attention_heads}"
            )

        self.hidden_size = hidden_size
        self.context = context
        self.rope = rope
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads
        self.num_key_value_groups = 1
        self.head_dim = hidden_size // num_attention_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = 0.0
        self._attn_implementation = "sdpa"

        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False, **factory_kwargs)
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False, **factory_kwargs)

        self._register_load_state_dict_pre_hook(self._load_hook, with_module=True)

    @staticmethod
    def _load_hook(module, state_dict, prefix, *_):
        for suffix in ["", "_scb"]:
            source = prefix + "in_proj_weight" + suffix
            target = prefix + "in_proj.weight" + suffix
            if source in state_dict:
                state_dict[target] = state_dict.pop(source)

    def _init_streaming_state(self, batch_size: int) -> MHAState:
        in_proj = cast(nn.Linear, self.in_proj)
        device = cast(torch.device, in_proj.weight.device)

        kv_cache = DynamicSlidingWindowLayer(sliding_window=self.context)
        return MHAState(
            batch_size,
            cast(torch.device, device),
            kv_cache,
            offset=torch.zeros(batch_size, device=cast(torch.device, device), dtype=torch.long),
        )

    def _complete_kv(
        self, k: torch.Tensor, v: torch.Tensor, offset: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = cast(MHAState | None, self._streaming_state)
        if state is None:
            batch_size, _, sequence_length, _ = k.shape
            positions = torch.arange(sequence_length, device=k.device, dtype=torch.long)
            return k, v, positions.expand(batch_size, -1)

        query_length = k.shape[-2]
        key_states, value_states = state.kv_cache.update(k, v)
        key_length = key_states.shape[-2]
        previous_length = key_length - query_length
        key_start = offset - previous_length
        positions = key_start.view(-1, 1) + torch.arange(key_length, device=k.device, dtype=torch.long)
        return key_states, value_states, positions

    def _prepare_attention_mask(
        self,
        query_states: torch.Tensor,
        key_positions: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor | None:
        _, _, query_length, _ = query_states.shape
        query_positions = offset.view(-1, 1, 1) + torch.arange(
            query_length, device=query_states.device, dtype=torch.long
        ).view(1, -1, 1)
        key_positions = key_positions[:, None, :]
        delta = query_positions - key_positions
        allowed = (key_positions >= 0) & (delta >= 0) & (delta < self.context)

        attention_mask = torch.zeros(allowed.shape, device=query_states.device, dtype=query_states.dtype)
        attention_mask = attention_mask.masked_fill(~allowed, torch.finfo(query_states.dtype).min)
        return attention_mask[:, None, :, :]

    def forward(self, query: torch.Tensor):
        state = cast(MHAState | None, self._streaming_state)
        B, T = query.shape[:2]

        if state is None:
            offset = torch.zeros(B, device=query.device, dtype=torch.long)
        else:
            offset = state.offset

        projected = self.in_proj(query)
        projected = projected.reshape(B, T, 3, self.num_attention_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = projected[0], projected[1], projected[2]

        position_ids = offset.view(B, 1) + torch.arange(T, device=query.device).view(1, -1)
        cos, sin = self.rope(q, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k, v, pos_k = self._complete_kv(k, v, offset)
        attention_mask = self._prepare_attention_mask(q, pos_k, offset)
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self._attn_implementation, eager_attention_forward
        )
        x, _ = attention_interface(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            is_causal=False,
        )
        x = x.reshape(B, T, self.hidden_size)
        x = self.out_proj(x)

        if state is not None:
            state.offset[:] = torch.where(state.exec_mask, state.offset + T, state.offset)
        return x


class MossAudioTokenizerTransformerLayer(StreamingModule):
    """Transformer layer with streaming support."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        context: int,
        rope: MossAudioTokenizerRotaryEmbedding,
        intermediate_size: int = 2048,
        layer_scale_init_value: float = 0.01,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}

        self.self_attn = MossAudioTokenizerAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            context=context,
            rope=rope,
            **factory_kwargs,
        )
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-5, **factory_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-5, **factory_kwargs)

        self.linear1 = nn.Linear(hidden_size, intermediate_size, bias=False, **factory_kwargs)
        self.linear2 = nn.Linear(intermediate_size, hidden_size, bias=False, **factory_kwargs)

        self.layer_scale_1 = MossAudioTokenizerLayerScale(
            channels=hidden_size, init=layer_scale_init_value, **cast(dict[str, object], factory_kwargs)
        )
        self.layer_scale_2 = MossAudioTokenizerLayerScale(
            channels=hidden_size, init=layer_scale_init_value, **cast(dict[str, object], factory_kwargs)
        )

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x_orig = x
        x = self.norm2(x)
        update = self.linear2(F.gelu(self.linear1(x)))
        return x_orig.to(update) + self.layer_scale_2(update)

    def _sa_block(self, x: torch.Tensor):
        x_orig = x
        x = self.norm1(x)
        update = self.self_attn(x)
        return x_orig.to(update) + self.layer_scale_1(update)

    def forward(self, x: torch.Tensor):
        x = self._sa_block(x)
        x = self._ff_block(x)
        return x


class MossAudioTokenizerTransformer(StreamingModule):
    """Transformer with streaming/causal support."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_hidden_layers: int,
        context: int,
        intermediate_size: int = 2048,
        max_position_embeddings: int = 2048,
        rope_parameters: RopeParameters | dict | None = None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads, "
                f"got hidden_size={hidden_size}, num_attention_heads={num_attention_heads}"
            )

        rope_config = _create_rope_config(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            max_position_embeddings=max_position_embeddings,
            rope_parameters=rope_parameters,
        )
        self.rope = MossAudioTokenizerRotaryEmbedding(config=rope_config, device=device)

        self.layers = nn.ModuleList()
        for _ in range(num_hidden_layers):
            self.layers.append(
                MossAudioTokenizerTransformerLayer(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    intermediate_size=intermediate_size,
                    context=context,
                    rope=self.rope,
                    device=device,
                    dtype=dtype,
                    **kwargs,
                )
            )

    def forward(self, x: torch.Tensor, *args, **kwargs):
        for layer in self.layers:
            x = layer(x, *args, **kwargs)
        return x


class MossAudioTokenizerProjectedTransformer(StreamingContainer):
    """Transformer with input/output projections."""

    def __init__(
        self,
        input_hidden_size: int,
        output_hidden_size: int,
        hidden_size: int,
        **kwargs,
    ):
        super().__init__()
        self.sampling_ratio: int = 1
        self.input_hidden_size = input_hidden_size
        self.output_hidden_size = output_hidden_size

        self.input_proj = (
            nn.Linear(input_hidden_size, hidden_size, bias=False)
            if hidden_size != input_hidden_size
            else nn.Identity()
        )
        self.transformer = MossAudioTokenizerTransformer(hidden_size=hidden_size, **kwargs)
        self.output_proj = (
            nn.Linear(hidden_size, output_hidden_size, bias=False)
            if hidden_size != output_hidden_size
            else nn.Identity()
        )

    def forward(self, x, input_lengths, *args, **kwargs):
        x = self.input_proj(x.transpose(1, 2))  # (B, D, T) -> (B, T, D)
        x = self.transformer(x, *args, **kwargs)
        x = self.output_proj(x).transpose(1, 2)  # (B, T, D) -> (B, D, T)
        return x, input_lengths


class MossAudioTokenizerPatchedPretransform(nn.Module):
    """Patching module for downsampling/upsampling."""

    def __init__(self, sampling_ratio: int, is_downsample: bool):
        super().__init__()
        self.sampling_ratio = sampling_ratio
        self.is_downsample = is_downsample

    def encode(self, x, input_lengths):
        b, d, _ = x.shape
        h = self.sampling_ratio
        x = x.reshape(b, d, -1, h).permute(0, 1, 3, 2).reshape(b, d * h, -1)
        output_lengths = torch.div(input_lengths + self.sampling_ratio - 1, self.sampling_ratio, rounding_mode="floor")
        return x, output_lengths

    def decode(self, x, input_lengths):
        b, dh, l = x.shape
        h = self.sampling_ratio
        d = dh // h
        x = x.reshape(b, d, h, l).permute(0, 1, 3, 2).reshape(b, d, l * h)
        output_lengths = input_lengths * self.sampling_ratio
        return x, output_lengths

    def forward(self, x, input_lengths):
        if self.is_downsample:
            return self.encode(x, input_lengths)
        else:
            return self.decode(x, input_lengths)


class MossAudioTokenizerLFQ(nn.Module):
    """LFQ (inference-only) used by ResidualLFQ."""

    def __init__(
        self,
        hidden_size: int,
        codebook_size: int,
        codebook_dim: int,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim

        self.in_proj = nn.Conv1d(self.hidden_size, self.codebook_dim, kernel_size=1)
        self.out_proj = nn.Conv1d(self.codebook_dim, self.hidden_size, kernel_size=1)

        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize z into codebook vectors."""
        z = z.float()
        z_e = self.in_proj(z).float()
        z_q, indices = self.decode_latents(z_e)
        z_q = (z_e + (z_q - z_e).detach()).float()
        z_q = self.out_proj(z_q).float()
        return z_q, indices, z_e

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.codebook.weight)

    def decode_code_wo_out_proj(self, embed_id: torch.Tensor) -> torch.Tensor:
        return self.embed_code(embed_id).transpose(1, 2)

    def decode_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        z_q = self.decode_code_wo_out_proj(embed_id).float()
        z_q = self.out_proj(z_q).float()
        return z_q

    def decode_latents(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Match training LFQ: L2-normalize then argmin squared distance."""
        encodings = latents.transpose(1, 2).reshape(-1, latents.shape[1]).float()
        codebook = self.codebook.weight.float()

        encodings = F.normalize(encodings)
        codebook = F.normalize(codebook)

        dist = (
            encodings.pow(2).sum(1, keepdim=True)
            - 2 * encodings @ codebook.t()
            + codebook.pow(2).sum(1, keepdim=True).t()
        )
        indices = (-dist).max(1)[1]
        indices = indices.reshape(latents.size(0), -1)
        z_q = self.decode_code_wo_out_proj(indices).float()
        return z_q, indices


class MossAudioTokenizerResidualLFQ(nn.Module):
    """Residual LFQ (inference only)."""

    def __init__(
        self,
        input_hidden_size: int = 768,
        hidden_size: int = 512,
        output_hidden_size: int = 768,
        n_codebooks: int = 32,
        codebook_size: int = 1024,
        codebook_dim: int = 8,
    ):
        super().__init__()
        self.input_hidden_size = input_hidden_size
        self.hidden_size = hidden_size
        self.output_hidden_size = output_hidden_size
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim

        self.input_proj = nn.Conv1d(input_hidden_size, self.hidden_size, kernel_size=1)
        self.output_proj = nn.Conv1d(self.hidden_size, self.output_hidden_size, kernel_size=1)

        self.quantizers = nn.ModuleList(
            [
                MossAudioTokenizerLFQ(
                    hidden_size=self.hidden_size,
                    codebook_size=codebook_size,
                    codebook_dim=codebook_dim,
                )
                for _ in range(n_codebooks)
            ]
        )

    @torch.no_grad()
    def forward(
        self,
        z: torch.Tensor,
        input_length: torch.Tensor,
        num_quantizers: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inference quantization."""
        z = self.input_proj(z).float()

        batch_size, _, max_time = z.shape
        mask = torch.arange(max_time, device=z.device).expand(batch_size, max_time) < input_length.unsqueeze(1)

        quantized_out = torch.zeros_like(z, dtype=torch.float32)
        residual = z.clone().float()
        all_indices = []

        num_quantizers = num_quantizers or self.n_codebooks
        for i, quantizer in enumerate(self.quantizers):
            if i >= num_quantizers:
                break

            masked_residual = residual * mask.unsqueeze(1)
            z_q_i, indices_i, _ = quantizer(masked_residual)

            update_mask = mask.unsqueeze(1)
            quantized_out = quantized_out + z_q_i * update_mask
            residual = residual - z_q_i * update_mask
            all_indices.append(indices_i)

        all_indices = (
            torch.stack(all_indices)
            if all_indices
            else torch.empty(0, batch_size, max_time, device=z.device, dtype=torch.long)
        )
        quantized_out = self.output_proj(quantized_out)
        return quantized_out, all_indices, input_length

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        nq, B, T = codes.shape
        emb = torch.zeros(B, self.hidden_size, T, device=codes.device, dtype=torch.float32)
        for i, quantizer in enumerate(self.quantizers[:nq]):
            quantizer = cast(MossAudioTokenizerLFQ, quantizer)
            emb += quantizer.decode_code(codes[i]).float()
        emb = self.output_proj(emb)
        return emb


@auto_docstring
class MossAudioTokenizerPreTrainedModel(PreTrainedAudioTokenizerBase):
    """Base class for MossAudioTokenizer models."""

    config_class = MossAudioTokenizerConfig
    base_model_prefix = ""
    main_input_name = "input_values"
    input_modalities = "audio"
    supports_gradient_checkpointing = False
    _no_split_modules = [
        "MossAudioTokenizerTransformerLayer",
        "MossAudioTokenizerResidualLFQ",
    ]

    def apply_weight_norm(self):
        weight_norm = nn.utils.weight_norm
        if hasattr(nn.utils.parametrizations, "weight_norm"):
            weight_norm = nn.utils.parametrizations.weight_norm

        for module in self.modules():
            if isinstance(module, nn.Conv1d) and not nn.utils.parametrize.is_parametrized(module, "weight"):
                weight_norm(module)

    def remove_weight_norm(self):
        for module in self.modules():
            if isinstance(module, nn.Conv1d) and nn.utils.parametrize.is_parametrized(module, "weight"):
                nn.utils.parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)


@auto_docstring(
    custom_intro="""
    The MossAudioTokenizer neural audio codec model for audio tokenization and synthesis.
    """
)
class MossAudioTokenizerModel(MossAudioTokenizerPreTrainedModel):
    """
    MossAudioTokenizer model for audio tokenization and synthesis.

    This model can encode audio waveforms into discrete tokens and decode
    tokens back into audio waveforms.
    """

    def __init__(self, config: MossAudioTokenizerConfig):
        super().__init__(config)

        current_frame_rate: float = float(self.config.sampling_rate)
        self.encoder = nn.ModuleList()
        num_encoder_patch_stages = len(config.downsampling_ratios)
        num_encoder_transformer_stages = len(config.input_hidden_sizes)

        for index in range(max(num_encoder_patch_stages, num_encoder_transformer_stages)):
            if not config.transformer_first and index < num_encoder_patch_stages:
                self.encoder.append(
                    MossAudioTokenizerPatchedPretransform(
                        sampling_ratio=config.downsampling_ratios[index],
                        is_downsample=True,
                    )
                )
                current_frame_rate /= self.encoder[-1].sampling_ratio

            if index < num_encoder_transformer_stages:
                self.encoder.append(
                    MossAudioTokenizerProjectedTransformer(
                        input_hidden_size=config.input_hidden_sizes[index],
                        output_hidden_size=config.output_hidden_sizes[index],
                        hidden_size=config.hidden_sizes[index],
                        num_attention_heads=config.num_attention_heads[index],
                        num_hidden_layers=config.num_hidden_layers[index],
                        intermediate_size=config.intermediate_sizes[index],
                        layer_scale_init_value=config.layer_scale_init_value,
                        max_position_embeddings=config.max_position_embeddings,
                        rope_parameters=config.rope_parameters,
                        context=int(current_frame_rate * self.config.sliding_window_duration),
                    )
                )

            if config.transformer_first and index < num_encoder_patch_stages:
                self.encoder.append(
                    MossAudioTokenizerPatchedPretransform(
                        sampling_ratio=config.downsampling_ratios[index],
                        is_downsample=True,
                    )
                )
                current_frame_rate /= self.encoder[-1].sampling_ratio

        quantizer_config = config.quantizer_config
        self.quantizer = MossAudioTokenizerResidualLFQ(
            input_hidden_size=quantizer_config.input_hidden_size,
            hidden_size=quantizer_config.hidden_size,
            output_hidden_size=quantizer_config.output_hidden_size,
            n_codebooks=quantizer_config.n_codebooks,
            codebook_size=quantizer_config.codebook_size,
            codebook_dim=quantizer_config.codebook_dim,
        )

        self.decoder = nn.ModuleList()
        decoder_upsampling_ratios = list(reversed(config.downsampling_ratios))
        decoder_transformer_first = not config.transformer_first
        decoder_input_hidden_sizes = list(reversed(config.output_hidden_sizes))
        decoder_output_hidden_sizes = list(reversed(config.input_hidden_sizes))
        decoder_hidden_sizes = list(reversed(config.hidden_sizes))
        decoder_num_attention_heads = list(reversed(config.num_attention_heads))
        decoder_num_hidden_layers = list(reversed(config.num_hidden_layers))
        decoder_intermediate_sizes = list(reversed(config.intermediate_sizes))
        num_decoder_patch_stages = len(decoder_upsampling_ratios)
        num_decoder_transformer_stages = len(decoder_input_hidden_sizes)

        for index in range(max(num_decoder_patch_stages, num_decoder_transformer_stages)):
            if not decoder_transformer_first and index < num_decoder_patch_stages:
                self.decoder.append(
                    MossAudioTokenizerPatchedPretransform(
                        sampling_ratio=decoder_upsampling_ratios[index],
                        is_downsample=False,
                    )
                )
                current_frame_rate *= self.decoder[-1].sampling_ratio

            if index < num_decoder_transformer_stages:
                self.decoder.append(
                    MossAudioTokenizerProjectedTransformer(
                        input_hidden_size=decoder_input_hidden_sizes[index],
                        output_hidden_size=decoder_output_hidden_sizes[index],
                        hidden_size=decoder_hidden_sizes[index],
                        num_attention_heads=decoder_num_attention_heads[index],
                        num_hidden_layers=decoder_num_hidden_layers[index],
                        intermediate_size=decoder_intermediate_sizes[index],
                        layer_scale_init_value=config.layer_scale_init_value,
                        max_position_embeddings=config.max_position_embeddings,
                        rope_parameters=config.rope_parameters,
                        context=int(current_frame_rate * self.config.sliding_window_duration),
                    )
                )

            if decoder_transformer_first and index < num_decoder_patch_stages:
                self.decoder.append(
                    MossAudioTokenizerPatchedPretransform(
                        sampling_ratio=decoder_upsampling_ratios[index],
                        is_downsample=False,
                    )
                )
                current_frame_rate *= self.decoder[-1].sampling_ratio

        self.post_init()

    def _start_streaming(self, batch_size: int):
        """Start streaming mode for all modules."""

        def _start(module):
            if isinstance(module, StreamingModule) or getattr(module, "_supports_streaming", False):
                module._streaming_state = module._init_streaming_state(batch_size)

        self.apply(_start)

    def _stop_streaming(self):
        """Stop streaming mode for all modules."""

        def _stop(module):
            if isinstance(module, StreamingModule) or getattr(module, "_supports_streaming", False):
                module._streaming_state = None

        self.apply(_stop)

    @contextmanager
    def streaming(self, batch_size: int = 1):
        """Context manager for streaming mode."""
        self._start_streaming(batch_size)
        try:
            yield
        finally:
            self._stop_streaming()

    @torch.no_grad()
    def _encode_frame(
        self,
        input_values: torch.Tensor,
        input_lengths: torch.Tensor | None = None,
        num_quantizers: int | None = None,
    ) -> MossAudioTokenizerEncoderOutput:
        """Tokenize audio waveform into discrete tokens."""
        # Handle input shape
        if input_values.dim() == 2:
            input_values = input_values.unsqueeze(1)

        B, _, T = input_values.shape
        device = input_values.device

        if input_lengths is None:
            input_lengths = torch.full((B,), T, device=device, dtype=torch.long)

        if T % self.config.hop_length != 0:
            raise ValueError(
                "`input_values` length must be a multiple of `config.hop_length`. "
                "Use `MossAudioTokenizerFeatureExtractor` to prepare and pad audio inputs."
            )

        e, e_lengths = input_values, input_lengths
        for encoder_module in self.encoder:
            e, e_lengths = encoder_module(e, e_lengths)

        quantizer = cast(MossAudioTokenizerResidualLFQ, self.quantizer)
        _, audio_codes, audio_codes_lengths = quantizer(e, e_lengths, num_quantizers)

        return MossAudioTokenizerEncoderOutput(
            audio_codes=audio_codes.transpose(0, 1).contiguous(),
            audio_codes_lengths=audio_codes_lengths,
            encoder_hidden_states=e,
        )

    @torch.no_grad()
    def _decode_frame(
        self,
        codes: torch.Tensor,
        codes_lengths: torch.Tensor | None = None,
    ) -> MossAudioTokenizerDecoderOutput:
        """Detokenize discrete tokens into audio waveform."""
        nq, B, T = codes.shape
        device = codes.device

        if codes_lengths is None:
            codes_lengths = torch.full((B,), T, device=device, dtype=torch.long)

        quantizer = cast(MossAudioTokenizerResidualLFQ, self.quantizer)
        zq = quantizer.decode_codes(codes)

        d, d_lengths = zq, codes_lengths
        for decoder_module in self.decoder:
            d, d_lengths = decoder_module(d, d_lengths)

        return MossAudioTokenizerDecoderOutput(audio=d, audio_lengths=d_lengths)

    @auto_docstring
    def encode(  # type: ignore[override]
        self,
        input_values: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        num_quantizers: int | None = None,
        return_dict: bool | None = None,
        chunk_duration: float | None = None,
    ):
        r"""
        input_values (`torch.Tensor` of shape `(batch_size, channels, sequence_length)`):
            Float values of the input audio waveform.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to indicate valid audio samples.
        num_quantizers (`int`, *optional*):
            Number of quantizers to use. By default, all quantizers are used.
        chunk_duration (`float`, *optional*):
            If provided, encode the input waveform in successive chunks of `chunk_duration` seconds while keeping a
            streaming KV cache for the causal transformers.

            `chunk_duration` must be <= `config.sliding_window_duration`, and
            `chunk_duration * config.sampling_rate` must be divisible by `config.hop_length`.

        Returns:
            `MossAudioTokenizerEncoderOutput` or tuple containing audio codes and lengths.
        """
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        # Handle input shape
        if input_values.dim() == 2:
            input_values = input_values.unsqueeze(1)

        B, _, T = input_values.shape
        device = input_values.device

        if padding_mask is not None:
            input_lengths = padding_mask.sum(dim=-1).long()
        else:
            input_lengths = torch.full((B,), T, device=device, dtype=torch.long)

        if chunk_duration is None:
            encoder_output = self._encode_frame(input_values, input_lengths, num_quantizers)
        else:
            if chunk_duration <= 0:
                raise ValueError("`chunk_duration` must be > 0 when provided.")
            if chunk_duration > self.config.sliding_window_duration:
                raise ValueError(
                    "`chunk_duration` must be <= `config.sliding_window_duration` "
                    f"({self.config.sliding_window_duration}), got {chunk_duration}."
                )
            if B != 1:
                raise ValueError("Streaming encode via `chunk_duration` currently only supports batch_size=1.")

            chunk_length = int(round(chunk_duration * self.config.sampling_rate))
            if chunk_length <= 0:
                raise ValueError("`chunk_duration` is too small and results in chunk_length <= 0.")
            if chunk_length % self.config.hop_length != 0:
                raise ValueError(
                    "`chunk_duration * config.sampling_rate` must be divisible by `config.hop_length`. "
                    f"Got chunk_length={chunk_length}, hop_length={self.config.hop_length}."
                )

            input_length = int(input_lengths[0].item())
            padded_length = int(input_values.shape[-1])
            if input_length <= chunk_length:
                encoder_output = self._encode_frame(input_values, input_lengths, num_quantizers)
            else:
                codes_chunks: list[torch.Tensor] = []
                hidden_chunks: list[torch.Tensor] = []

                with ExitStack() as exit_stack:
                    for encoder_module in self.encoder:
                        if isinstance(encoder_module, StreamingModule):
                            exit_stack.enter_context(encoder_module.streaming(batch_size=B))

                    for start_idx in range(0, padded_length, chunk_length):
                        input_length_i = max(0, min(chunk_length, input_length - start_idx))
                        if input_length_i <= 0:
                            break

                        input_lengths_i = torch.tensor([input_length_i], device=device, dtype=torch.long)
                        input_values_i = input_values[..., start_idx : start_idx + chunk_length]
                        result_i = self._encode_frame(input_values_i, input_lengths_i, num_quantizers)

                        if result_i.audio_codes is None or result_i.audio_codes_lengths is None:
                            raise RuntimeError("Internal error: `_encode_frame` returned empty audio codes.")
                        if result_i.encoder_hidden_states is None:
                            raise RuntimeError("Internal error: `_encode_frame` returned empty encoder hidden states.")

                        codes_length_i = result_i.audio_codes_lengths
                        codes_chunks.append(result_i.audio_codes[:, :, : codes_length_i[0]])
                        hidden_chunks.append(result_i.encoder_hidden_states[:, :, : codes_length_i[0]])

                audio_codes = torch.cat(codes_chunks, dim=-1)
                encoder_hidden_states = torch.cat(hidden_chunks, dim=-1)
                audio_codes_lengths = torch.tensor([audio_codes.shape[-1]], device=device, dtype=torch.long)
                encoder_output = MossAudioTokenizerEncoderOutput(
                    audio_codes=audio_codes,
                    audio_codes_lengths=audio_codes_lengths,
                    encoder_hidden_states=encoder_hidden_states,
                )

        if not return_dict:
            assert encoder_output.audio_codes is not None
            assert encoder_output.audio_codes_lengths is not None
            return (
                cast(torch.Tensor, encoder_output.audio_codes),
                cast(torch.Tensor, encoder_output.audio_codes_lengths),
            )
        return encoder_output

    @auto_docstring
    def decode(  # type: ignore[override]
        self,
        audio_codes: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_dict: bool | None = None,
        chunk_duration: float | None = None,
        num_quantizers: int | None = None,
    ):
        r"""
        audio_codes (`torch.LongTensor` of shape `(batch_size, num_quantizers, sequence_length)`):
            Discrete code embeddings computed using `model.encode`.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to indicate valid code positions.
        chunk_duration (`float`, *optional*):
            If provided, decode the input codes in successive chunks of `chunk_duration` seconds while keeping a
            streaming KV cache for the causal transformers.
        num_quantizers (`int`, *optional*):
            Number of quantizers to use. By default, all quantizers in `audio_codes` are used.

            `chunk_duration` must be <= `config.sliding_window_duration`, and
            `chunk_duration * config.sampling_rate` must be divisible by `config.hop_length`.

        Returns:
            `MossAudioTokenizerDecoderOutput` or tuple containing decoded audio.
        """
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        if audio_codes.dim() == 2:
            audio_codes = audio_codes.unsqueeze(1)
        elif audio_codes.dim() == 3:
            audio_codes = audio_codes.transpose(0, 1).contiguous()
        else:
            raise ValueError(
                "`audio_codes` must have shape `(num_quantizers, sequence_length)` or `(batch_size, num_quantizers, sequence_length)`."
            )

        if num_quantizers is not None:
            if num_quantizers > audio_codes.shape[0]:
                raise ValueError(
                    f"`num_quantizers` ({num_quantizers}) must be <= audio_codes.shape[0] ({audio_codes.shape[0]})."
                )
            audio_codes = audio_codes[:num_quantizers]

        _, B, T = audio_codes.shape
        device = audio_codes.device

        if padding_mask is not None:
            codes_lengths = padding_mask.sum(dim=-1).long()
        else:
            codes_lengths = torch.full((B,), T, device=device, dtype=torch.long)

        if chunk_duration is None:
            decoder_output = self._decode_frame(audio_codes, codes_lengths)
        else:
            if chunk_duration <= 0:
                raise ValueError("`chunk_duration` must be > 0 when provided.")
            if chunk_duration > self.config.sliding_window_duration:
                raise ValueError(
                    "`chunk_duration` must be <= `config.sliding_window_duration` "
                    f"({self.config.sliding_window_duration}), got {chunk_duration}."
                )
            if B != 1:
                raise ValueError("Streaming decode via `chunk_duration` currently only supports batch_size=1.")

            chunk_length = int(round(chunk_duration * self.config.sampling_rate))
            if chunk_length <= 0:
                raise ValueError("`chunk_duration` is too small and results in chunk_length <= 0.")
            if chunk_length % self.config.hop_length != 0:
                raise ValueError(
                    "`chunk_duration * config.sampling_rate` must be divisible by `config.hop_length`. "
                    f"Got chunk_length={chunk_length}, hop_length={self.config.hop_length}."
                )

            chunk_frame_length = chunk_length // self.config.hop_length
            codes_length = int(codes_lengths[0].item())
            if codes_length <= chunk_frame_length:
                decoder_output = self._decode_frame(audio_codes[..., :codes_length], codes_lengths)
            else:
                wav_chunks: list[torch.Tensor] = []
                with ExitStack() as exit_stack:
                    for decoder_module in self.decoder:
                        if isinstance(decoder_module, StreamingModule):
                            exit_stack.enter_context(decoder_module.streaming(batch_size=B))

                    for start_idx in range(0, codes_length, chunk_frame_length):
                        codes_length_i = min(chunk_frame_length, codes_length - start_idx)
                        if codes_length_i <= 0:
                            break

                        codes_lengths_i = torch.tensor([codes_length_i], device=device, dtype=torch.long)
                        codes_i = audio_codes[:, :, start_idx : start_idx + codes_length_i]
                        result_i = self._decode_frame(codes_i, codes_lengths_i)

                        if result_i.audio is None or result_i.audio_lengths is None:
                            raise RuntimeError("Internal error: `_decode_frame` returned empty audio.")

                        wav_chunks.append(result_i.audio[:, :, : result_i.audio_lengths[0]])

                wav = torch.cat(wav_chunks, dim=-1)
                audio_lengths = torch.tensor([wav.shape[-1]], device=device, dtype=torch.long)
                decoder_output = MossAudioTokenizerDecoderOutput(audio=wav, audio_lengths=audio_lengths)

        if not return_dict:
            assert decoder_output.audio is not None
            return (cast(torch.Tensor, decoder_output.audio),)
        return decoder_output

    @auto_docstring
    def forward(
        self,
        input_values: torch.FloatTensor | None = None,
        padding_mask: torch.BoolTensor | None = None,
        audio_codes: torch.Tensor | None = None,
        num_quantizers: int | None = None,
        return_dict: bool | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | MossAudioTokenizerOutput:  # type: ignore[override]
        r"""
        input_values (`torch.FloatTensor` of shape `(batch_size, channels, sequence_length)`, *optional*):
            Raw audio input converted to Float.
        padding_mask (`torch.BoolTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid computing on padding token indices. Mask values selected in `[0, 1]`:
            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.
        audio_codes (`torch.LongTensor` of shape `(batch_size, num_quantizers, sequence_length)`, *optional*):
            Discrete code embeddings computed using `model.encode`.
        num_quantizers (`int`, *optional*):
            Number of quantizers (codebooks) to use. By default, all quantizers are used.

        Examples:

        ```python
        >>> import torch
        >>> from transformers import MossAudioTokenizerModel

        >>> model = MossAudioTokenizerModel.from_pretrained("moss_audio_tokenizer-model")

        >>> # Create dummy audio input
        >>> audio = torch.randn(1, 1, 24000)  # 1 second of audio at 24kHz

        >>> outputs = model(input_values=audio)
        >>> audio_codes = outputs.audio_codes
        >>> audio_values = outputs.audio
        ```
        """
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        output_audio_codes: torch.Tensor | None = None
        output_audio_codes_lengths: torch.Tensor | None = None
        output_audio: torch.Tensor | None = None
        output_audio_lengths: torch.Tensor | None = None
        decoded_from_encoded_codes = False

        if input_values is not None:
            encoder_output = self.encode(input_values, padding_mask, num_quantizers, return_dict=True)
            encoder_output = cast(MossAudioTokenizerEncoderOutput, encoder_output)
            output_audio_codes = encoder_output.audio_codes
            output_audio_codes_lengths = encoder_output.audio_codes_lengths

            if audio_codes is None:
                audio_codes = output_audio_codes
                decoded_from_encoded_codes = True

        if audio_codes is not None:
            if decoded_from_encoded_codes and output_audio_codes_lengths is not None:
                decoder_output = self._decode_frame(
                    audio_codes.transpose(0, 1).contiguous(), output_audio_codes_lengths
                )
            else:
                decoder_output = self.decode(
                    audio_codes,
                    padding_mask=padding_mask,
                    return_dict=True,
                    num_quantizers=num_quantizers,
                )
                decoder_output = cast(MossAudioTokenizerDecoderOutput, decoder_output)
            output_audio = decoder_output.audio
            output_audio_lengths = decoder_output.audio_lengths

        if not return_dict:
            return (output_audio_codes, output_audio, output_audio_lengths)

        return MossAudioTokenizerOutput(
            audio=output_audio,
            audio_lengths=output_audio_lengths,
            audio_codes=output_audio_codes,
            audio_codes_lengths=output_audio_codes_lengths,
        )


__all__ = ["MossAudioTokenizerModel", "MossAudioTokenizerPreTrainedModel"]
