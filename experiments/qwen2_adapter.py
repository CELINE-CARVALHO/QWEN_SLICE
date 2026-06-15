# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
#
# Qwen2/Qwen2.5 adapter for SliceGPT.
# Architecture reference:
#   https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py
#
# Key differences from LlamaAdapter:
#   1. QKV projections have biases  →  biases must be rotated AND sliced alongside weights.
#   2. The HF model class is Qwen2ForCausalLM / Qwen2Config / Qwen2RMSNorm / Qwen2DecoderLayer.
#   3. The model name prefix is "Qwen/" or "Qwen2" so we match on that.
#   Everything else (RMSNorm, SwiGLU gated MLP, sequential blocks, residual stream) is identical to Llama-2.

import torch
from torch import FloatTensor, LongTensor, Tensor, matmul
from torch.nn import Linear, Module
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config,
    Qwen2DecoderLayer,
    Qwen2ForCausalLM,
    Qwen2RMSNorm,
)

from slicegpt.model_adapter import LayerAdapter, ModelAdapter


# ---------------------------------------------------------------------------
# 1.  CompressedQwen2DecoderLayer
#     Mirrors CompressedLlamaDecoderLayer exactly — the only change is the
#     base class and the import.  The shortcut_Q logic is identical.
# ---------------------------------------------------------------------------

class CompressedQwen2DecoderLayer(Qwen2DecoderLayer):
    """
    Drop-in replacement for Qwen2DecoderLayer that supports the SliceGPT
    shortcut-rotation matrices (attn_shortcut_Q, mlp_shortcut_Q).

    During normal (unsliced) operation both matrices are None and this layer
    behaves exactly like the original.  After slicing they are nn.Parameters
    and rotate the residual stream at the two skip-connection points.
    """

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: LongTensor | None = None,
        past_key_value: tuple[Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        **kwargs,
    ) -> tuple:

        # ── Attention sub-layer ───────────────────────────────────────────
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )

        # Rotate the residual if a shortcut matrix has been attached
        if self.attn_shortcut_Q is not None:
            rotated_residual = matmul(residual, self.attn_shortcut_Q)
            hidden_states = rotated_residual + hidden_states
        else:
            hidden_states = residual + hidden_states

        # ── MLP sub-layer ─────────────────────────────────────────────────
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        if self.mlp_shortcut_Q is not None:
            rotated_residual = matmul(residual, self.mlp_shortcut_Q)
            hidden_states = rotated_residual + hidden_states
        else:
            hidden_states = residual + hidden_states

        # ── Build output tuple (same contract as the original) ────────────
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)

        return outputs


# ---------------------------------------------------------------------------
# 2.  Qwen2LayerAdapter
#     Tells SliceGPT which nn.Linear modules live inside each decoder layer.
#
#     IMPORTANT — QKV bias handling:
#     Qwen2 adds bias to q_proj, k_proj, v_proj.
#     rotate.py already handles bias correctly via the existing code path:
#
#       rotate_attention_inputs()  →  only touches .weight  (no bias needed
#                                      on the *input* projections because the
#                                      bias is in the output space of those
#                                      projections, not in the residual stream)
#
#       rotate_attention_output()  →  rotates both .weight AND .bias of o_proj
#                                      (see rotate.py lines 42-44)
#
#       slice_attention_inputs()   →  slices .weight columns only (no bias to
#                                      slice on input projections — their bias
#                                      lives in head-space, not residual-space)
#
#       slice_attention_output()   →  slices .weight rows AND .bias (lines 51-52)
#
#     In short: the existing rotate/slice functions in rotate.py already handle
#     bias correctly for o_proj and down_proj.  The q/k/v biases live in
#     head-dimension space and are NOT sliced (the head dim is not reduced).
#     No extra code is needed here beyond returning the right modules.
# ---------------------------------------------------------------------------

class Qwen2LayerAdapter(LayerAdapter):
    def __init__(self, layer: Qwen2DecoderLayer) -> None:
        super().__init__()
        self._layer = layer

    # ── Required properties ───────────────────────────────────────────────

    @property
    def layer(self) -> Module:
        return self._layer

    @property
    def hidden_states_args_position(self) -> int:
        # hidden_states is the first positional argument of Qwen2DecoderLayer.forward
        return 0

    @property
    def hidden_states_output_position(self) -> int:
        # hidden_states is the first element of the returned tuple
        return 0

    # ── Layer-norm accessors ──────────────────────────────────────────────

    def get_first_layernorm(self) -> Module:
        return self._layer.input_layernorm

    def get_second_layernorm(self) -> Module:
        return self._layer.post_attention_layernorm

    # ── Attention accessors ───────────────────────────────────────────────

    def get_attention_inputs(self) -> list[Linear]:
        # rotate.py will right-multiply .weight by Q for each of these
        return [
            self._layer.self_attn.q_proj,
            self._layer.self_attn.k_proj,
            self._layer.self_attn.v_proj,
        ]

    def get_attention_output(self) -> Linear:
        # rotate.py rotates both .weight (Q.T @ W) AND .bias (Q.T @ b) here
        return self._layer.self_attn.o_proj

    # ── MLP accessors ─────────────────────────────────────────────────────

    def get_mlp_inputs(self) -> list[Linear]:
        # SwiGLU gated MLP — two input projections, same as Llama
        return [
            self._layer.mlp.gate_proj,
            self._layer.mlp.up_proj,
        ]

    def get_mlp_output(self) -> Linear:
        return self._layer.mlp.down_proj


# ---------------------------------------------------------------------------
# 3.  Qwen2ModelAdapter
#     Wraps the full Qwen2ForCausalLM and tells SliceGPT how to navigate it.
# ---------------------------------------------------------------------------

class Qwen2ModelAdapter(ModelAdapter):
    def __init__(self, model: Qwen2ForCausalLM) -> None:
        super().__init__()
        self._model = model

    # ── Core model access ─────────────────────────────────────────────────

    @property
    def model(self) -> Module:
        return self._model

    @property
    def config(self) -> PretrainedConfig:
        return self._model.config

    @property
    def config_type(self) -> type:
        return Qwen2Config

    # ── Architecture flags ────────────────────────────────────────────────

    @property
    def parallel_blocks(self) -> bool:
        # Qwen2 is sequential (attention then MLP), same as Llama
        return False

    @property
    def seqlen(self) -> int:
        return self._model.config.max_position_embeddings

    @property
    def hidden_size(self) -> int:
        return self._model.config.hidden_size

    @property
    def should_bake_mean_into_linear(self) -> bool:
        # RMSNorm — no mean subtraction, so nothing to bake in
        return False

    # ── Layer/norm type registration ──────────────────────────────────────

    @property
    def original_layer_type(self) -> type:
        return Qwen2DecoderLayer

    @property
    def original_layer_norm_type(self) -> type:
        return Qwen2RMSNorm

    @property
    def layer_adapter_type(self) -> type:
        return Qwen2LayerAdapter

    @property
    def compressed_layer_type(self) -> type:
        return CompressedQwen2DecoderLayer

    # ── KV-cache flag ─────────────────────────────────────────────────────

    @property
    def use_cache(self) -> bool:
        return self._model.config.use_cache

    @use_cache.setter
    def use_cache(self, value: bool) -> None:
        self._model.config.use_cache = value

    # ── Forward / layer navigation ────────────────────────────────────────

    def compute_output_logits(self, input_ids: Tensor) -> FloatTensor:
        return self._model(input_ids=input_ids).logits

    def convert_layer_to_compressed(self, layer: Module, layer_idx: int | None) -> Module:
        compressed_layer = CompressedQwen2DecoderLayer(self._model.config, layer_idx).to(
            self._model.config.torch_dtype
        )
        compressed_layer.load_state_dict(layer.state_dict(), strict=True)
        return compressed_layer

    def get_layers(self) -> list[LayerAdapter]:
        return [Qwen2LayerAdapter(layer) for layer in self._model.model.layers]

    def get_raw_layer_at(self, index: int) -> Module:
        return self._model.model.layers[index]

    def set_raw_layer_at(self, index: int, new_layer: Module) -> None:
        self._model.model.layers[index] = new_layer

    def get_embeddings(self) -> list[Module]:
        return [self._model.model.embed_tokens]

    def get_pre_head_layernorm(self) -> Module:
        pre_head_ln = self._model.model.norm
        assert isinstance(pre_head_ln, self.original_layer_norm_type)
        return pre_head_ln

    def get_lm_head(self) -> Linear:
        return self._model.lm_head

    # ── Tokenizer post-init ───────────────────────────────────────────────

    def post_init(self, tokenizer: PreTrainedTokenizerBase) -> None:
        # Qwen2 tokenizer already has a pad token (<|endoftext|>), but set it
        # explicitly to eos_token to be safe — same pattern as LlamaModelAdapter
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self._model.config.pad_token_id = tokenizer.pad_token_id

    # ── Factory class methods ─────────────────────────────────────────────

    @classmethod
    def _from_pretrained(
        cls,
        model_name: str,
        model_path: str,
        *,
        dtype: torch.dtype = torch.float16,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> "Qwen2ModelAdapter | None":
        # Match any Qwen2 / Qwen2.5 model name on HuggingFace
        if not _is_qwen2_model(model_name):
            return None

        model = Qwen2ForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            token=token,
            local_files_only=local_files_only,
        )
        model.config.torch_dtype = dtype
        return cls(model)

    @classmethod
    def _from_uninitialized(
        cls,
        model_name: str,
        model_path: str,
        *,
        dtype: torch.dtype = torch.float16,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> "Qwen2ModelAdapter | None":
        if not _is_qwen2_model(model_name):
            return None

        class UninitializedQwen2ForCausalLM(Qwen2ForCausalLM):
            def _init_weights(self, _) -> None:
                # Prevent weight initialization so we can load our own weights
                pass

        config = Qwen2Config.from_pretrained(
            model_path,
            torch_dtype=dtype,
            token=token,
            local_files_only=local_files_only,
        )
        model = UninitializedQwen2ForCausalLM(config)
        model = model.to(dtype=dtype)
        return cls(model)


# ---------------------------------------------------------------------------
# Helper — centralise the model-name matching logic
# ---------------------------------------------------------------------------

def _is_qwen2_model(model_name: str) -> bool:
    """
    Return True for any Qwen2 / Qwen2.5 model name.
    Covers:
        Qwen/Qwen2-*
        Qwen/Qwen2.5-*
        qwen2  (local paths / custom names)
    """
    lower = model_name.lower()
    return (
        lower.startswith("qwen/qwen2")   # covers Qwen2 and Qwen2.5
        or "qwen2" in lower              # local paths like ./my_qwen2_model
    )
