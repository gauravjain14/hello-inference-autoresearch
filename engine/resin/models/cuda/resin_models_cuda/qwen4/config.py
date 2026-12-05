"""Qwen4 (qwen4_moe) text configuration, parsed strictly from the checkpoint.

Every field the runner relies on is read from ``config.json``'s ``text_config``;
an unsupported value is an error, never a silent default. Defaults below are the
reference implementation's own (``configuration_qwen4_exp.py``) and apply only to
keys the checkpoint omits (``seed``, ``norm_topk_prob``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_REFERENCE_DEFAULTS = {"seed": 1234, "norm_topk_prob": True}


@dataclass(frozen=True, slots=True)
class Qwen4Config:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    rms_norm_eps: float
    max_position_embeddings: int
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    hc_count: int
    hc_lowrank: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    seed: int
    indexer_n_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    eos_token_id: int

    # Derived geometry -------------------------------------------------------
    @property
    def full_layer_ids(self) -> tuple[int, ...]:
        return tuple(
            i for i, kind in enumerate(self.layer_types) if kind == "full_attention"
        )

    @property
    def full_layer_count(self) -> int:
        return len(self.full_layer_ids)

    @property
    def linear_layer_count(self) -> int:
        return self.num_hidden_layers - self.full_layer_count

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_conv_state_length(self) -> int:
        # Dilated depthwise conv: dilation = ngram_size (reference _short_conv).
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @property
    def indexer_block_topk(self) -> int:
        return self.indexer_budget // self.indexer_compress_ratio

    @property
    def ple_layers(self) -> tuple[int, ...]:
        """Zero-based decoder layers carrying a PLE module (ids are one-based)."""
        return tuple(layer_id - 1 for layer_id in self.ple_layer_ids)

    @classmethod
    def from_hugging_face(cls, raw: dict[str, Any]) -> Qwen4Config:
        if raw.get("model_type") != "qwen4_moe":
            raise ValueError(f"expected model_type qwen4_moe, got {raw.get('model_type')!r}")
        text = raw.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("qwen4_moe config has no text_config")

        def get(name: str):
            if name in text:
                return text[name]
            if name in _REFERENCE_DEFAULTS:
                return _REFERENCE_DEFAULTS[name]
            raise ValueError(f"qwen4_moe text_config is missing {name!r}")

        if get("hidden_act") != "silu":
            raise ValueError(f"unsupported hidden_act {get('hidden_act')!r}")
        if get("output_gate_type") != "sigmoid":
            raise ValueError(
                f"unsupported linear-attention output gate {get('output_gate_type')!r}"
            )
        if get("attention_bias"):
            raise ValueError("attention_bias is not supported")
        if get("tie_word_embeddings") or raw.get("tie_word_embeddings"):
            raise ValueError("tied embeddings are not supported")
        if get("indexer_kv_heads") != 1:
            raise ValueError("QSA indexer requires indexer_kv_heads=1")
        rope = get("rope_parameters")
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"unsupported rope_type {rope.get('rope_type')!r}")
        layer_types = tuple(get("layer_types"))
        unknown = set(layer_types) - {"linear_attention", "full_attention"}
        if unknown:
            raise ValueError(f"unsupported layer types {sorted(unknown)}")
        head_dim = int(get("head_dim"))
        rotary_dim = int(head_dim * float(rope["partial_rotary_factor"]))
        if rotary_dim > int(get("indexer_head_dim")) or rotary_dim % 2:
            raise ValueError("rotary dimension must be even and fit the indexer head")
        eos = get("eos_token_id")
        eos = eos[0] if isinstance(eos, list) else eos
        config = cls(
            vocab_size=int(get("vocab_size")),
            hidden_size=int(get("hidden_size")),
            num_hidden_layers=int(get("num_hidden_layers")),
            layer_types=layer_types,
            num_attention_heads=int(get("num_attention_heads")),
            num_key_value_heads=int(get("num_key_value_heads")),
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=float(rope["rope_theta"]),
            rms_norm_eps=float(get("rms_norm_eps")),
            max_position_embeddings=int(get("max_position_embeddings")),
            linear_conv_kernel_dim=int(get("linear_conv_kernel_dim")),
            linear_key_head_dim=int(get("linear_key_head_dim")),
            linear_value_head_dim=int(get("linear_value_head_dim")),
            linear_num_key_heads=int(get("linear_num_key_heads")),
            linear_num_value_heads=int(get("linear_num_value_heads")),
            num_experts=int(get("num_experts")),
            num_experts_per_tok=int(get("num_experts_per_tok")),
            moe_intermediate_size=int(get("moe_intermediate_size")),
            shared_expert_intermediate_size=int(get("shared_expert_intermediate_size")),
            norm_topk_prob=bool(get("norm_topk_prob")),
            hc_count=int(get("hc_count")),
            hc_lowrank=int(get("hc_lowrank")),
            ple_layer_ids=tuple(sorted(set(get("ple_layer_ids")))),
            ple_embed_dim=int(get("ple_embed_dim")),
            ple_conv_kernel_size=int(get("ple_conv_kernel_size")),
            ngram_size=int(get("ngram_size")),
            heads_per_ngram=int(get("heads_per_ngram")),
            ngram_vocab_size_base=int(get("ngram_vocab_size_base")),
            make_ngram_vocab_size_divisible_by=int(
                get("make_ngram_vocab_size_divisible_by")
            ),
            seed=int(get("seed")),
            indexer_n_heads=int(get("indexer_n_heads")),
            indexer_head_dim=int(get("indexer_head_dim")),
            indexer_budget=int(get("indexer_budget")),
            indexer_compress_ratio=int(get("indexer_compress_ratio")),
            eos_token_id=int(eos),
        )
        if config.indexer_budget % config.indexer_compress_ratio:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio")
        if config.ple_embed_dim % config.ngram_heads:
            raise ValueError("ple_embed_dim must divide evenly over the n-gram heads")
        for layer in config.ple_layers:
            if not 0 <= layer < config.num_hidden_layers:
                raise ValueError(f"PLE layer id {layer + 1} is out of range")
            if config.layer_types[layer] != "linear_attention":
                raise ValueError("PLE is only defined on linear-attention layers")
        return config


__all__ = ["Qwen4Config"]
