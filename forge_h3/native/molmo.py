"""Molmo2-8B in place of H3's 32B text encoder: the file layout, its conversion and the projection. Torch only.

Molmo2's language model is Qwen3-8B (36 pre-norm layers of 4096, 32 heads of 128 over 8 key/value heads, q/k norms,
plain RoPE) under allenai's own tensor names, with the query, key and value projections fused into one matrix
(att_proj) and the two halves of the SwiGLU into another (ff_proj). convert() renames it to the layout of Forge Neo's
Qwen3-8B (backend.nn.llm.llama) and splits the fused matrices by rows.

The INT8 files (Alissonerdx/Molmo2-8B-Minimax-H3 and the cut-down copies made from it) store each linear as "qweight"
(int8, the weight rotated by a block Hadamard matrix over its inputs) and "scales" (one per output row): the same
regular Hadamard blocks of 256 and the same per-row scale as comfy-kitchen's INT8 ConvRot, so each one becomes a
comfy_quant layer without touching the numbers. A row split of such a matrix is exact: rotation runs over the
inputs, scales over the outputs.

H3 does not read Molmo2's states as they are. A separate projection file (ClipProj's format: a ridge map "W" plus a
residual MLP between standardizations, and a measured value for the first token) turns the 4096-wide state after
layer "tap" (24) into the 5120-wide conditioning the 32B encoder gives for the same tokens. The prompt goes in as
plain text with no template, as it does for the 32B encoder. Reference:
https://github.com/alisson-anjos/ComfyUI-Molmo2-H3 (Apache 2.0).
"""

import json

import torch
import torch.nn as nn

from ..models import (
    MOLMO_ATTENTION,
    MOLMO_BLOCKS,
    MOLMO_EMBEDDING,
    MOLMO_PLAIN,
    MOLMO_QUANTIZED,
    PROJECTION_LINEAR,
    PROJECTION_MLP,
    PROJECTION_STATS,
    PROJECTION_TAP,
    molmo_layers,
    read_tap,
)

SCALES = ".scales"
FINAL_NORM = "model.transformer.ln_f.weight"
HEAD = "lm_head"
# the language model's Hadamard block (the package's convrot_config.json; its vision tower uses 64 and 16)
CONVROT_GROUP = 256

# where the loader keeps the projection inside the text encoder's state dict
PROJECTION_PREFIX = "h3_projection."
PROJECTION_SINK = "sink_out"


def _comfy_quant() -> torch.Tensor:
    config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP}
    return torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)


def _shape(state_dict: dict, source: str) -> tuple[int, int]:
    """(outputs, inputs) of a linear of the file, quantized or plain."""
    key = source + MOLMO_QUANTIZED if source + MOLMO_QUANTIZED in state_dict else source + MOLMO_PLAIN
    return tuple(state_dict[key].shape)


def _linear(out: dict, target: str, state_dict: dict, source: str, rows: slice | None = None) -> None:
    """One linear of the file, or a run of its output rows, under Forge's name: views of the file's tensors."""
    quantized = state_dict.get(source + MOLMO_QUANTIZED)
    if quantized is None:
        weight = state_dict[source + MOLMO_PLAIN]
        out[f"{target}.weight"] = weight if rows is None else weight[rows]
        return
    scales = state_dict[source + SCALES]
    if rows is not None:
        quantized, scales = quantized[rows], scales[rows]
    if quantized.shape[1] % CONVROT_GROUP:
        raise ValueError(f"[MiniMax H3] {source}: {quantized.shape[1]} inputs do not divide into ConvRot blocks of {CONVROT_GROUP}")
    out[f"{target}.weight"] = quantized
    out[f"{target}.weight_scale"] = scales.reshape(-1, 1)
    out[f"{target}.comfy_quant"] = _comfy_quant()


def convert(state_dict: dict, layers: int | None = None, head: bool = False) -> dict:
    """A Molmo2 state dict as Forge Neo's Qwen3-8B reads it: the first `layers` decoder layers (all of them when
    None), and with head the final norm and the lm_head, for text generation. The vision tower is left out: the
    conditioning path is text only. Nothing is copied."""
    blocks = molmo_layers(state_dict)
    layers = blocks if layers is None else layers
    if not 0 < layers <= blocks:
        raise ValueError(f"[MiniMax H3] the Molmo2 file has {blocks} layers, {layers} are needed")
    # the text vocabulary; the 128 rows of wte.new_embedding are Molmo2's picture tokens
    out = {"model.embed_tokens.weight": state_dict[MOLMO_EMBEDDING]}
    for i in range(layers):
        source, target = f"{MOLMO_BLOCKS}{i}.", f"model.layers.{i}."
        # att_proj: the query rows (heads x head_dim, the input width of attn_out), then the keys, then the values
        attention = source + MOLMO_ATTENTION
        total = _shape(state_dict, attention)[0]
        query = _shape(state_dict, source + "self_attn.attn_out")[1]
        key_value = (total - query) // 2
        if key_value <= 0 or query + 2 * key_value != total:
            raise ValueError(f"[MiniMax H3] {attention}: {total} rows do not split into query, key and value")
        _linear(out, target + "self_attn.q_proj", state_dict, attention, slice(0, query))
        _linear(out, target + "self_attn.k_proj", state_dict, attention, slice(query, query + key_value))
        _linear(out, target + "self_attn.v_proj", state_dict, attention, slice(query + key_value, total))
        _linear(out, target + "self_attn.o_proj", state_dict, source + "self_attn.attn_out")
        # ff_proj: Molmo2 computes silu(second half) * first half, Qwen3 silu(gate_proj) * up_proj
        half = _shape(state_dict, source + "mlp.ff_proj")[0] // 2
        _linear(out, target + "mlp.up_proj", state_dict, source + "mlp.ff_proj", slice(0, half))
        _linear(out, target + "mlp.gate_proj", state_dict, source + "mlp.ff_proj", slice(half, 2 * half))
        _linear(out, target + "mlp.down_proj", state_dict, source + "mlp.ff_out")
        for name, forge in (("attn_norm", "input_layernorm"), ("ff_norm", "post_attention_layernorm"),
                            ("self_attn.q_norm", "self_attn.q_norm"), ("self_attn.k_norm", "self_attn.k_norm")):
            out[f"{target}{forge}.weight"] = state_dict[f"{source}{name}.weight"]
    if head:
        out["model.norm.weight"] = state_dict[FINAL_NORM]
        _linear(out, "model.lm_head", state_dict, HEAD)
    return out


def split_projection(state_dict: dict) -> tuple[dict, dict]:
    """(the text encoder's own tensors, the projection's) of a text encoder state dict that carries both."""
    projection = {k[len(PROJECTION_PREFIX):]: v for k, v in state_dict.items() if k.startswith(PROJECTION_PREFIX)}
    return {k: v for k, v in state_dict.items() if not k.startswith(PROJECTION_PREFIX)}, projection


def with_tap(projection: dict, metadata) -> dict:
    """A projection file's tensors plus its tap, which lives in the file's metadata and has to travel in the state
    dict."""
    return {**projection, PROJECTION_TAP: torch.tensor(read_tap(metadata), dtype=torch.int64)}


class Projection(nn.Module):
    """ClipProj's map from one model's hidden states to another's conditioning (github.com/nicolab28/ComfyUI-ClipProj):
    standardize, a linear map plus a residual MLP (GELU between its layers), rescale, and the measured value of the
    first token, which is an attention sink with a constant direction in a causal model. In fp32, as the reference
    computes it."""

    def __init__(self, tensors: dict):
        super().__init__()

        def parameter(key):
            value = tensors.get(key)
            return None if value is None else nn.Parameter(value.detach().to(torch.float32), requires_grad=False)

        for key in PROJECTION_STATS:
            if key not in tensors:
                raise ValueError(f"[MiniMax H3] the projection file has no {key}")
            self.register_parameter(key, parameter(key))
        self.register_parameter("linear", parameter(PROJECTION_LINEAR))
        self.register_parameter("sink", parameter(PROJECTION_SINK))
        indexes = sorted({int(k.split(".")[1]) for k in tensors if k.startswith(PROJECTION_MLP) and k.endswith(".weight")})
        self.weights = nn.ParameterList([parameter(f"{PROJECTION_MLP}{i}.weight") for i in indexes])
        # a layer without a bias keeps its place, so weights and biases stay in step
        self.biases = nn.ParameterList([parameter(f"{PROJECTION_MLP}{i}.bias") for i in indexes if f"{PROJECTION_MLP}{i}.bias" in tensors])
        self.bias_of = [f"{PROJECTION_MLP}{i}.bias" in tensors for i in indexes]
        if self.linear is None and not indexes:
            raise ValueError("[MiniMax H3] the projection file has neither a linear map nor an MLP")

    @property
    def in_features(self) -> int:
        return self.mean_in.shape[0]

    @property
    def out_features(self) -> int:
        return self.mean_out.shape[0]

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # [B, T, in] -> [B, T, out]; the weights follow the states' device, wherever Forge keeps this module
        x = hidden.to(torch.float32)
        x = (x - self.mean_in.to(x)) / self.std_in.to(x)
        out = x @ self.linear.to(x) if self.linear is not None else None
        if len(self.weights):
            residual, biases = x, iter(self.biases)
            for n, weight in enumerate(self.weights):
                bias = next(biases).to(x) if self.bias_of[n] else None
                residual = nn.functional.linear(residual, weight.to(x), bias)
                if n < len(self.weights) - 1:
                    residual = nn.functional.gelu(residual)
            out = residual if out is None else out + residual
        out = torch.addcmul(self.mean_out.to(x), out, self.std_out.to(x))
        if self.sink is not None and out.shape[1]:
            out[:, 0] = self.sink.to(x)
        return out
