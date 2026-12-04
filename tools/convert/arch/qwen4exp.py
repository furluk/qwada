"""Flash-Next and Qwen4-35B-A3B (qwen4exp), and any architecture without its own entry."""
from __future__ import annotations

import dataclasses
import re
import struct
from pathlib import Path

from . import Arch, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
# Qwen's LICENSE file of Qwen/Qwen4-35B-A3B
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN4_35B_WIDTH = 2048   # embedding_length of Qwen4-35B-A3B, the Apache-2.0 model of this architecture
QWEN4_DRAFT_VOCAB = Path(__file__).resolve().parents[3] / "data" / "draft-vocab" / "qwen4-mtp.txt"

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (name == "blk.1.ple_key.weight" and type_name in NATIVE_PLE_KEY)

    def split_source(self, model, kv):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b)
        when the checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`,
        `hc_ffn_down_inject`. The pack keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged
        tensor, a view of the same bytes."""
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + "
                                   f"{parts[1][1]} rows (check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    def draft_layers(self, kv):
        """llama.cpp counts the draft (nextn) layers in block_count, after the model's; the drafter comes from the
        checkpoint's mtp.* tensors (--mtp-source)."""
        n, k = int(kv.get("qwen4exp.block_count", 0)), int(kv.get("qwen4exp.nextn_predict_layers", 0))
        return list(range(n - k, n))

    def draft_vocab(self, kv):
        """Qwen4-35B-A3B's draft vocabulary (data/draft-vocab/qwen4-mtp.txt) when the source's vocabulary is the one it
        was made for."""
        if kv.get("qwen4exp.embedding_length") != QWEN4_35B_WIDTH:
            return None
        text = QWEN4_DRAFT_VOCAB.read_text(encoding="utf-8")
        m = re.search(r"n_vocab=(\d+)", text)
        n_vocab = len(kv.get("tokenizer.ggml.tokens") or [])
        if not m or int(m.group(1)) != n_vocab:
            print(f"no draft vocabulary: {QWEN4_DRAFT_VOCAB.name} is for {m.group(1) if m else '?'} tokens, the model "
                  f"has {n_vocab}", flush=True)
            return None
        ids = [int(x) for line in text.splitlines() if not line.startswith("#") for x in line.split()]
        if not ids or min(ids) < 0 or max(ids) >= n_vocab:
            from model_sections import ConvertError
            raise ConvertError(f"{QWEN4_DRAFT_VOCAB}: an id lies outside the vocabulary")
        return struct.pack(f"<{len(ids)}i", *ids)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy): the source's
        general.license, or Qwen4-35B-A3B's when it declares none and has that model's width."""
        declared = str(kv.get("general.license", "")).lower()
        if declared == "apache-2.0" or (not declared and kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        model = str(kv.get("general.name") or "")
        if model and "flash" not in model.lower():
            # another model of this architecture: its own name, with the file's quant tag after it
            tag = re.match(re.escape(model) + r"-(.+?)(-\d{5}-of-\d{5})?\.gguf$", Path(first_gguf).name, re.I)
            return f"{model} {tag.group(1)}" if tag else model
        if sections_from:
            return "Qwen3.8-Flash-Next " + Path(first_gguf).name.split("Next-")[-1].split("-0000")[0]
        return "Qwen3.8-Flash-Next IQ3_XXS"


register(Qwen4Exp())
