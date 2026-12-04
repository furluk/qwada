"""The qwen4exp GGUF -> pack rules for Qwen4-35B-A3B: merged weights split back into two views, the draft layers left out,
the license and name the model's, and BF16 originals (mtp_fetch.py --part form, convert.py --form-source) taken for
tensors the GGUF holds quantized only when its values agree with them.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4.py'"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
import mtp_fetch as M  # noqa: E402
from arch import qwen4exp  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402

ARCH = A.for_architecture("qwen4exp")
KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    def __init__(self, tensors, data=None):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}
        self.data = data or {}

    def bytes(self, name):
        return self.data[name]


class SplitMerged(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        ARCH.split_source(model, KV)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if re.search(r"attn_qkv_gate|ssm_beta_alpha|down_inject", n)])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0),
             TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})


class DraftLicenseName(unittest.TestCase):
    def test_the_nextn_layers_are_the_drafters(self):
        self.assertEqual(ARCH.draft_layers({"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}), [40])
        self.assertEqual(ARCH.draft_layers({"qwen4exp.block_count": 48}), [])

    def test_the_draft_vocabulary_is_the_models(self):
        kv = {"qwen4exp.embedding_length": 2048, "tokenizer.ggml.tokens": [""] * 248320}
        ids = np.frombuffer(ARCH.draft_vocab(kv), dtype="<i4")
        descent = int(np.argmax(ids[1:] < ids[:-1])) + 1         # the base tier ends at the first descent
        self.assertTrue((np.diff(ids[:descent]) > 0).all() and (np.diff(ids[descent:]) > 0).all())
        self.assertTrue(ids.min() >= 0 and ids.max() < 248320)
        self.assertIsNone(ARCH.draft_vocab({**kv, "qwen4exp.embedding_length": 2560}))   # Flash-Next's
        self.assertIsNone(ARCH.draft_vocab({**kv, "tokenizer.ggml.tokens": [""] * 1000}))

    def test_license(self):
        lic = ARCH.license({"general.license": "apache-2.0", "general.quantized_by": "Someone"})
        self.assertEqual(lic, {"name": "Apache License 2.0", "text": qwen4exp.APACHE_TEXT, "quantized_by": "Someone"})
        self.assertIn("Apache License", lic["text"])
        self.assertEqual(ARCH.license({"qwen4exp.embedding_length": 2048})["name"], "Apache License 2.0")
        flash = ARCH.license({"qwen4exp.embedding_length": 2560})
        self.assertEqual((flash["name"], flash["text"]), ("Qwen Community License 1.0", qwen4exp.LICENSE_TEXT))

    def test_name(self):
        a3b = {"general.name": "Qwen4-35B-A3B"}
        self.assertEqual(ARCH.default_name("d/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", a3b), "Qwen4-35B-A3B UD-IQ4_XS")
        self.assertEqual(ARCH.default_name("d/Qwen4-35B-A3B-Q8_0.gguf", a3b), "Qwen4-35B-A3B Q8_0")
        self.assertEqual(ARCH.default_name("d/other.gguf", a3b), "Qwen4-35B-A3B")
        flash = {"general.name": "Qwen3.8 Flash Next"}
        self.assertEqual(ARCH.default_name("d/x.gguf", flash), "Qwen3.8-Flash-Next IQ3_XXS")
        self.assertEqual(ARCH.default_name("d/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf", flash, True),
                         "Qwen3.8-Flash-Next UD-IQ4_XS")


def bf16(x):
    """float32 values rounded to BF16, as float32 and as the raw u16."""
    u = (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) + 0x8000) >> 16
    u = u.astype("<u2")
    return S._bf16_to_f32(u).reshape(np.shape(x)), u


class Originals(unittest.TestCase):
    """A fetched directory as mtp_fetch.py writes it, read through checkpoint.Fetched and CheckpointDense."""
    V, K, H, LR, HC = 32, 16, 64, 8, 4

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "tensors").mkdir()
        rng = np.random.default_rng(5)
        cfg = {"text_config": {"linear_num_value_heads": self.V, "linear_num_key_heads": self.K, "linear_key_head_dim": 128,
                               "linear_value_head_dim": 128, "indexer_n_heads": 4, "indexer_head_dim": 128}}
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        L = "model.language_model.layers.0."
        self.src = {L + "linear_attn.in_proj_a.weight": [self.V, self.H],
                    L + "attn_hyper_connection.input_mix_weight_down.weight": [self.LR, self.HC * self.H]}
        self.values, manifest = {}, []
        for name, shape in self.src.items():
            x, u = bf16(rng.standard_normal(shape).astype(np.float32))
            self.values[name] = x
            f = d / "tensors" / (name + ".bin")
            f.write_bytes(u.tobytes())
            manifest.append(dict(name=name, dtype="BF16", shape=shape, bytes=u.nbytes, file="tensors\\" + f.name, sha256="0"))
        (d / "form-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.ck = C.CheckpointDense(C.Fetched(d), require_complete=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gguf_names_and_the_value_head_order(self):
        self.assertEqual(set(self.ck.tensors), {"blk.0.ssm_alpha.weight", "blk.0.hc_attn_down.weight"})
        got = self.ck.values("blk.0.ssm_alpha.weight")
        src = self.values["model.language_model.layers.0.linear_attn.in_proj_a.weight"]
        j = np.arange(self.V)   # GGUF head r * K + k is the checkpoint's k * (V / K) + r
        np.testing.assert_array_equal(got, src[(j % self.K) * (self.V // self.K) + j // self.K])
        self.assertEqual(self.ck.tensors["blk.0.hc_attn_down.weight"].ne, [self.HC * self.H, self.LR])

    def dense(self, name, quantized, originals):
        n = int(np.prod(quantized.shape))
        raw = np.frombuffer(S.q8_0(quantized.reshape(-1)), dtype=np.uint8)
        t = TensorInfo(name, [quantized.shape[1], quantized.shape[0]], 8, "Q8_0", 0)
        self.assertEqual(raw.size, n // 32 * 34)
        d = S.Dense(FakeModel([t], {name: raw}), False, ARCH, originals)
        return d, b"".join(d.chunks())

    def test_a_quantized_tensor_becomes_its_original(self):
        x = self.values["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
        d, data = self.dense("blk.0.hc_attn_down.weight", x, self.ck)
        _, u = bf16(x)
        self.assertEqual(data[:u.nbytes], u.tobytes())
        rec = d.records[0]
        self.assertEqual((rec["src_type"], rec["dst_type"], rec["exact"]), ("Q8_0", "BF16", True))
        self.assertLess(rec["gguf_rel_rms_err"], 0.02)

    def test_a_gguf_copy_of_another_tensor_is_refused(self):
        x = self.values["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
        with self.assertRaisesRegex(S.ConvertError, "not the same tensor"):
            self.dense("blk.0.hc_attn_down.weight", x[::-1].copy(), self.ck)

    def test_without_originals_a_quantized_tensor_needs_compat_bf16(self):
        x = self.values["model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
        with self.assertRaisesRegex(S.ConvertError, "--compat-bf16"):
            self.dense("blk.0.hc_attn_down.weight", x, None)


class FormPart(unittest.TestCase):
    def test_the_form_part_is_every_tensor_the_engine_reads_in_bf16(self):
        rx = re.compile(M.PARTS["form"])
        bf = {k for k, r in C.LAYER.items() if r[1] == "BF16"} | {C.INDEXER_QK}
        for k in C.LAYER.keys() | {C.INDEXER_QK}:
            self.assertEqual(bool(rx.fullmatch("model.language_model.layers.12." + k)), k in bf, k)
        for k, r in C.GLOBAL.items():
            self.assertEqual(bool(rx.fullmatch(k)), r[1] == "BF16", k)
        self.assertFalse(rx.fullmatch("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"))


if __name__ == "__main__":
    unittest.main()
