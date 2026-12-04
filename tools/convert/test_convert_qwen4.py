"""The qwen4exp GGUF -> pack rules for Qwen4-35B-A3B: merged weights split back into two views, the draft layers left out,
the license and name the model's.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4.py'"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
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

