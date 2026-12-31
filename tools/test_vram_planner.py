"""Tests for tools/vram_planner.py on a synthetic GGUF header: no network, no model file.

    python -m unittest tools.test_vram_planner
"""
from __future__ import annotations

import contextlib
import io
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import vram_planner as VP  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

MIB = 1024 ** 2
F32, F16 = 0, 1
ELEM = {F32: 4, F16: 2}
HIDDEN, VOCAB, N_EXPERT = 1024, 2048, 4


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def gguf_bytes(metadata: dict, tensors: list[tuple[str, list[int], int]], alignment: int = 32) -> bytes:
    """A GGUF v3 file whose tensor data is zeros: what the planner reads is the header."""
    out = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        out += _str(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + _str(value)
        elif isinstance(value, list):     # an array of u32
            out += struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
        else:
            out += struct.pack("<II", 4, value)
    offset = 0
    sizes = []
    for name, shape, typ in tensors:
        n = ELEM[typ]
        for d in shape:
            n *= d
        out += _str(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        out += struct.pack("<IQ", typ, offset)
        sizes.append(n)
        offset += (n + alignment - 1) // alignment * alignment
    out += b"\0" * (-len(out) % alignment)
    return bytes(out) + b"\0" * offset


def tiny_model_tensors() -> list[tuple[str, list[int], int]]:
    """Four trunk layers, three GDN and one full attention, and an MTP block (blk.4), shaped so that sizes are
    round: a GDN layer's dense part is 2.5 MiB + 16 KiB, a layer's experts 6 MiB (1.5 MiB an expert)."""
    t = [("token_embd.weight", [HIDDEN, VOCAB], F16), ("output_norm.weight", [HIDDEN], F32),
         ("output.weight", [HIDDEN, VOCAB], F16)]
    for il in range(5):
        p = f"blk.{il}."
        if il in (0, 1, 2):
            t += [(p + "attn_qkv.weight", [HIDDEN, 512], F16), (p + "ssm_out.weight", [512, HIDDEN], F16)]
        else:
            t += [(p + "attn_q.weight", [HIDDEN, 512], F16), (p + "attn_k.weight", [HIDDEN, 128], F16),
                  (p + "attn_v.weight", [HIDDEN, 128], F16), (p + "attn_output.weight", [512, HIDDEN], F16)]
        if il == 4:
            t += [(p + "nextn.eh_proj.weight", [2 * HIDDEN, HIDDEN], F16)]
        t += [(p + "ffn_gate_inp.weight", [HIDDEN, N_EXPERT], F32),
              (p + "ffn_up_shexp.weight", [HIDDEN, 256], F16),
              (p + "ffn_gate_exps.weight", [HIDDEN, 256, N_EXPERT], F16),
              (p + "ffn_up_exps.weight", [HIDDEN, 256, N_EXPERT], F16),
              (p + "ffn_down_exps.weight", [256, HIDDEN, N_EXPERT], F16)]
    return t


METADATA = {
    "general.architecture": "qwen35moe", "general.name": "tiny",
    "qwen35moe.block_count": 5, "qwen35moe.nextn_predict_layers": 1,
    "qwen35moe.expert_count": N_EXPERT, "qwen35moe.expert_used_count": 2,
    "qwen35moe.embedding_length": HIDDEN, "qwen35moe.attention.head_count": 4,
    "qwen35moe.attention.head_count_kv": 2, "qwen35moe.attention.key_length": 32,
    "qwen35moe.attention.value_length": 32,
    "qwen35moe.ssm.state_size": 8, "qwen35moe.ssm.inner_size": 16, "qwen35moe.ssm.group_count": 2,
    "qwen35moe.ssm.conv_kernel": 4,
}


class FakeServer:
    """Serves a byte string to RangeFile the way http_range does, and counts the requests."""

    def __init__(self, data: bytes):
        self.data = data
        self.requests: list[tuple[int, int]] = []

    def __call__(self, url: str, start: int, end: int) -> tuple[bytes, int]:
        self.requests.append((start, end))
        return self.data[start:end + 1], len(self.data)


def tiny_model(cache: pathlib.Path | None = None) -> tuple[VP.Model, FakeServer]:
    server = FakeServer(gguf_bytes(METADATA, tiny_model_tensors()))
    shard = VP.open_shard("https://example.invalid/tiny.gguf", cache, fetch=server)
    return VP.build_model([shard]), server


def args_for(card_mib: int, **extra) -> object:
    argv = ["tiny.gguf", "--card-mib", str(card_mib), "--driver-mib", "0", "--reserve-mib", "0",
            "--scratch-mib", "0", "--stream-mib", "0", "--kv-window", "0"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return VP.parse_args(argv)


class Reader(unittest.TestCase):
    def test_from_fileobj_reads_the_header_of_a_stream(self):
        g = GGUFFile.from_fileobj(io.BytesIO(gguf_bytes(METADATA, tiny_model_tensors())), "tiny.gguf")
        self.assertEqual(g.metadata["general.architecture"], "qwen35moe")
        self.assertEqual(g.metadata["qwen35moe.block_count"], 5)
        self.assertEqual(len(g.tensors), len(tiny_model_tensors()))
        self.assertEqual(g.tensors[2].name, "output.weight")
        self.assertEqual(g.tensors[2].shape, [HIDDEN, VOCAB])


class Ranges(unittest.TestCase):
    def test_a_header_is_read_by_ranges_and_kept_in_the_cache(self):
        with tempfile.TemporaryDirectory() as d:
            _, first = tiny_model(pathlib.Path(d))
            self.assertTrue(first.requests)
            self.assertEqual(first.requests[0][0], 0)
            model, second = tiny_model(pathlib.Path(d))
            self.assertEqual(second.requests, [])     # the second run reads nothing
            self.assertEqual(model.n_trunk, 4)

    def test_a_header_past_the_limit_is_refused(self):
        server = FakeServer(gguf_bytes(METADATA, tiny_model_tensors()))
        rf = VP.RangeFile("https://example.invalid/x.gguf", None, chunk=64, limit=128, fetch=server)
        with self.assertRaises(RuntimeError):
            GGUFFile.from_fileobj(rf, "x.gguf")

    def test_hf_sources_resolve_to_a_pinned_url(self):
        self.assertEqual(VP.source_url("hf:o/r:dir/f.gguf@abc"), "https://huggingface.co/o/r/resolve/abc/dir/f.gguf")
        self.assertEqual(VP.source_url("hf:o/r:f.gguf"), "https://huggingface.co/o/r/resolve/main/f.gguf")
        self.assertIsNone(VP.source_url("/models/f.gguf"))
        with self.assertRaises(ValueError):
            VP.source_url("hf:o/r")


class Model(unittest.TestCase):
    def setUp(self):
        self.model, _ = tiny_model()

    def test_kinds(self):
        m = self.model
        self.assertEqual((m.n_block, m.n_trunk, m.n_expert, m.n_used), (5, 4, 4, 2))
        kind = {t.name: t.kind for t in m.tensors}
        self.assertEqual(kind["token_embd.weight"], "lookup")
        self.assertEqual(kind["output.weight"], "head")
        self.assertEqual(kind["output_norm.weight"], "global")
        self.assertEqual(kind["blk.0.attn_qkv.weight"], "dense")
        self.assertEqual(kind["blk.0.ffn_up_shexp.weight"], "dense")
        self.assertEqual(kind["blk.3.ffn_down_exps.weight"], "experts")
        self.assertEqual(kind["blk.4.nextn.eh_proj.weight"], "mtp_dense")
        self.assertEqual(kind["blk.4.ffn_gate_exps.weight"], "mtp_experts")

    def test_sizes_and_layer_kinds(self):
        m = self.model
        self.assertEqual(m.bytes_of("head"), 4 * MIB)
        self.assertEqual(m.bytes_of("experts"), 4 * 6 * MIB)
        self.assertEqual(VP.layer_kinds(m), {0: "linear", 1: "linear", 2: "linear", 3: "full"})

    def test_attention_cache_and_recurrent_state(self):
        kinds = VP.layer_kinds(self.model)
        # one full layer x 2 KV heads x (32 + 32) x 2 bytes
        self.assertEqual(VP.kv_bytes_per_token(self.model, kinds, "f16"), 256)
        # 3 GDN layers x (16 x 8 x 4 + (16 + 2 x 2 x 8) x 3 x 4)
        self.assertEqual(VP.recurrent_state_bytes(self.model, kinds), 3 * (512 + 576))

    def test_a_tensor_larger_than_its_room_is_refused(self):
        tensors = tiny_model_tensors()
        data = bytearray(gguf_bytes(METADATA, tensors))
        g = GGUFFile.from_fileobj(io.BytesIO(bytes(data)), "x.gguf")
        with self.assertRaises(ValueError):
            VP.tensor_bytes(g, g.data_start + 1024)   # the file ends long before its tensors do


class Placement(unittest.TestCase):
    def setUp(self):
        self.model, _ = tiny_model()

    def test_a_roomy_card_holds_everything_and_caches_experts(self):
        plan = VP.make_plan(self.model, args_for(64))
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.gpu_layers, [0, 1, 2, 3])
        self.assertTrue(plan.mtp_on_gpu)
        self.assertEqual(plan.head_rows_gpu, VOCAB)
        self.assertGreater(plan.slots, 0)
        self.assertEqual(plan.slot_bytes, int(1.5 * MIB))
        self.assertGreaterEqual(plan.free_after, 0)

    def test_a_tight_card_puts_whole_tail_layers_on_the_host_then_splits_the_head(self):
        plan = VP.make_plan(self.model, args_for(6, mtp="off"))
        self.assertEqual(plan.gpu_layers, [0, 1])
        self.assertEqual(plan.cpu_layers, [2, 3])
        self.assertFalse(plan.mtp_on_gpu)
        self.assertGreater(plan.head_rows_gpu, 0)
        self.assertLess(plan.head_rows_gpu, VOCAB)
        self.assertEqual(plan.slots, 0)          # no expert cache while the head is split
        self.assertGreaterEqual(plan.free_after, 0)

    def test_fixed_allocations_over_the_card_are_not_feasible(self):
        plan = VP.make_plan(self.model, args_for(1, stream_mib=4))
        self.assertFalse(plan.feasible)
        self.assertIn("over the budget", plan.reason)

    def test_decode_adds_card_and_host_times_and_beats_the_cpu_alone(self):
        args = args_for(64)
        plan = VP.make_plan(self.model, args)
        tr = VP.decode_traffic(self.model, plan, args)
        self.assertEqual(tr.expert_hit, 1.0)                  # every expert fits in the cache here
        # with no window on the card, the host reads only the attention cache: 16384 tokens x 256 bytes
        self.assertEqual(tr.kv_host, 16384 * 256)
        self.assertAlmostEqual(tr.cpu, tr.kv_host)
        self.assertLess(tr.seconds, tr.cpu_only_seconds)
        tight = args_for(6, mtp="off")
        tr2 = VP.decode_traffic(self.model, VP.make_plan(self.model, tight), tight)
        self.assertGreater(tr2.cpu, 0)
        self.assertGreater(tr2.head_cpu, 0)

    def test_cpu_experts_take_their_compute_time_capped_by_the_host_bandwidth(self):
        args = args_for(64)
        self.assertGreater(VP.make_plan(self.model, args).slots, 0)
        args.no_gpu_experts = True
        plan = VP.make_plan(self.model, args)
        self.assertEqual(plan.slots, 0)                       # --no-gpu-experts: no expert cache
        experts = self.model.n_used * sum(plan.expert_blob.values())
        slow = VP.parse_args(["tiny.gguf", "--cpu-other-gbs", "0.5", "--threads", "2"])
        self.assertAlmostEqual(VP.cpu_expert_seconds(self.model, plan, slow, 1.0), experts / (0.5e9 * 2))
        fast = VP.parse_args(["tiny.gguf", "--cpu-other-gbs", "1000", "--cpu-gbs", "10", "--cpu-eff", "0.5"])
        self.assertAlmostEqual(VP.cpu_expert_seconds(self.model, plan, fast, 1.0), experts / 5e9)
        typed = VP.parse_args(["tiny.gguf", "--cpu-other-gbs", "0.5", "--threads", "2",
                               "--cpu-type-gbs", "F16=1.0"])                  # the tiny model's experts
        self.assertAlmostEqual(VP.cpu_expert_seconds(self.model, plan, typed, 1.0), experts / (1.0e9 * 2))
        tr = VP.decode_traffic(self.model, plan, args)
        self.assertAlmostEqual(tr.layer_s, len(plan.expert_blob) * VP.LAYER_US * 1e-6)

    def test_requantized_dense_shrinks_only_dense_matrices(self):
        model, before, after = VP.requantize_dense(self.model, "Q6_K")
        qkv = next(t for t in model.tensors if t.name == "blk.0.attn_qkv.weight")
        self.assertEqual(qkv.nbytes, HIDDEN * 512 // 256 * 210)          # F16 -> Q6_K blocks
        self.assertEqual(qkv.type_name, "F16>Q6_K")
        router = next(t for t in model.tensors if t.name == "blk.0.ffn_gate_inp.weight")
        self.assertEqual(router.type_name, "F32")                         # routers and norms stay
        eh_proj = next(t for t in model.tensors if t.name == "blk.4.nextn.eh_proj.weight")
        self.assertEqual(eh_proj.type_name, "F16")                        # the engine leaves the draft's own as it is
        self.assertEqual(model.bytes_of("experts"), self.model.bytes_of("experts"))
        self.assertEqual(model.bytes_of("head"), self.model.bytes_of("head"))
        self.assertLess(after, before)
        self.assertEqual(after, model.bytes_of("dense"))

    def test_report_and_json_render(self):
        args = args_for(64)
        plan = VP.make_plan(self.model, args)
        tr = VP.decode_traffic(self.model, plan, args)
        ram = VP.host_ram(self.model, plan, args)
        text = VP.report(self.model, plan, tr, ram, args)
        self.assertIn("# VRAM plan: tiny", text)
        self.assertIn("ms a token =", text)
        js = VP.to_json(self.model, plan, tr, ram)
        self.assertEqual(js["model"]["n_trunk"], 4)
        self.assertEqual(js["plan"]["gpu_layers"], [0, 1, 2, 3])


class DenseQ6(unittest.TestCase):
    """--dense-q6-mib on the shapes of the two models' files.  At 62 and 19 MiB the lines are the ones
    strata-fourgbvram printed on the ML350 (docs/BENCH-2GB.md, Appendix AH)."""

    def model(self, qwen4: bool) -> VP.Model:
        shapes = {"ffn_gate_shexp.weight": [2048, 512], "ffn_up_shexp.weight": [2048, 512],
                  "ffn_down_shexp.weight": [512, 2048], "hc_attn_up.weight": [512, 8192]}
        gdn = {"attn_qkv_gate.weight": [2048, 12288]} if qwen4 else {"attn_qkv.weight": [2048, 8192],
                                                                     "attn_gate.weight": [2048, 4096]}
        gdn["ssm_out.weight"] = [4096, 2048]
        full = {"attn_q.weight": [2048, 8192], "attn_k.weight": [2048, 512], "attn_v.weight": [2048, 512],
                "attn_output.weight": [4096, 2048]}
        tensors = []
        for il in range(41):     # 30 GDN layers, 10 of attention, and the draft's block, which has attention
            for part, shape in {**shapes, **(full if il % 4 == 3 or il == 40 else gdn)}.items():
                tensors.append(VP.Tensor(f"blk.{il}.{part}", "Q8_0", shape, shape[0] * shape[1] // 32 * 34,
                                         "mtp_dense" if il == 40 else "dense", il))
        meta = {"m.embedding_length": 2048,
                "m.ssm.inner_size": 4096, "m.ssm.group_count": 16, "m.ssm.state_size": 128}
        return VP.Model("m", meta, tensors, 41, 40, 256, 8, [], [])

    def test_the_smallest_matrices_get_q6_k_within_the_budget(self):
        for qwen4, mib, line in ((True, 62, "180 of 250 dense matrices in Q6_K, 61.1 MiB more"),
                                 (False, 19, "140 of 250 dense matrices in Q6_K, 18.6 MiB more"),
                                 (True, 18, "135 of 250 dense matrices in Q6_K, 17.9 MiB more"),
                                 (True, 200, "250 of 250 dense matrices in Q6_K, 178.0 MiB more")):
            model = self.model(qwen4)
            plain, _, q5 = VP.requantize_dense(model, "Q5_K")
            mixed, _, q6 = VP.requantize_dense(model, "Q5_K", mib)
            self.assertEqual(mixed.warnings, [f"--dense-q6-mib {mib}: {line}"])
            self.assertEqual(plain.warnings, [])
            self.assertAlmostEqual((q6 - q5) / MIB, float(line.split(", ")[1].split()[0]), delta=0.05)
            self.assertEqual(mixed.bytes_of("mtp_dense"), plain.bytes_of("mtp_dense"))   # the draft's stay in Q5_K

    def test_of_two_as_large_the_one_that_writes_to_the_width_comes_first(self):
        types = {t.name: t.type_name for t in VP.requantize_dense(self.model(True), "Q5_K", 62)[0].tensors}
        self.assertEqual(types["blk.0.ssm_out.weight"], "Q8_0>Q6_K")            # 4096 x 2048
        self.assertEqual(types["blk.3.attn_output.weight"], "Q8_0>Q6_K")
        self.assertEqual(types["blk.0.attn_qkv_gate.weight"], "Q8_0>Q5_K")      # its gate is as large, 2048 x 4096
        self.assertEqual(types["blk.0.hc_attn_up.weight"], "Q8_0")              # Qwen4's hyper-connections stay
        types = {t.name: t.type_name for t in VP.requantize_dense(self.model(True), "Q5_K", 64)[0].tensors}
        self.assertEqual(types["blk.0.attn_qkv_gate.weight"], "Q8_0>Q5_K+Q6_K")

    def test_it_needs_q5_k(self):
        args = args_for(64, dense_type="Q5_K", dense_q6_mib=62)
        self.assertEqual(args.dense_q6_mib, 62)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            args_for(64, dense_type="Q6_K", dense_q6_mib=62)


class SparseAttention(unittest.TestCase):
    """Qwen4's full layers read top_k cache rows a query, and scan indexer keys kept on the card."""

    def setUp(self):
        meta = dict(METADATA)
        meta["qwen35moe.attention.indexer.top_k"] = 8
        meta["qwen35moe.attention.compress_ratios"] = [0, 0, 0, 4, 0]
        tensors = tiny_model_tensors() + [("blk.3.indexer.k_proj.weight", [HIDDEN, 128], F16)]
        server = FakeServer(gguf_bytes(meta, tensors))
        self.model = VP.build_model([VP.open_shard("https://example.invalid/s.gguf", None, fetch=server)])

    def test_indexer_keys_are_compressed_by_the_layer_ratio(self):
        kinds = VP.layer_kinds(self.model)
        idx, note = VP.indexer_bytes_per_token(self.model, kinds)
        self.assertEqual(idx, 128 * 2 / 4)
        self.assertIn("1 per [4] tokens", note)

    def test_a_query_reads_top_k_rows_not_the_whole_context(self):
        kinds = VP.layer_kinds(self.model)
        card, host, taken = VP.attention_reads(self.model, kinds, args_for(64))   # no window on the card
        self.assertEqual(host, 256 * 8)                  # 8 rows of 256 bytes, all on the host
        self.assertEqual(card, 64 * 16384)               # every indexer key, on the card
        self.assertEqual(taken, 64 * 16384)
        card, host, _ = VP.attention_reads(self.model, kinds, args_for(64, kv_window=8192))
        self.assertEqual(host, 256 * 8 / 2)              # half the context is in the window


if __name__ == "__main__":
    unittest.main()
