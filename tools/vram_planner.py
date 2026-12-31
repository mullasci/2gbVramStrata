#!/usr/bin/env python3
"""VRAM placement plan for a 2 GB card, from GGUF headers only.

strata-fourgbvram puts everything but the routed experts in VRAM, and an expert cache in what is left
(src/fourgbvram/engine.hpp).  That needs 4.2-4.8 GB for Qwen3.6-35B-A3B (setup.py, "vram_beside_gb"), so a
2 GB card needs another order.  This planner ranks the weights by what a decoded token reads from them per byte
of VRAM they would take, and fills the card in that order:

  1. what the kernels need on the card: recurrent (GDN) state, an attention-cache window, scratch, the prefill
     streaming ring, and the small global tensors (output_norm)
  2. the trunk layers' dense weights (attention and GDN projections, router, shared expert, norms), a whole
     layer at a time: every token reads all of them
  3. the MTP block's dense weights (--mtp): every draft step reads them
  4. the output head, by rows: every token reads it; the rows that do not fit are computed on the CPU at the
     same time as the card computes its own
  5. routed experts, in what is left: a cached expert is read only when the router picks it (8 of 256 here)
  never: lookup tables (token_embd, per_layer_token_embd): a token reads one row, they stay in host RAM

It never reads tensor data.  A source is a local GGUF, an https URL, `hf:<repo>:<path>[@<revision>]`, or a
preset (--preset, pinned to the revisions setup.py downloads).  A remote file is read by HTTP range requests,
only as far as its header goes (a few MB), and the bytes are kept in --cache so a second run reads nothing.

    python tools/vram_planner.py --preset qwen36-ud-q3_k_m
    python tools/vram_planner.py --preset qwen4-ud-q3_k_xl --kv-type q8_0 --context 32768
    python tools/vram_planner.py --preset qwen4-ud-q4_k_m --kv-type q8_0 --dense-type Q5_K --dense-q6-mib 62
    python tools/vram_planner.py /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --json plan.json

The decode figure is a model, not a measurement: the card's reads at its bandwidth, the routed experts on the CPU
at the rate its kernels compute them a thread (arithmetic bounds them on the ML350, not the host's bandwidth), a
fixed cost a MoE layer, all added up.  Plain decoding: the MTP draft's gain is not in it.  It is there to compare
placements with each other and with the same model on the CPU alone.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import re
import sys
import urllib.request
from collections import defaultdict
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

MIB = 1024 ** 2
GIB = 1024 ** 3
GB = 10 ** 9
USER_AGENT = "gguf-header-planner/0.1"

# The routed experts' products on the CPU: GB/s of the GGUF's bytes a thread, with every thread of --threads busy.
# Measured on the ML350's Xeon E5-2640 v4 (AVX2, 10 threads, turbo clocks) by strata-fourgbvram's STRATA_CPU_PROF, the
# IQ2_XS and IQ3_XXS rows unpacked at load: the mean of 12 runs (docs/BENCH-2GB.md, Appendixes J and K).  Other types:
# --cpu-other-gbs, an assumption.  At fewer threads a thread is faster: at 5, 2.85 and 3.30, so the model is about 10%
# slow there.
CPU_EXPERT_GBS = {"IQ2_XS": 2.41, "IQ3_XXS": 2.81}
CPU_OTHER_GBS = 2.0
# What a MoE layer of a plain decoded token costs beside its products: the router's scores to the host and back,
# routing, waking the workers, the launches around it, and what the card's reads take beyond --gpu-eff.  Fitted to the
# measured plain decoding with the card's Pascal products and launches (Appendix K).  It was 69 with the first
# Pascal products alone, and 240 before them (Appendix J): the card's products read at about half its bandwidth, and this
# fixed cost held the difference.
LAYER_US = 31.0
HF_BASE = "https://huggingface.co"

# The files setup.py downloads, at the revisions it pins, with the sizes it checks.
QWEN36_REPO = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
QWEN36_REV = "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d"
QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_REV = "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"
QWEN4_TABLE = 11520258240     # shard 2 of every Qwen4 size: the same file, the PLE / n-gram table


def _qwen4(q: str, shard1: int) -> tuple[str, str, list[tuple[str, int]]]:
    return (QWEN4_REPO, QWEN4_REV, [(f"{q}/Qwen4-35B-A3B-{q}-00001-of-00002.gguf", shard1),
                                    (f"{q}/Qwen4-35B-A3B-{q}-00002-of-00002.gguf", QWEN4_TABLE)])


PRESETS: dict[str, tuple[str, str, list[tuple[str, int]]]] = {
    "qwen36-ud-q2_k_xl": (QWEN36_REPO, QWEN36_REV, [("Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf", 12574128416)]),
    "qwen36-ud-q3_k_m": (QWEN36_REPO, QWEN36_REV, [("Qwen3.6-35B-A3B-UD-Q3_K_M.gguf", 17104402720)]),
    "qwen36-ud-q4_k_m": (QWEN36_REPO, QWEN36_REV, [("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22663387424)]),
    "qwen4-ud-iq2_xs": _qwen4("UD-IQ2_XS", 12954108000),
    "qwen4-ud-q2_k_xl": _qwen4("UD-Q2_K_XL", 16161538144),
    "qwen4-ud-q3_k_xl": _qwen4("UD-Q3_K_XL", 19360743520),
    "qwen4-ud-q4_k_m": _qwen4("UD-Q4_K_M", 23664328800),
}

KV_ELEM_BYTES = {"f16": 2.0, "q8_0": 34 / 32}


# ------------------------------------------------------------------ reading headers

def http_range(url: str, start: int, end: int) -> tuple[bytes, int]:
    """Bytes start..end (inclusive) of url, and the file's size.  Refuses a server that answers with the whole
    file: these files are tens of GB."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 206:
            raise RuntimeError(f"{url}: answered {resp.status} to a range request, not 206; nothing read")
        content_range = resp.headers.get("Content-Range", "")
        m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range.strip())
        if not m or int(m.group(1)) != start:
            raise RuntimeError(f"{url}: unexpected Content-Range {content_range!r}")
        data = resp.read(end - start + 1)
    return data, int(m.group(3))


class RangeFile:
    """A read-only file over an HTTP URL that fetches only what is read, a chunk at a time, by range requests.
    With a cache directory the bytes read are kept there and a later run starts from them."""

    def __init__(self, url: str, cache_dir: pathlib.Path | None, chunk: int = 8 * MIB, limit: int = 128 * MIB,
                 fetch=http_range):
        self.url = url
        self.chunk = chunk
        self.limit = limit
        self.fetch = fetch
        self.pos = 0
        self.size: int | None = None
        self.buf = bytearray()
        self.fetched = 0
        self._head = self._meta = None
        if cache_dir is not None:
            key = hashlib.sha256(url.encode()).hexdigest()[:16]
            base = re.sub(r"[^A-Za-z0-9._-]", "_", url.rsplit("/", 1)[-1])[:80]
            self._head = cache_dir / f"{key}-{base}.head"
            self._meta = cache_dir / f"{key}-{base}.json"
            if self._head.exists() and self._meta.exists():
                meta = json.loads(self._meta.read_text(encoding="utf-8"))
                if meta.get("url") == url:
                    self.size = int(meta["size"])
                    self.buf = bytearray(self._head.read_bytes())

    def tell(self) -> int:
        return self.pos

    def read(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            self._grow(end)
        out = bytes(self.buf[self.pos:end])
        self.pos = end
        return out

    def _grow(self, end: int) -> None:
        want = max(end, len(self.buf) + self.chunk)
        if self.size is not None:
            want = min(want, self.size)
            if want < end:
                raise EOFError(f"{self.url}: read past the end of the file ({end} > {self.size})")
        if want > self.limit:
            raise RuntimeError(f"{self.url}: the header runs past {self.limit // MIB} MiB; not a GGUF header?")
        data, size = self.fetch(self.url, len(self.buf), want - 1)
        self.size = size
        self.buf += data
        self.fetched += len(data)

    def save(self) -> None:
        if self._head is None or self.size is None:
            return
        self._head.parent.mkdir(parents=True, exist_ok=True)
        self._head.write_bytes(bytes(self.buf))
        self._meta.write_text(json.dumps({"url": self.url, "size": self.size, "cached": len(self.buf)}) + "\n",
                              encoding="utf-8")


@dataclasses.dataclass
class Shard:
    label: str
    size: int
    gguf: GGUFFile
    fetched: int = 0
    expected_size: int | None = None


def source_url(source: str) -> str | None:
    """The URL a source names, or None for a local path.  hf:<repo>:<path>[@<revision>]"""
    if source.startswith(("https://", "http://")):
        return source
    if source.startswith("hf:"):
        body, _, rev = source[3:].partition("@")
        repo, sep, path = body.partition(":")
        if not sep or not path:
            raise ValueError(f"{source}: write hf:<owner>/<repo>:<path in the repo>[@<revision>]")
        return f"{HF_BASE}/{repo}/resolve/{rev or 'main'}/{path}"
    return None


def open_shard(source: str, cache_dir: pathlib.Path | None, expected_size: int | None = None,
               fetch=http_range) -> Shard:
    url = source_url(source)
    if url is None:
        path = pathlib.Path(source)
        return Shard(str(path), path.stat().st_size, GGUFFile(path), 0, expected_size)
    rf = RangeFile(url, cache_dir, fetch=fetch)
    gguf = GGUFFile.from_fileobj(rf, url.rsplit("/", 1)[-1])
    rf.save()
    return Shard(url, rf.size or 0, gguf, rf.fetched, expected_size)


# ------------------------------------------------------------------ the model

@dataclasses.dataclass
class Tensor:
    name: str
    type_name: str
    shape: list[int]
    nbytes: int
    kind: str          # lookup | head | global | dense | experts | mtp_dense | mtp_experts | mtp_head
    layer: int = -1

    @property
    def part(self) -> str:
        """The name inside its block: blk.7.attn_qkv.weight -> attn_qkv.weight"""
        return self.name.split(".", 2)[2] if self.layer >= 0 else self.name


@dataclasses.dataclass
class Model:
    arch: str
    metadata: dict[str, Any]
    tensors: list[Tensor]
    n_block: int
    n_trunk: int
    n_expert: int
    n_used: int
    shards: list[Shard]
    warnings: list[str]

    def meta(self, key: str, default=None):
        return self.metadata.get(f"{self.arch}.{key}", default)

    def of(self, kind: str) -> list[Tensor]:
        return [t for t in self.tensors if t.kind == kind]

    def bytes_of(self, kind: str) -> int:
        return sum(t.nbytes for t in self.of(kind))

    def layer_tensors(self, il: int) -> list[Tensor]:
        return [t for t in self.tensors if t.layer == il]


def tensor_bytes(g: GGUFFile, file_size: int) -> tuple[dict[str, int], list[str]]:
    """Each tensor's bytes: from its type's block geometry, checked against the room the offsets leave it; from the
    offsets where the type has no geometry here."""
    warnings: list[str] = []
    ordered = sorted(g.tensors, key=lambda t: t.offset)
    out: dict[str, int] = {}
    for i, t in enumerate(ordered):
        end = ordered[i + 1].offset if i + 1 < len(ordered) else file_size - g.data_start
        room = end - t.offset
        n = t.expected_bytes()
        if n is None:
            warnings.append(f"{t.name}: type {t.type_name} has no block geometry here; sized by its offsets")
            n = room
        elif n > room:
            raise ValueError(f"{g.path.name}: {t.name} ({t.type_name} {t.shape}) needs {n} bytes, "
                             f"its offsets leave {room}")
        elif room - n >= g.alignment and i + 1 < len(ordered):
            warnings.append(f"{t.name}: {room - n} bytes between it and the next tensor")
        out[t.name] = n
    return out, warnings


_BLK = re.compile(r"blk\.(\d+)\.(.+)")


def classify(name: str, n_trunk: int) -> tuple[str, int]:
    if name == "output.weight":
        return "head", -1
    m = _BLK.fullmatch(name)
    if m:
        il, part = int(m.group(1)), m.group(2)
        mtp = il >= n_trunk or part.startswith("nextn.")
        if "embed_tokens" in part:
            return "lookup", il
        if "_exps." in part:
            return ("mtp_experts" if mtp else "experts"), il
        if mtp and "shared_head_head" in part:
            return "mtp_head", il
        return ("mtp_dense" if mtp else "dense"), il
    if name.endswith("token_embd.weight") or "embed_tokens" in name:
        return "lookup", -1
    return "global", -1


def build_model(shards: list[Shard]) -> Model:
    metadata: dict[str, Any] = {}
    for s in reversed(shards):          # the first shard's keys win
        metadata.update(s.gguf.metadata)
    arch = metadata.get("general.architecture")
    if not arch:
        raise ValueError("no general.architecture in any shard")
    warnings: list[str] = []
    sizes: dict[str, tuple[int, GGUFFile]] = {}
    for s in shards:
        nb, w = tensor_bytes(s.gguf, s.size)
        warnings += w
        for t in s.gguf.tensors:
            if t.name in sizes:
                raise ValueError(f"{t.name} is in two shards")
            sizes[t.name] = (nb[t.name], s.gguf)
        if s.expected_size is not None and s.size != s.expected_size:
            warnings.append(f"{s.label}: {s.size} bytes, setup.py pins {s.expected_size}")

    n_block = int(metadata.get(f"{arch}.block_count", 0))
    nextn = int(metadata.get(f"{arch}.nextn_predict_layers", 0) or 0)
    if not nextn:   # a file that does not say so but carries the block anyway
        mtp_layers = {int(m.group(1)) for s in shards for t in s.gguf.tensors
                      if (m := _BLK.fullmatch(t.name)) and m.group(2).startswith("nextn.")}
        if mtp_layers:
            nextn = n_block - min(mtp_layers)
    n_trunk = n_block - nextn

    tensors = []
    for s in shards:
        for t in s.gguf.tensors:
            kind, il = classify(t.name, n_trunk)
            tensors.append(Tensor(t.name, t.type_name, list(t.shape), sizes[t.name][0], kind, il))
    return Model(arch=arch, metadata=metadata, tensors=tensors, n_block=n_block, n_trunk=n_trunk,
                 n_expert=int(metadata.get(f"{arch}.expert_count", 0) or 0),
                 n_used=int(metadata.get(f"{arch}.expert_used_count", 0) or 0),
                 shards=shards, warnings=warnings)


def layer_kinds(model: Model) -> dict[int, str]:
    """trunk layer -> 'linear' (has ssm_* tensors: GDN), 'full' (has attention q/k), or 'other'."""
    kinds: dict[int, str] = {}
    for il in range(model.n_trunk):
        parts = {t.part for t in model.layer_tensors(il)}
        if any(p.startswith("ssm_") for p in parts):
            kinds[il] = "linear"
        elif {"attn_q.weight", "attn_k.weight"} & parts:
            kinds[il] = "full"
        else:
            kinds[il] = "other"
    return kinds


def _per_layer(value, il: int):
    return value[il] if isinstance(value, list) else value


def kv_bytes_per_token(model: Model, kinds: dict[int, str], kv_type: str) -> float:
    """Attention cache a token adds, over the full-attention layers: K and V of every KV head."""
    n_head = model.meta("attention.head_count", 0)
    hidden = model.meta("embedding_length", 0)
    total = 0.0
    for il, kind in kinds.items():
        if kind != "full":
            continue
        n_kv = _per_layer(model.meta("attention.head_count_kv", 0), il)
        n_h = _per_layer(n_head, il)
        k_len = model.meta("attention.key_length", hidden // n_h if n_h else 0)
        v_len = model.meta("attention.value_length", k_len)
        total += n_kv * (k_len + v_len) * KV_ELEM_BYTES[kv_type]
    return total


def indexer_bytes_per_token(model: Model, kinds: dict[int, str]) -> tuple[float, str]:
    """Qwen4's sparse-attention indexer keeps a key per full layer for every few tokens.  Its width is read off
    indexer.k_proj, its compression off attention.compress_ratios (one per block), else counted uncompressed."""
    widths = {t.layer: t.shape[-1] for t in model.tensors
              if t.part == "indexer.k_proj.weight" and 0 <= t.layer < model.n_trunk}
    if not widths:
        return 0.0, ""
    ratios = model.meta("attention.compress_ratios")
    total = 0.0
    for il, width in widths.items():
        r = _per_layer(ratios, il) if ratios is not None else 1
        total += width * 2 / (r or 1)
    shown = sorted({_per_layer(ratios, il) for il in widths}) if ratios is not None else [1]
    note = (f"indexer keys: {sorted(set(widths.values()))} wide, fp16, 1 per {shown} tokens, all on the card"
            + ("" if ratios is not None else " (no attention.compress_ratios: counted uncompressed)"))
    return total, note


def sparse_top_k(model: Model) -> int:
    """Tokens a sparse-attention layer reads per query (Qwen4: attention.indexer.top_k); 0: dense attention."""
    return int(model.meta("attention.indexer.top_k", 0) or 0)


def attention_reads(model: Model, kinds: dict[int, str], args) -> tuple[float, float, float]:
    """(card bytes, host bytes) of attention cache a decoded token reads at a full --context, and the card bytes the
    cache takes.  Dense attention reads every row; sparse attention reads top_k rows, as likely in the window as
    outside it, and scans the indexer keys, which stay on the card."""
    kv_row = kv_bytes_per_token(model, kinds, args.kv_type)
    idx_row, _ = indexer_bytes_per_token(model, kinds)
    window = min(args.kv_window, args.context)
    top_k = sparse_top_k(model)
    rows = min(top_k, args.context) if top_k else args.context
    on_card = window / args.context if args.context else 1.0
    card = kv_row * rows * on_card + idx_row * args.context
    host = kv_row * rows * (1 - on_card)
    return card, host, kv_row * window + idx_row * args.context


BYTES_PER_ELEM = {"Q8_0": 34 / 32, "F16": 2.0, "BF16": 2.0, "Q6_K": 210 / 256, "Q5_K": 176 / 256,
                  "Q4_K": 144 / 256}

# What the engine's --dense-type quantizes again where the file has it in 8 or 16 bits (kDenseMat: Qwen35::load_layer
# and Engine::load_moe): the projections of attention and GDN, and the shared experts.  The rest stays as the file has
# it: a K-quant, the routers, and Qwen4's hyper-connections, n-gram layer and indexer.
DENSE_AGAIN = {"attn_qkv.weight", "attn_gate.weight", "attn_qkv_gate.weight", "ssm_out.weight",
               "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
               "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}


def dense_views(model: Model, t: Tensor) -> list[int]:
    """The rows of each matrix the engine makes of a dense tensor.  Qwen4 keeps a GDN layer's queries, keys and values
    in one tensor with the output's gate; the engine loads the two apart."""
    if t.part != "attn_qkv_gate.weight":
        return [t.shape[1]]
    qkv = model.meta("ssm.inner_size", 0) + 2 * model.meta("ssm.group_count", 0) * model.meta("ssm.state_size", 0)
    return [qkv, t.shape[1] - qkv]


def requantized_bytes(width: int, rows: int, target: str) -> int:
    return width * rows // 256 * round(BYTES_PER_ELEM[target] * 256)


def pick_dense_q6(model: Model, tensors: list[Tensor], q6_mib: int) -> tuple[set[tuple[str, int]], str]:
    """Which of the trunk's `tensors` --dense-q6-mib gives Q6_K instead of Q5_K, by name and rows, and the engine's line
    about it.  The rule is Engine::pick_dense_q6's: the smallest matrices first, of two as large the one that writes to
    the model's width, until the next one would take more than the budget."""
    views = [(t.name, t.shape[0], rows) for t in tensors if t.kind == "dense" for rows in dense_views(model, t)]
    hidden, taken, picked = model.meta("embedding_length", 0), 0, set()
    for name, width, rows in sorted(views, key=lambda v: (v[1] * v[2], v[2] != hidden)):
        # each matrix begins at a multiple of 256 bytes
        q6, q5 = (-(-requantized_bytes(width, rows, k) // 256) * 256 for k in ("Q6_K", "Q5_K"))
        if taken + q6 - q5 > q6_mib * MIB:
            break
        taken += q6 - q5
        picked.add((name, rows))
    return picked, (f"--dense-q6-mib {q6_mib}: {len(picked)} of {len(views)} dense matrices in Q6_K,"
                    f" {taken / MIB:.1f} MiB more")


def requantize_dense(model: Model, target: str, q6_mib: int = 0) -> tuple[Model, int, int]:
    """The model as if --dense-type `target` requantized its dense matrices at load: DENSE_AGAIN's, where their rows
    split into 256-value blocks and the target is smaller.  q6_mib: --dense-q6-mib, which goes with Q5_K.  Returns the
    model and the dense bytes before and after."""
    again = [t for t in model.tensors
             if t.kind in ("dense", "mtp_dense") and t.part in DENSE_AGAIN and len(t.shape) == 2
             and t.shape[0] % 256 == 0 and t.type_name in ("Q8_0", "F16", "BF16")
             and BYTES_PER_ELEM[t.type_name] > BYTES_PER_ELEM[target]]
    picked, notes = set(), []
    if q6_mib > 0:
        picked, note = pick_dense_q6(model, again, q6_mib)
        notes.append(note)
    new: dict[str, Tensor] = {}
    for t in again:
        types = {rows: "Q6_K" if (t.name, rows) in picked else target for rows in dense_views(model, t)}
        new[t.name] = dataclasses.replace(
            t, nbytes=sum(requantized_bytes(t.shape[0], rows, k) for rows, k in types.items()),
            type_name=f"{t.type_name}>{'+'.join(sorted(set(types.values())))}")
    out = dataclasses.replace(model, tensors=[new.get(t.name, t) for t in model.tensors],
                              warnings=notes + model.warnings)
    return out, model.bytes_of("dense"), out.bytes_of("dense")


def recurrent_state_bytes(model: Model, kinds: dict[int, str]) -> int:
    """GDN state per linear layer: d_inner x d_state fp32, plus the conv tail (d_inner + 2 groups x d_state) x
    (kernel - 1) fp32."""
    d_state = model.meta("ssm.state_size", 0)
    d_inner = model.meta("ssm.inner_size", 0)
    groups = model.meta("ssm.group_count", 0)
    d_conv = model.meta("ssm.conv_kernel", 0)
    n_linear = sum(1 for k in kinds.values() if k == "linear")
    per = d_inner * d_state * 4 + (d_inner + 2 * groups * d_state) * max(d_conv - 1, 0) * 4
    return n_linear * per


# ------------------------------------------------------------------ the plan

@dataclasses.dataclass
class Plan:
    budget: int
    fixed: dict[str, int]
    gpu_layers: list[int]
    cpu_layers: list[int]
    layer_dense: dict[int, int]
    mtp_on_gpu: bool
    mtp_dense: int
    head_rows: int
    head_rows_gpu: int
    head_row_bytes: int
    expert_blob: dict[int, int]
    slots: int
    slot_bytes: int
    free_after: int
    feasible: bool
    reason: str = ""


def make_plan(model: Model, args) -> Plan:
    kinds = layer_kinds(model)
    window = min(args.kv_window, args.context)
    _, _, kv_card = attention_reads(model, kinds, args)
    indexed = " + indexer keys" if indexer_bytes_per_token(model, kinds)[0] else ""
    fixed = {
        "recurrent state": recurrent_state_bytes(model, kinds),
        f"attention cache, {window} tokens {args.kv_type}{indexed}": int(kv_card),
        "decode scratch": args.scratch_mib * MIB,
        "prefill streaming ring": args.stream_mib * MIB,
        "global tensors": model.bytes_of("global"),
    }
    budget = (args.card_mib - args.driver_mib - args.reserve_mib) * MIB
    free = budget - sum(fixed.values())
    layer_dense = {il: sum(t.nbytes for t in model.layer_tensors(il) if t.kind == "dense")
                   for il in range(model.n_trunk)}
    expert_blob = {}
    for il in range(model.n_trunk):
        e = sum(t.nbytes for t in model.layer_tensors(il) if t.kind == "experts")
        if e and model.n_expert:
            expert_blob[il] = e // model.n_expert
    head = model.of("head")
    head_bytes = sum(t.nbytes for t in head)
    head_rows = head[0].shape[-1] if head else 0
    head_row_bytes = head_bytes // head_rows if head_rows else 0
    mtp_dense = model.bytes_of("mtp_dense")

    plan = Plan(budget=budget, fixed=fixed, gpu_layers=[], cpu_layers=[], layer_dense=layer_dense,
                mtp_on_gpu=False, mtp_dense=mtp_dense, head_rows=head_rows, head_rows_gpu=0,
                head_row_bytes=head_row_bytes, expert_blob=expert_blob, slots=0, slot_bytes=0, free_after=0,
                feasible=free >= 0)
    if free < 0:
        plan.reason = f"the fixed allocations alone are {-free / MIB:.0f} MiB over the budget"
        plan.free_after = free
        return plan

    # 2. dense layers, whole, in order; the ones that do not fit run their dense part on the host
    for il in range(model.n_trunk):
        if layer_dense[il] <= free and not plan.cpu_layers:
            plan.gpu_layers.append(il)
            free -= layer_dense[il]
        else:
            plan.cpu_layers.append(il)
    # 3. MTP dense
    use_mtp = args.mtp == "on" or (args.mtp == "auto" and mtp_dense > 0)
    if use_mtp and mtp_dense and mtp_dense <= free:
        plan.mtp_on_gpu = True
        free -= mtp_dense
    # 4. head rows
    if head_row_bytes:
        plan.head_rows_gpu = min(head_rows, free // head_row_bytes)
        free -= plan.head_rows_gpu * head_row_bytes
    # 5. expert cache (--no-gpu-experts: none, as strata-fourgbvram's small-card setting with the MTP draft)
    if expert_blob and plan.head_rows_gpu == head_rows and not args.no_gpu_experts:
        plan.slot_bytes = max(expert_blob.values())
        plan.slots = free // plan.slot_bytes
        free -= plan.slots * plan.slot_bytes
    plan.free_after = free
    return plan


@dataclasses.dataclass
class Traffic:
    gpu: float
    cpu: float
    head_gpu: float
    head_cpu: float
    experts: float
    expert_hit: float
    kv: float
    kv_host: float
    sync_s: float
    seconds: float
    cpu_only_seconds: float
    cpu_expert_s: float = 0.0   # the CPU's products of the experts the cache lacks
    layer_s: float = 0.0        # the MoE layers' fixed costs


def cpu_rates(args) -> dict[str, float]:
    """GB/s a thread of the CPU's expert products, by tensor type: the measured ones and --cpu-type-gbs."""
    rates = dict(CPU_EXPERT_GBS)
    for item in args.cpu_type_gbs or []:
        name, _, value = item.partition("=")
        rates[name.strip().upper()] = float(value)
    return rates


def cpu_expert_seconds(model: Model, plan: Plan, args, share: float) -> float:
    """The CPU's time for `share` of a token's routed experts: each tensor type at its rate a thread times
    --threads, and never faster than the host reads them (--cpu-gbs x --cpu-eff)."""
    rates = cpu_rates(args)
    compute = bytes_ = 0.0
    for il in plan.expert_blob:
        for t in model.layer_tensors(il):
            if t.kind != "experts" or not model.n_expert:
                continue
            per = model.n_used * share * t.nbytes / model.n_expert
            compute += per / (rates.get(t.type_name.upper(), args.cpu_other_gbs) * GB * args.threads)
            bytes_ += per
    return max(compute, bytes_ / (args.cpu_gbs * GB * args.cpu_eff))


def decode_traffic(model: Model, plan: Plan, args) -> Traffic:
    """Bytes a token reads on each side, and plain decoding's time from them.  The layers alternate between card
    and host, so the two times add; the head's two parts run at the same time.  The routed experts on the CPU take
    the time their products take (cpu_expert_seconds()), and every MoE layer a fixed cost (--layer-us)."""
    kinds = layer_kinds(model)
    gpu_bw = args.gpu_gbs * GB * args.gpu_eff
    cpu_bw = args.cpu_gbs * GB * args.cpu_eff
    dense_gpu = sum(plan.layer_dense[il] for il in plan.gpu_layers) + model.bytes_of("global")
    dense_cpu = sum(plan.layer_dense[il] for il in plan.cpu_layers)
    experts = sum(model.n_used * b for b in plan.expert_blob.values())
    slots_total = model.n_trunk * model.n_expert
    hit = min(1.0, plan.slots / slots_total) if slots_total else 0.0   # uniform routing: a floor on the hit rate
    kv_gpu, kv_host, _ = attention_reads(model, kinds, args)
    head_gpu = plan.head_rows_gpu * plan.head_row_bytes
    head_cpu = (plan.head_rows - plan.head_rows_gpu) * plan.head_row_bytes
    gpu = dense_gpu + experts * hit + kv_gpu
    cpu = dense_cpu + experts * (1 - hit) + kv_host
    crossings = 2 * model.n_trunk + 2 * len(plan.cpu_layers) + (2 if head_cpu else 0)
    sync_s = crossings * args.sync_us * 1e-6
    expert_s = cpu_expert_seconds(model, plan, args, 1 - hit)
    # (a layer whose experts are all on the card routes on the card: no round trip to the host)
    layer_s = len(plan.expert_blob) * args.layer_us * 1e-6 if hit < 1.0 else 0.0
    seconds = (gpu / gpu_bw + (dense_cpu + kv_host) / cpu_bw + expert_s + max(head_gpu / gpu_bw, head_cpu / cpu_bw)
               + sync_s + layer_s)
    rest = dense_gpu + dense_cpu + kv_gpu + kv_host + head_gpu + head_cpu
    return Traffic(gpu=gpu, cpu=cpu, head_gpu=head_gpu, head_cpu=head_cpu, experts=experts, expert_hit=hit,
                   kv=kv_gpu, kv_host=kv_host, sync_s=sync_s, seconds=seconds,
                   cpu_only_seconds=rest / cpu_bw + cpu_expert_seconds(model, plan, args, 1.0)
                   + len(plan.expert_blob) * args.layer_us * 1e-6,
                   cpu_expert_s=expert_s, layer_s=layer_s)


def host_ram(model: Model, plan: Plan, args) -> dict[str, float]:
    kinds = layer_kinds(model)
    kv_tok = kv_bytes_per_token(model, kinds, args.kv_type)      # the indexer keys are on the card
    window = min(args.kv_window, args.context)
    ram = {
        "routed experts outside VRAM": model.bytes_of("experts") - plan.slots * plan.slot_bytes,
        "MTP experts": model.bytes_of("mtp_experts"),
        "dense layers on the host": sum(plan.layer_dense[il] for il in plan.cpu_layers),
        "MTP dense on the host": 0 if plan.mtp_on_gpu else plan.mtp_dense,
        "head rows on the host": (plan.head_rows - plan.head_rows_gpu) * plan.head_row_bytes,
        "lookup tables": model.bytes_of("lookup") if args.lookups_in_ram else 0,
        f"attention cache beyond the window ({args.context} context)": kv_tok * max(args.context - window, 0),
        "OS and headroom": args.os_gib * GIB,
    }
    return ram


# ------------------------------------------------------------------ report

def _mib(n: float) -> str:
    return f"{n / MIB:9.1f} MiB"


def _types(ts: list[Tensor]) -> str:
    by: dict[str, int] = defaultdict(int)
    for t in ts:
        by[t.type_name] += t.nbytes
    return ", ".join(f"{k} {v / MIB:.0f}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))


def report(model: Model, plan: Plan, traffic: Traffic, ram: dict[str, float], args) -> str:
    kinds = layer_kinds(model)
    n_full = sum(1 for k in kinds.values() if k == "full")
    n_lin = sum(1 for k in kinds.values() if k == "linear")
    out: list[str] = []
    w = out.append
    w(f"# VRAM plan: {model.metadata.get('general.name', '?')}  ({model.arch})")
    for s in model.shards:
        w(f"  file  {s.label}  {s.size / GB:.2f} GB" + (f", {s.fetched / MIB:.1f} MiB read" if s.fetched else ""))
    w(f"  {model.n_trunk} trunk layers ({n_lin} linear-attention, {n_full} full-attention)"
      f" + {model.n_block - model.n_trunk} MTP;  {model.n_expert} experts, {model.n_used} used")
    w("")
    w("## Weights by kind (MiB by type)")
    order = ["dense", "head", "global", "experts", "mtp_dense", "mtp_experts", "mtp_head", "lookup"]
    for kind in order:
        ts = model.of(kind)
        if ts:
            w(f"  {kind:<12}{_mib(sum(t.nbytes for t in ts))}  {len(ts):4d} tensors  [{_types(ts)}]")
    w("")
    w("## Dense part of a trunk layer, summed over the layers (MiB by type)")
    parts: dict[str, list[Tensor]] = defaultdict(list)
    for t in model.of("dense"):
        parts[t.part].append(t)
    for part, ts in sorted(parts.items(), key=lambda kv: -sum(t.nbytes for t in kv[1])):
        w(f"  {part:<34}{_mib(sum(t.nbytes for t in ts))}  x{len(ts):<3d} [{_types(ts)}]")
    w("")
    w(f"## Card: {args.card_mib} MiB - {args.driver_mib} driver/context - {args.reserve_mib} reserve"
      f" = {plan.budget / MIB:.0f} MiB")
    for name, n in plan.fixed.items():
        w(f"  {name:<40}{_mib(n)}")
    if not plan.feasible:
        w(f"  NOT FEASIBLE: {plan.reason}")
        return "\n".join(out)
    gpu_dense = sum(plan.layer_dense[il] for il in plan.gpu_layers)
    w(f"  {'dense, %d of %d layers' % (len(plan.gpu_layers), model.n_trunk):<40}{_mib(gpu_dense)}")
    if plan.cpu_layers:
        w(f"    dense part on the host: layers {plan.cpu_layers[0]}-{plan.cpu_layers[-1]}, "
          f"{sum(plan.layer_dense[il] for il in plan.cpu_layers) / MIB:.1f} MiB")
    if plan.mtp_dense:
        w(f"  {'MTP dense' + ('' if plan.mtp_on_gpu else ' (on the host)'):<40}"
          f"{_mib(plan.mtp_dense if plan.mtp_on_gpu else 0)}")
    if plan.head_rows:
        w(f"  {'head, %d of %d rows' % (plan.head_rows_gpu, plan.head_rows):<40}"
          f"{_mib(plan.head_rows_gpu * plan.head_row_bytes)}")
    if plan.slots:
        w(f"  {'expert cache, %d slots' % plan.slots:<40}{_mib(plan.slots * plan.slot_bytes)}")
    w(f"  {'left free':<40}{_mib(plan.free_after)}")
    w("")
    w("## A decoded token, plain (a model, not a measurement)")
    w(f"  card reads  {traffic.gpu / MIB:8.1f} MiB  + head {traffic.head_gpu / MIB:.1f} MiB"
      f"   at {args.gpu_gbs:g} GB/s x {args.gpu_eff:g}")
    w(f"  host reads  {traffic.cpu / MIB:8.1f} MiB  + head {traffic.head_cpu / MIB:.1f} MiB"
      f"   at {args.cpu_gbs:g} GB/s x {args.cpu_eff:g}")
    w(f"    routed experts {traffic.experts / MIB:.1f} MiB a token, {traffic.expert_hit:.1%} from the card"
      f" (uniform routing); the CPU's products {traffic.cpu_expert_s * 1e3:.1f} ms at "
      + ", ".join(f"{k} {v:g}" for k, v in sorted(cpu_rates(args).items()))
      + f", other types {args.cpu_other_gbs:g} GB/s a thread x {args.threads} threads")
    w(f"    {len(plan.expert_blob)} MoE layers at {args.layer_us:g} us: {traffic.layer_s * 1e3:.1f} ms")
    if traffic.kv_host:
        top_k = sparse_top_k(model)
        w(f"    attention cache read from the host: {traffic.kv_host / MIB:.1f} MiB a token at {args.context} context"
          + (f" (sparse: {top_k} rows a query)" if top_k else ""))
    w(f"  crossings {traffic.sync_s * 1e3:.2f} ms;  {traffic.seconds * 1e3:.1f} ms a token ="
      f" {1 / traffic.seconds:.1f} tok/s;  the CPU alone: {1 / traffic.cpu_only_seconds:.1f} tok/s"
      f" ({traffic.cpu_only_seconds / traffic.seconds:.2f}x)")
    w("")
    w("## Prefill, a layer at a time (every expert crosses PCIe once a prompt)")
    e_total = model.bytes_of("experts")
    blob = max(plan.expert_blob.values()) if plan.expert_blob else 0
    w(f"  experts {e_total / GIB:.2f} GiB -> {e_total / (args.pcie_gbs * GB):.1f} s a prompt at"
      f" {args.pcie_gbs:g} GB/s;  one expert {blob / MIB:.2f} MiB, the ring holds"
      f" {int(args.stream_mib * MIB // blob) if blob else 0}")
    w("")
    total_ram = sum(ram.values())
    w(f"## Host RAM: {total_ram / GIB:.1f} of {args.ram_gib:g} GiB")
    for name, n in ram.items():
        if n:
            w(f"  {name:<56}{n / GIB:7.2f} GiB")
    lookups = model.bytes_of("lookup")
    if not args.lookups_in_ram and lookups:
        w(f"  (lookup tables, {lookups / GIB:.2f} GiB, read from the mapped file: --lookups-in-ram counts them)")
    notes = []
    _, idx_note = indexer_bytes_per_token(model, kinds)
    if idx_note:
        notes.append(idx_note)
    notes += model.warnings
    if notes:
        w("")
        w("## Notes")
        for n in notes[:20]:
            w(f"  - {n}")
        if len(notes) > 20:
            w(f"  - ... {len(notes) - 20} more")
    return "\n".join(out)


def to_json(model: Model, plan: Plan, traffic: Traffic, ram: dict[str, float]) -> dict:
    return {
        "model": {"name": model.metadata.get("general.name"), "arch": model.arch, "n_trunk": model.n_trunk,
                  "n_block": model.n_block, "n_expert": model.n_expert, "n_used": model.n_used,
                  "files": [{"source": s.label, "bytes": s.size} for s in model.shards]},
        "kinds": {k: model.bytes_of(k) for k in ["dense", "head", "global", "experts", "mtp_dense",
                                                  "mtp_experts", "mtp_head", "lookup"]},
        "plan": dataclasses.asdict(plan),
        "decode": dataclasses.asdict(traffic),
        "host_ram": ram,
    }


# ------------------------------------------------------------------ main

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("sources", nargs="*", help="the model's GGUF shards: paths, URLs or hf:<repo>:<path>[@rev]")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="a model setup.py downloads, at its pinned revision")
    ap.add_argument("--cache", type=pathlib.Path, default=pathlib.Path.home() / ".cache" / "strata-2gb" / "headers",
                    help="where the header bytes of remote files are kept")
    # Defaults: the GTX 1050 in the ML350 Gen9, measured with tools/card_probe.cu and tools/host_bw.cpp
    # (docs/PLAN-2GB.md, "Measured on the ML350").  The two efficiencies and the engine's own context are not.
    card = ap.add_argument_group("card")
    card.add_argument("--card-mib", type=int, default=1992,
                      help="the card's memory as CUDA sees it (GTX 1050: 1992 of nvidia-smi's 2048, measured)")
    card.add_argument("--driver-mib", type=int, default=96,
                      help="the engine's CUDA context and the desktop's share: 42 MiB for a small program's context"
                           " and 13 MiB for gnome-shell measured, the rest a margin for the engine's own modules")
    card.add_argument("--reserve-mib", type=int, default=64, help="kept free for fragmentation and allocator slack")
    card.add_argument("--scratch-mib", type=int, default=48, help="decode activations, logits, CUDA graphs")
    card.add_argument("--stream-mib", type=int, default=96, help="the ring prefill streams experts through")
    card.add_argument("--kv-window", type=int, default=4096, help="attention-cache tokens kept on the card")
    card.add_argument("--kv-type", choices=sorted(KV_ELEM_BYTES), default="f16")
    card.add_argument("--context", type=int, default=16384)
    card.add_argument("--mtp", choices=["auto", "on", "off"], default="auto")
    card.add_argument("--no-gpu-experts", action="store_true",
                      help="no expert cache: every routed expert on the CPU (the engine's small-card setting with MTP)")
    card.add_argument("--dense-type", choices=["keep", "Q6_K", "Q5_K", "Q4_K"], default="keep",
                      help="plan as if the dense Q8_0/F16/BF16 matrices were requantized to this at load")
    card.add_argument("--dense-q6-mib", type=int, default=0,
                      help="with --dense-type Q5_K, the engine's option of that name: the smallest of those matrices in"
                           " Q6_K, as many as take this many MiB more")
    speed = ap.add_argument_group("speed model (ceilings)")
    speed.add_argument("--gpu-gbs", type=float, default=105.4,
                       help="card read bandwidth (GTX 1050: 105.4 GB/s measured, of 112 on paper)")
    speed.add_argument("--gpu-eff", type=float, default=0.85,
                       help="the share of it the weight kernels reach (the GTX 1050's Pascal products: 0.84-0.97 "
                            "on the large matrices, less on the small ones)")
    speed.add_argument("--cpu-gbs", type=float, default=57.1,
                       help="host read bandwidth (E5-2640 v4, 4 x DDR4-2133: 57.1 GB/s measured at 10 threads)")
    speed.add_argument("--cpu-eff", type=float, default=0.7,
                       help="the share of it the CPU's reads reach while decoding (an assumption): a cap on the "
                            "experts' products, and the rate of the host's dense, head and attention-cache reads")
    speed.add_argument("--threads", type=int, default=10, help="CPU threads for the routed experts")
    speed.add_argument("--cpu-type-gbs", action="append", metavar="TYPE=GBS",
                       help="GB/s a thread of the CPU's expert products for a tensor type, over the measured "
                            f"{', '.join(f'{k} {v:g}' for k, v in CPU_EXPERT_GBS.items())} (repeat for several)")
    speed.add_argument("--cpu-other-gbs", type=float, default=CPU_OTHER_GBS,
                       help="the same for a type not measured (an assumption)")
    speed.add_argument("--layer-us", type=float, default=LAYER_US,
                       help="a MoE layer's fixed cost a token beside its products (fitted to the ML350)")
    speed.add_argument("--sync-us", type=float, default=5.0,
                       help="one card<->host handoff (5 us measured: an 8 KB row and back in 9.9 us)")
    speed.add_argument("--pcie-gbs", type=float, default=10.8, help="pinned host-to-card copies (10.8 GB/s measured)")
    host = ap.add_argument_group("host")
    host.add_argument("--ram-gib", type=float, default=64.0)
    host.add_argument("--os-gib", type=float, default=4.0)
    host.add_argument("--lookups-in-ram", action="store_true", help="count token_embd and the PLE table as RAM")
    ap.add_argument("--json", type=pathlib.Path)
    ap.add_argument("--sweep", action="store_true",
                    help="every preset x dense as stored / Q6_K x f16 / q8_0 cache, as a Markdown table")
    args = ap.parse_args(argv)
    if not args.sweep and bool(args.sources) == bool(args.preset):
        ap.error("give either sources or --preset (or --sweep)")
    if args.dense_q6_mib and args.dense_type != "Q5_K":
        ap.error("--dense-q6-mib needs --dense-type Q5_K")
    return args


def sweep(args) -> str:
    """Every preset, with the dense weights as stored and requantized to Q6_K, and both attention-cache types, as a
    Markdown table.  The other options apply to every row."""
    lines = ["| model | dense | cache | dense MiB | layers on card | MTP on card | head on card | expert slots"
             " | decode tok/s | CPU alone | gain |",
             "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for preset in PRESETS:
        base = load(argparse.Namespace(preset=preset, cache=args.cache, sources=[]))
        for dense in ("keep", "Q6_K"):
            model = base if dense == "keep" else requantize_dense(base, dense)[0]
            for kv in ("f16", "q8_0"):
                row = argparse.Namespace(**{**vars(args), "kv_type": kv, "dense_type": dense})
                plan = make_plan(model, row)
                cells = [preset, dense, kv, f"{model.bytes_of('dense') / MIB:.0f}"]
                if not plan.feasible:
                    lines.append("| " + " | ".join(cells + ["not feasible"] + [""] * 6) + " |")
                    continue
                tr = decode_traffic(model, plan, row)
                cells += [f"{len(plan.gpu_layers)}/{model.n_trunk}", "yes" if plan.mtp_on_gpu else "no",
                          f"{plan.head_rows_gpu / plan.head_rows:.0%}" if plan.head_rows else "-",
                          str(plan.slots), f"{1 / tr.seconds:.1f}", f"{1 / tr.cpu_only_seconds:.1f}",
                          f"{tr.cpu_only_seconds / tr.seconds:.2f}x"]
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(args) -> Model:
    if args.preset:
        repo, rev, files = PRESETS[args.preset]
        shards = [open_shard(f"hf:{repo}:{path}@{rev}", args.cache, size) for path, size in files]
    else:
        shards = [open_shard(s, args.cache) for s in args.sources]
    return build_model(shards)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.sweep:
        print(sweep(args))
        return 0
    model = load(args)
    if args.dense_type != "keep":
        model, before, after = requantize_dense(model, args.dense_type, args.dense_q6_mib)
        model.warnings.insert(0, f"dense matrices requantized to {args.dense_type} at load: {before / MIB:.1f} ->"
                                 f" {after / MIB:.1f} MiB (what that costs in quality: docs/BENCH-2GB.md)")
    plan = make_plan(model, args)
    traffic = decode_traffic(model, plan, args) if plan.feasible else None
    ram = host_ram(model, plan, args)
    if traffic is None:
        print(report(model, plan, Traffic(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1), ram, args))
        return 1
    print(report(model, plan, traffic, ram, args))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(to_json(model, plan, traffic, ram), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
