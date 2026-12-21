#!/usr/bin/env python3
"""Offline tensor-table generator for tests/next_reference.c (qwen4exp).

Parses the raw GGUF shard headers itself (no gguf package), computes every
tensor's byte offset inside the concatenated image (shards in order, each padded
with zeros to a 4096-byte multiple), validates sizes per ggml block layout and
writes a C header to stdout.

usage: next_reference_table.py DIR [--sizes s1,s2,...]
  DIR holds shard1.header .. shardN.header (raw leading bytes of each shard; a
  header file may also be a whole small shard).  Shard file sizes come from
  --sizes, else DIR/*.gguf.json HF siblings (UD-Q4_K_XL), else the GGUF rule
  (header only when no tensors, else data_offset + end of last tensor).
  If DIR/shardK.json (parsed form) exists, names/types/dims/offsets are
  cross-checked against it.
"""
import glob, json, os, struct, sys

# ggml type id -> (name, block elements, block bytes)
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
        12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 20: ("IQ4_NL", 32, 18), 30: ("BF16", 1, 2)}
PAD = 4096


class R:
    def __init__(self, b): self.b, self.p = b, 0
    def take(self, n):
        if self.p + n > len(self.b): raise EOFError("header truncated")
        v = self.b[self.p:self.p + n]; self.p += n; return v
    def u(self, fmt): return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]
    def s(self): return self.take(self.u("Q")).decode("utf-8")


SCAL = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def val(r, t):
    if t in SCAL: return r.u(SCAL[t])
    if t == 8: return r.s()
    if t == 9:
        at, n = r.u("I"), r.u("Q")
        if at in SCAL and n > 4096:  # skip big scalar arrays (token types)
            r.take(n * struct.calcsize(SCAL[at])); return ("skipped", n)
        if at == 8 and n > 64:
            for _ in range(n): r.take(r.u("Q"))
            return ("skipped", n)
        return [val(r, at) for _ in range(n)]
    raise ValueError("bad kv type %d" % t)


def parse(path):
    b = open(path, "rb").read()
    r = R(b)
    if r.take(4) != b"GGUF": raise ValueError(path + ": not GGUF")
    ver = r.u("I")
    if ver != 3: raise ValueError("GGUF version %d" % ver)
    nt, nkv = r.u("Q"), r.u("Q")
    kv = {}
    for _ in range(nkv):
        k = r.s(); kv[k] = val(r, r.u("I"))
    ts = []
    for _ in range(nt):
        name = r.s(); nd = r.u("I"); dims = [r.u("Q") for _ in range(nd)]
        ts.append((name, dims, r.u("I"), r.u("Q")))
    hdr_end = r.p
    al = kv.get("general.alignment", 32)
    data_off = (hdr_end + al - 1) // al * al
    return dict(kv=kv, tensors=ts, hdr_end=hdr_end, data_off=data_off, raw=b[:hdr_end], align=al)


def nbytes(t, dims):
    name, be, bb = GGML[t]
    n = 1
    for d in dims: n *= d
    if dims[0] % be: raise ValueError("row %d not multiple of %s block" % (dims[0], name))
    return n // be * bb


def fnv1a64(b):
    h = 0xcbf29ce484222325
    for x in b:
        h ^= x; h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def hf_sizes(d, n):
    for j in glob.glob(os.path.join(d, "*.gguf.json")):
        sib = json.load(open(j)).get("siblings", [])
        out = [s["size"] for s in sorted(sib, key=lambda s: s["rfilename"])
               if "UD-Q4_K_XL/" in s["rfilename"] and s["rfilename"].endswith(".gguf")]
        if len(out) == n: return out
    return None


def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    d = a[0]
    sizes = None
    if "--sizes" in a: sizes = [int(x) for x in a[a.index("--sizes") + 1].split(",")]
    paths = []
    k = 1
    while os.path.exists(os.path.join(d, "shard%d.header" % k)):
        paths.append(os.path.join(d, "shard%d.header" % k)); k += 1
    if not paths: sys.exit("no shardN.header in " + d)
    sh = [parse(p) for p in paths]
    if sizes is None: sizes = hf_sizes(d, len(sh))
    if sizes is None:
        sizes = []
        for s in sh:
            if not s["tensors"]: sizes.append(s["hdr_end"]); continue
            end = max(o + nbytes(t, dm) for _, dm, t, o in s["tensors"])
            sizes.append(s["data_off"] + end)
    kv = sh[0]["kv"]
    arch = kv["general.architecture"]
    if arch != "qwen4exp": raise ValueError("arch " + arch)
    base, bases = 0, []
    tens = []
    for i, s in enumerate(sh):
        bases.append(base)
        jp = os.path.join(d, "shard%d.json" % (i + 1))
        jt = {t["name"]: t for t in json.load(open(jp))["tensors"]} if os.path.exists(jp) else None
        end = s["hdr_end"] if not s["tensors"] else 0
        for name, dims, t, o in s["tensors"]:
            if t not in GGML: raise ValueError("%s: unsupported type %d" % (name, t))
            nb = nbytes(t, dims)
            if o % s["align"]: raise ValueError(name + " misaligned")
            if jt is not None:
                j = jt.pop(name)
                if (j["type"], j["dims"], j["offset"], j["bytes"]) != (GGML[t][0], dims, o, nb):
                    raise ValueError("json mismatch " + name)
            ab = base + s["data_off"] + o
            end = max(end, s["data_off"] + o + nb)
            tens.append((name, t, (dims + [1, 1])[:3], ab, nb, len(dims)))
        if jt: raise ValueError("json has extra tensors %s" % list(jt)[:3])
        if end > sizes[i]: raise ValueError("shard %d: data past file size" % (i + 1))
        base += (sizes[i] + PAD - 1) // PAD * PAD
    names = [t[0] for t in tens]
    if len(set(names)) != len(names): raise ValueError("duplicate tensor names")
    cnt = kv.get("split.tensors.count")
    if cnt is not None and cnt != len(tens): raise ValueError("split.tensors.count %d != %d" % (cnt, len(tens)))
    # overlap check
    sp = sorted((t[3], t[3] + t[4], t[0]) for t in tens)
    for x, y in zip(sp, sp[1:]):
        if y[0] < x[1]: raise ValueError("overlap %s %s" % (x[2], y[2]))

    g = lambda key, dflt=None: kv.get(arch + "." + key, dflt)
    nl = g("block_count")
    fai = g("full_attention_interval")
    cr = g("attention.compress_ratios")
    rec = [0 if (i + 1) % fai == 0 else 1 for i in range(nl)]
    ple_layers = g("ple.layers") or []
    hp = [("n_layer", nl), ("n_embd", g("embedding_length")), ("n_head", g("attention.head_count")),
          ("n_head_kv", g("attention.head_count_kv")), ("head_dim", g("attention.key_length")),
          ("rope_dim", g("rope.dimension_count")), ("n_expert", g("expert_count")),
          ("n_expert_used", g("expert_used_count")), ("n_ff_exp", g("expert_feed_forward_length")),
          ("n_ff_shexp", g("expert_shared_feed_forward_length")), ("ssm_conv", g("ssm.conv_kernel")),
          ("ssm_state", g("ssm.state_size")), ("ssm_group", g("ssm.group_count")),
          ("ssm_dt_rank", g("ssm.time_step_rank")), ("ssm_inner", g("ssm.inner_size")),
          ("hc", g("hyper_connection.count")), ("hc_lr", g("hyper_connection.low_rank")),
          ("ple_layer", ple_layers[0] if ple_layers else -1), ("ple_ngram", g("ple.ngram_size", 0)),
          ("ple_heads_per_ngram", g("ple.heads_per_ngram", 0)), ("ple_conv", g("ple.conv_kernel", 0)),
          ("ple_eos", g("ple.eos_token_id", 0)), ("ple_head_dim", g("embedding_length_per_layer_input", 0)),
          ("indexer_top_k", g("attention.indexer.top_k", 0))]
    for k2, v in hp:
        if v is None: raise ValueError("missing hparam " + k2)
    if len(ple_layers) > 1: raise ValueError("only one PLE layer supported")
    if g("rope.dimension_sections")[:3] and sum(g("rope.dimension_sections")) * 2 != g("rope.dimension_count"):
        raise ValueError("rope sections do not cover rope dims")
    fvals = [("rms_eps", g("attention.layer_norm_rms_epsilon")), ("rope_base", g("rope.freq_base"))]
    out = sys.stdout
    w = out.write
    w("/* generated by tests/next_reference_table.py from %s -- do not edit */\n" % os.path.abspath(d))
    w("#define NX_ARCH \"%s\"\n#define NX_N_SHARD %d\n#define NX_N_TENSOR %d\n" % (arch, len(sh), len(tens)))
    for k2, v in hp: w("#define NX_%s %d\n" % (k2.upper(), int(v)))
    for k2, v in fvals: w("#define NX_%s %.9g\n" % (k2.upper(), v))
    if any(cr[i] != (0 if rec[i] else cr[i]) for i in range(nl)): raise ValueError("compress ratio layout")
    w("static const unsigned char NX_RECURRENT[%d] = {%s};\n" % (nl, ",".join(map(str, rec))))
    for key, nm in (("ple.layer_multipliers", "PLE_MULT"), ("ple.head_offsets", "PLE_OFF"),
                    ("ple.head_vocab_sizes", "PLE_SIZE")):
        v = g(key) or [0]
        w("static const uint64_t NX_%s[%d] = {%s};\n" % (nm, len(v), ",".join("%dull" % x for x in v)))
    w("static const uint64_t NX_SHARD_BASE[%d] = {%s};\n" % (len(sh), ",".join("%dull" % x for x in bases)))
    w("static const uint64_t NX_SHARD_HDR_LEN[%d] = {%s};\n" % (len(sh), ",".join("%dull" % s["hdr_end"] for s in sh)))
    w("static const uint64_t NX_SHARD_HDR_FNV[%d] = {%s};\n" % (len(sh), ",".join("0x%016xull" % fnv1a64(s["raw"]) for s in sh)))
    w("static const nx_tensor NX_T[%d] = {\n" % len(tens))
    for name, t, dm, ab, nb, nd in tens:
        w("  {\"%s\", %d, {%dLL, %dLL, %dLL}, %dull, %dull},\n" % (name, t, dm[0], dm[1], dm[2], ab, nb))
    w("};\n")
    sys.stderr.write("table: %d tensors, %d shards, image end %d\n" % (len(tens), len(sh), base))


if __name__ == "__main__":
    main()
