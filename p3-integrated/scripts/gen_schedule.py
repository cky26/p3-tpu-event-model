#!/usr/bin/env python3
"""
gen_schedule.py — generate sP3 schedule YAML for any model.

This is the Python equivalent of llama_schedule.cpp's Builder pattern.
It mirrors the same building blocks (staged_gemm, rmsnorm, attention, mlp)
but lets you assemble them for any model without writing C++.

Usage:
    python3 scripts/gen_schedule.py --model bert   --out schedules/bert.yaml
    python3 scripts/gen_schedule.py --model gpt2   --out schedules/gpt2.yaml
    python3 scripts/gen_schedule.py --model mlp    --out schedules/mlp.yaml
    python3 scripts/gen_schedule.py --model resnet --out schedules/resnet.yaml

Then run the simulator:
    ./build/apps/sim_main --config configs/default.yaml \
                          --schedule schedules/bert.yaml --no-trace

To add your own model:
    1. Write a function  build_mymodel(b: Builder, cfg: dict) -> int
       that calls b.linear(), b.layernorm(), b.attention(), etc.
    2. Add it to MODELS at the bottom of this file.
    3. Run with  --model mymodel
"""

import argparse
import math
import yaml
import sys


# ─────────────────────────────────────────────────────────────────────────────
# Builder
#
# Python mirror of src/schedule/builder.h.
# Emits instruction dicts that serialize to the schedule YAML format.
# ─────────────────────────────────────────────────────────────────────────────

class Builder:
    def __init__(self, tile_rows=256, tile_cols=256, dtype_bytes=2):
        self.instructions = []
        self._next_id     = 0
        self.tile_rows    = tile_rows   # match hw systolic.rows
        self.tile_cols    = tile_cols   # match hw systolic.cols
        self.dtype_bytes  = dtype_bytes # 2 = BF16/FP16, 1 = FP8, 4 = FP32

    def _add(self, op, unit, label, params=None, deps=None):
        iid = self._next_id
        self._next_id += 1
        inst = {"id": iid, "op": op, "unit": unit, "label": label}
        if params:
            inst["params"] = params
        if deps:
            inst["depends_on"] = list(deps)
        self.instructions.append(inst)
        return iid

    def to_yaml(self):
        return yaml.dump({"schedule": self.instructions},
                         default_flow_style=False, sort_keys=False)

    # ── Primitives ────────────────────────────────────────────────────────

    def dma_load(self, src, dst, rows, cols, deps=(), label="dma_load"):
        return self._add("dma_load", "dma", label,
                         {"source": src, "destination": dst,
                          "rows": int(rows), "cols": int(cols)},
                         deps)

    def dma_stage(self, src, dst, rows, cols, deps=(), label="dma_stage"):
        return self._add("dma_stage", "dma", label,
                         {"source": src, "destination": dst,
                          "rows": int(rows), "cols": int(cols)},
                         deps)

    def gemm(self, M, K, N, src_a, src_b, dst, deps=(), label="gemm"):
        return self._add("gemm", "systolic", label,
                         {"M": int(M), "K": int(K), "N": int(N),
                          "source_a": src_a, "source_b": src_b,
                          "destination": dst},
                         deps)

    def vec(self, op, rows, cols, deps=(), label=None, **kwargs):
        params = {"rows": int(rows), "cols": int(cols)}
        params.update({k: v for k, v in kwargs.items() if v is not None})
        return self._add(op, "vector_core", label or op, params, deps)

    def access(self, op, rows, cols, src, dst, deps=(), label=None):
        return self._add(op, "access_core", label or op,
                         {"source": src, "destination": dst,
                          "rows": int(rows), "cols": int(cols)},
                         deps)

    # ── Composite building blocks ─────────────────────────────────────────
    # These mirror append_staged_gemm, append_rmsnorm, etc. from llama_schedule.cpp

    def linear(self, tag, M, K, N, src_act, hbm_weight, deps=()):
        """
        Tiled weight-stationary linear layer.
        HBM weight → IBUF → stage → GEMM → OBUF tile → assemble output.
        Returns id of the final output-assembly instruction.
        """
        tr = math.ceil(M / self.tile_rows)
        tc = math.ceil(N / self.tile_cols)
        tile_outs = []

        for rt in range(tr):
            rows = min(self.tile_rows, M - rt * self.tile_rows)
            a_buf  = f"ibuf.{tag}.A.r{rt}"
            a_copy = self.access("sram_copy", rows, K, src_act, a_buf,
                                 deps, label=f"{tag} act tile r{rt}")
            a_stg  = self.dma_stage(a_buf, f"sa.{tag}.A.r{rt}", rows, K,
                                    [a_copy], label=f"{tag} act stage r{rt}")

            for ct in range(tc):
                cols   = min(self.tile_cols, N - ct * self.tile_cols)
                ttag   = f"{tag}.r{rt}.c{ct}"
                w_buf  = f"ibuf.{ttag}.W"
                c_buf  = f"obuf.{ttag}.C"
                w_load = self.dma_load(
                    f"HBM.{hbm_weight}[{rt*self.tile_rows}:{rt*self.tile_rows+rows},"
                    f"{ct*self.tile_cols}:{ct*self.tile_cols+cols}]",
                    w_buf, K, cols, deps, label=f"{tag} weight tile c{ct}")
                w_stg  = self.dma_stage(w_buf, f"sa.{ttag}.B", K, cols,
                                        [w_load], label=f"{tag} weight stage c{ct}")
                g      = self.gemm(rows, K, cols,
                                   f"sa.{tag}.A.r{rt}", f"sa.{ttag}.B", c_buf,
                                   [a_stg, w_stg], label=f"{tag} gemm r{rt}c{ct}")
                tile_outs.append(g)

        # Assemble tiles into contiguous output
        out_buf = f"obuf.{tag}.out"
        return self.access("sram_copy", M, N,
                           f"obuf.{tag}.*.C", out_buf, tile_outs,
                           label=f"{tag} output assemble")

    def layernorm(self, tag, rows, cols, src, dst, deps=()):
        """LayerNorm / RMSNorm: square → row-reduce → rsqrt → scale."""
        sq   = self.vec("square",        rows, cols, deps,  label=f"{tag} sq",    source=src)
        rr   = self.vec("row_reduce_sum",rows, cols, [sq],  label=f"{tag} rsum")
        eps  = self.vec("add_epsilon",   rows, 1,    [rr],  label=f"{tag} eps")
        rs   = self.vec("rsqrt",         rows, 1,    [eps], label=f"{tag} rsqrt")
        return self.vec("norm_scale",    rows, cols, [sq, rs],
                        label=f"{tag} norm_scale",
                        source=src, destination=dst,
                        source_scale=f"obuf.{tag}.rsqrt")

    def gelu(self, tag, rows, cols, src, dst, deps=()):
        """GELU approximation — modeled as silu (same unit, same passes)."""
        return self.vec("silu", rows, cols, deps,
                        label=f"{tag} gelu", source=src, destination=dst)

    def attention_block(self, tag, seq, num_heads, head_dim, src, causal=False):
        """
        Multi-head attention block.
        Causal=False → BERT-style (no mask).
        Causal=True  → GPT-style (causal mask on diagonal tiles).
        Returns id of the output-projection output.
        """
        hidden = num_heads * head_dim
        deps   = []

        # QKV projections
        q = self.linear(f"{tag}.Q", seq, hidden, hidden, src, f"{tag}.W_Q")
        k = self.linear(f"{tag}.K", seq, hidden, hidden, src, f"{tag}.W_K")
        v = self.linear(f"{tag}.V", seq, hidden, hidden, src, f"{tag}.W_V")

        # Per-head tiled attention
        head_outs = []
        for h in range(num_heads):
            htag = f"{tag}.h{h}"
            # QK^T
            qk = self.gemm(seq, head_dim, seq,
                           f"obuf.{tag}.Q.h{h}", f"obuf.{tag}.K.h{h}",
                           f"obuf.{htag}.S", [q, k], label=f"{htag} QK^T")
            sc = self.vec("scale", seq, seq, [qk],
                          label=f"{htag} scale", source=f"obuf.{htag}.S")
            if causal:
                cm = self.vec("causal_mask", seq, seq, [sc], label=f"{htag} mask")
                rm = self.vec("rowmax",   seq, seq, [cm], label=f"{htag} rowmax")
            else:
                rm = self.vec("rowmax",   seq, seq, [sc], label=f"{htag} rowmax")
            ex = self.vec("exp_shift", seq, seq, [rm], label=f"{htag} exp")
            rs = self.vec("row_reduce_sum", seq, seq, [ex], label=f"{htag} rowsum")
            nz = self.vec("normalize", seq, seq, [ex, rs], label=f"{htag} softmax")
            # PV
            pv = self.gemm(seq, seq, head_dim,
                           f"obuf.{htag}.P", f"obuf.{tag}.V.h{h}",
                           f"obuf.{htag}.O", [nz, v], label=f"{htag} PV")
            head_outs.append(pv)

        # Merge heads + output projection
        merge = self.vec("attention_merge", seq, hidden, head_outs,
                         label=f"{tag} merge heads",
                         source=f"obuf.{tag}.heads", destination=f"obuf.{tag}.merged",
                         num_q_heads=num_heads, head_dim=head_dim)
        return self.linear(f"{tag}.out", seq, hidden, hidden,
                           f"obuf.{tag}.merged", f"{tag}.W_O", [merge])

    def ffn_mlp(self, tag, seq, hidden, intermediate, src, activation="gelu"):
        """Feed-forward / MLP block: up-project → activation → down-project."""
        up   = self.linear(f"{tag}.up",   seq, hidden, intermediate, src, f"{tag}.W_up")
        act  = (self.gelu if activation == "gelu" else
                lambda t, r, c, s, d, dep: self.vec("silu", r, c, dep,
                    label=f"{t} act", source=s, destination=d))(
                f"{tag}.act", seq, intermediate,
                f"obuf.{tag}.up.out", f"obuf.{tag}.act.out", [up])
        return self.linear(f"{tag}.down", seq, intermediate, hidden,
                           f"obuf.{tag}.act.out", f"{tag}.W_down", [act])


# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# Each function takes a Builder and a config dict, builds the schedule,
# and returns the id of the final instruction.
# ─────────────────────────────────────────────────────────────────────────────

def build_mlp(b: Builder, cfg: dict) -> int:
    """Simple N-layer MLP: linear → gelu → linear × layers."""
    hidden = cfg.get("hidden", 4096)
    layers = cfg.get("layers", 4)
    seq    = cfg.get("batch",  1)     # seq=1 for batch inference

    # Token embedding load
    prev = b.dma_load("HBM.embed", "ibuf.embed", seq, hidden,
                      label="load embedding")
    for i in range(layers):
        norm = b.layernorm(f"ln{i}", seq, hidden,
                           "ibuf.embed" if i==0 else f"obuf.l{i-1}.out",
                           f"obuf.ln{i}.out", [prev])
        prev = b.linear(f"l{i}", seq, hidden, hidden,
                        f"obuf.ln{i}.out", f"W{i}", [norm])
        if i < layers - 1:
            prev = b.gelu(f"act{i}", seq, hidden,
                          f"obuf.l{i}.out", f"obuf.act{i}.out", [prev])
    return prev


def build_bert_encoder(b: Builder, cfg: dict) -> int:
    """BERT encoder: stack of [LayerNorm → Attention → residual → LayerNorm → FFN → residual]."""
    hidden       = cfg.get("hidden",       768)
    num_heads    = cfg.get("num_heads",     12)
    head_dim     = hidden // num_heads
    intermediate = cfg.get("intermediate", 3072)
    seq          = cfg.get("seq",          512)
    num_layers   = cfg.get("num_layers",     6)

    prev = b.dma_load("HBM.embed", "ibuf.embed", seq, hidden, label="load embeddings")

    for i in range(num_layers):
        tag  = f"L{i}"
        # Self-attention sub-layer
        ln1  = b.layernorm(f"{tag}.ln1", seq, hidden,
                           f"ibuf.embed" if i==0 else f"obuf.L{i-1}.out",
                           f"obuf.{tag}.ln1.out", [prev])
        attn = b.attention_block(tag, seq, num_heads, head_dim,
                                 f"obuf.{tag}.ln1.out", causal=False)  # ← no causal mask = BERT
        res1 = b.vec("residual_add", seq, hidden, [ln1, attn],
                     label=f"{tag} residual 1")
        # FFN sub-layer
        ln2  = b.layernorm(f"{tag}.ln2", seq, hidden,
                           f"obuf.{tag}.ln1.out", f"obuf.{tag}.ln2.out", [res1])
        ffn  = b.ffn_mlp(tag, seq, hidden, intermediate, f"obuf.{tag}.ln2.out",
                         activation="gelu")  # BERT uses GELU, not SwiGLU
        prev = b.vec("residual_add", seq, hidden, [ln2, ffn],
                     label=f"{tag} residual 2")

    return prev


def build_gpt2_block(b: Builder, cfg: dict) -> int:
    """
    GPT-2 decoder block: LayerNorm → CausalSelfAttention → residual → LayerNorm → FFN → residual.
    Difference from BERT: causal=True in attention.
    """
    hidden       = cfg.get("hidden",       1600)
    num_heads    = cfg.get("num_heads",      25)
    head_dim     = hidden // num_heads
    intermediate = cfg.get("intermediate", 6400)
    seq          = cfg.get("seq",          1024)
    num_layers   = cfg.get("num_layers",     2)   # default: just 2 blocks for quick test

    prev = b.dma_load("HBM.embed", "ibuf.embed", seq, hidden, label="load embeddings")

    for i in range(num_layers):
        tag  = f"L{i}"
        ln1  = b.layernorm(f"{tag}.ln1", seq, hidden,
                           "ibuf.embed" if i==0 else f"obuf.L{i-1}.out",
                           f"obuf.{tag}.ln1.out", [prev])
        attn = b.attention_block(tag, seq, num_heads, head_dim,
                                 f"obuf.{tag}.ln1.out", causal=True)  # ← causal = GPT
        res1 = b.vec("residual_add", seq, hidden, [ln1, attn], label=f"{tag} res1")
        ln2  = b.layernorm(f"{tag}.ln2", seq, hidden,
                           f"obuf.{tag}.ln1.out", f"obuf.{tag}.ln2.out", [res1])
        ffn  = b.ffn_mlp(tag, seq, hidden, intermediate, f"obuf.{tag}.ln2.out",
                         activation="gelu")
        prev = b.vec("residual_add", seq, hidden, [ln2, ffn], label=f"{tag} res2")

    return prev


def build_resnet_block(b: Builder, cfg: dict) -> int:
    """
    ResNet bottleneck block via im2col: conv = im2col (access_core) + GEMM (systolic).
    Filters modeled as K×K spatial convolution over C channels → C_out output channels.
    """
    C        = cfg.get("channels",    256)
    C_out    = cfg.get("out_channels", 256)
    H = W    = cfg.get("spatial",      56)  # input spatial dim
    K        = cfg.get("kernel",        3)  # conv kernel size
    batch    = cfg.get("batch",         1)

    # im2col: reshape input patches HW × K²C for GEMM
    # Each output position attends to K×K×C input elements
    M = batch * H * W           # output positions
    Ki = K * K * C              # im2col K dimension
    N = C_out

    prev = b.dma_load("HBM.input", "ibuf.input", M, Ki, label="load input (im2col)")
    # Conv1 (1×1 reduce)
    c1 = b.linear("conv1", M, C, C // 4, "ibuf.input", "W_conv1", [prev])
    n1 = b.layernorm("bn1", M, C // 4, "obuf.conv1.out", "obuf.bn1.out", [c1])
    a1 = b.vec("silu", M, C // 4, [n1], label="relu1")
    # Conv2 (3×3 main)
    c2 = b.linear("conv2", M, C // 4, C // 4, "obuf.bn1.out", "W_conv2", [a1])
    n2 = b.layernorm("bn2", M, C // 4, "obuf.conv2.out", "obuf.bn2.out", [c2])
    a2 = b.vec("silu", M, C // 4, [n2], label="relu2")
    # Conv3 (1×1 expand)
    c3 = b.linear("conv3", M, C // 4, C_out, "obuf.bn2.out", "W_conv3", [a2])
    n3 = b.layernorm("bn3", M, C_out, "obuf.conv3.out", "obuf.bn3.out", [c3])
    # Residual (shortcut)
    sc = b.linear("shortcut", M, C, C_out, "ibuf.input", "W_shortcut", [prev]) if C != C_out else prev
    return b.vec("residual_add", M, C_out, [n3, sc], label="residual add")


# ─────────────────────────────────────────────────────────────────────────────
# Registry — add your model here
# ─────────────────────────────────────────────────────────────────────────────

MODELS = {
    "mlp":          build_mlp,
    "bert":         build_bert_encoder,
    "gpt2":         build_gpt2_block,
    "resnet":       build_resnet_block,
}

DEFAULT_CFG = {
    "mlp":    {"hidden": 4096, "layers": 4, "batch": 1},
    "bert":   {"hidden": 768,  "num_heads": 12, "intermediate": 3072,
               "seq": 512, "num_layers": 6},
    "gpt2":   {"hidden": 1600, "num_heads": 25, "intermediate": 6400,
               "seq": 1024, "num_layers": 2},
    "resnet": {"channels": 256, "out_channels": 256, "spatial": 56,
               "kernel": 3, "batch": 1},
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate sP3 schedule YAML for any model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 scripts/gen_schedule.py --model bert --out schedules/bert.yaml
  python3 scripts/gen_schedule.py --model gpt2 --hidden 768 --num_heads 12 --num_layers 1
  python3 scripts/gen_schedule.py --model mlp  --hidden 2048 --layers 6 --batch 4
  python3 scripts/gen_schedule.py --model resnet --channels 512 --spatial 28

  Then run:
  ./build/apps/sim_main --config configs/default.yaml \\
                         --schedule schedules/bert.yaml --no-trace
""")
    parser.add_argument("--model",    required=True, choices=list(MODELS),
                        help="Model architecture to generate")
    parser.add_argument("--out",      default="-",
                        help="Output YAML path (- = stdout)")
    parser.add_argument("--tile_rows",  type=int, default=256,
                        help="HW systolic rows (match configs/default.yaml)")
    parser.add_argument("--tile_cols",  type=int, default=256)
    parser.add_argument("--dtype",    choices=["fp8","fp16","bf16","fp32"],
                        default="bf16")

    # Generic model params — any key=value forwarded to the model builder
    parser.add_argument("--hidden",       type=int)
    parser.add_argument("--num_heads",    type=int)
    parser.add_argument("--intermediate", type=int)
    parser.add_argument("--seq",          type=int)
    parser.add_argument("--num_layers",   type=int)
    parser.add_argument("--batch",        type=int)
    parser.add_argument("--layers",       type=int)
    parser.add_argument("--channels",     type=int)
    parser.add_argument("--out_channels", type=int)
    parser.add_argument("--spatial",      type=int)
    parser.add_argument("--kernel",       type=int)

    args = parser.parse_args()

    dtype_bytes = {"fp8": 1, "fp16": 2, "bf16": 2, "fp32": 4}[args.dtype]
    b = Builder(tile_rows=args.tile_rows, tile_cols=args.tile_cols,
                dtype_bytes=dtype_bytes)

    # Merge default config with CLI overrides
    cfg = dict(DEFAULT_CFG[args.model])
    for key in ["hidden","num_heads","intermediate","seq","num_layers",
                "batch","layers","channels","out_channels","spatial","kernel"]:
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    MODELS[args.model](b, cfg)

    out_yaml = b.to_yaml()
    print(f"# Generated by gen_schedule.py  model={args.model}  "
          f"instructions={len(b.instructions)}", file=sys.stderr)

    if args.out == "-":
        print(out_yaml)
    else:
        with open(args.out, "w") as f:
            f.write(f"# model={args.model}  instructions={len(b.instructions)}\n")
            f.write(out_yaml)
        print(f"Wrote {len(b.instructions)} instructions → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
