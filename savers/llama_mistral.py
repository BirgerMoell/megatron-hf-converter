"""
savers/llama_mistral.py — Megatron → HF saver for Llama / Mistral architecture.

Used as the --saver plugin for Megatron-LM's tools/checkpoint/convert.py. Converts
a Megatron GPT checkpoint to a LlamaForCausalLM HuggingFace model in a single step,
without requiring Megatron-Bridge.

Supported models:
  - Meta LLaMA 2, LLaMA 3, LLaMA 3.1, LLaMA 3.2 (all sizes)
  - Mistral 7B, Mixtral (dense path only)
  - Any Llama-compatible architecture (SwiGLU, RoPE, RMSNorm)

Invocation (via megatron_to_hf_no_bridge.sh or directly):
    python Megatron-LM/tools/checkpoint/convert.py \\
        --model-type    GPT \\
        --loader        megatron \\
        --saver         savers/llama_mistral.py \\
        --load-dir      /path/to/megatron/checkpoint \\
        --save-dir      /path/to/hf/output \\
        --tokenizer-dir /path/to/tokenizer \\
        --save-dtype    bf16

Adapted from https://gist.github.com/devymex/734ff89ffb7ba047de177201ba90b3d1.
"""

import os
import sys
import torch
import torch.multiprocessing as mp
import transformers
from transformers import AutoModelForCausalLM, LlamaConfig, AutoTokenizer
from pathlib import Path

# Make Megatron-LM importable when invoked as a saver plugin.
_megatron_dir = next(
    (p for p in Path(__file__).resolve().parents if "Megatron-LM" in p.name),
    None,
)
if _megatron_dir:
    sys.path.append(str(_megatron_dir))


def add_arguments(parser):
    group = parser.add_argument_group(title="Llama / Mistral saver")
    group.add_argument(
        "--tokenizer-dir", type=str, required=True,
        help="HF tokenizer ID or local path",
    )
    group.add_argument(
        "--save-dtype", choices=["fp32", "bf16", "fp16"], default="bf16",
        help="Dtype for saved weights (default: bf16)",
    )
    group.add_argument(
        "--check-hf", type=str, default="",
        help="Path to reference HF model for post-save weight verification",
    )


def save_checkpoint(queue: mp.Queue, args):
    def queue_get(name=None):
        val = queue.get()
        if val == "exit":
            print("Loader exited, exiting saver")
            exit(1)
        if name is not None and args.checking and val["name"] != name:
            val_name = val["name"]
            print(f'Unexpected message: expected "{name}", got "{val_name}". Exiting.')
            exit(1)
        if name is not None:
            print(f"received {name}", flush=True)
        return val

    md = queue_get()

    assert hasattr(md, "checkpoint_args"), "Checkpoint metadata missing checkpoint_args"
    assert md.model_type == "GPT", f"Expected GPT model type, got {md.model_type}"
    mag_conf = md.checkpoint_args

    # Resolve checkpoint dtype
    torch_dtype = torch.float32
    if mag_conf.bf16:
        assert not mag_conf.fp16, "bf16 and fp16 cannot both be set"
        torch_dtype = torch.bfloat16
    elif mag_conf.fp16:
        assert not mag_conf.bf16, "bf16 and fp16 cannot both be set"
        torch_dtype = torch.float16

    assert mag_conf.swiglu, "Expected SwiGLU activation (not found in checkpoint args)"
    assert mag_conf.rotary_percent == 1.0, \
        f"Expected rotary_percent=1.0, got {mag_conf.rotary_percent}"

    # RoPE scaling (LLaMA 3.1+ uses llama3 scaling)
    rope_scaling_conf = None
    if getattr(mag_conf, "use_rope_scaling", False):
        rope_scaling_conf = {
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        }

    tokenizer = None
    if args.tokenizer_dir:
        assert os.path.exists(args.tokenizer_dir), \
            f"Tokenizer directory not found: {args.tokenizer_dir}"
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
        tokenizer.save_pretrained(args.save_dir)

    hf_config = LlamaConfig(
        bos_token_id=tokenizer.bos_token_id if tokenizer else 1,
        eos_token_id=tokenizer.eos_token_id if tokenizer else 2,
        vocab_size=mag_conf.padded_vocab_size,
        hidden_size=mag_conf.hidden_size,
        intermediate_size=mag_conf.ffn_hidden_size,
        num_hidden_layers=mag_conf.encoder_num_layers,
        num_attention_heads=mag_conf.num_attention_heads,
        num_key_value_heads=(
            mag_conf.num_query_groups
            if mag_conf.num_query_groups > 1
            else mag_conf.num_attention_heads
        ),
        max_position_embeddings=mag_conf.max_position_embeddings,
        rms_norm_eps=mag_conf.norm_epsilon,
        tie_word_embeddings=not mag_conf.untie_embeddings_and_output_weights,
        attention_bias=mag_conf.add_bias_linear,
        torch_dtype=torch_dtype,
        rope_scaling=rope_scaling_conf,
        rope_theta=getattr(mag_conf, "rotary_base", 10000),
        model_type="llama",
        architectures=["LlamaForCausalLM"],
        transformers_version=transformers.__version__,
    )
    hf_config.save_pretrained(args.save_dir)

    state_dict = {}

    def set_hf_param(name, tensor: torch.Tensor):
        dtype = args.save_dtype
        if dtype == "bf16":
            tensor = tensor.to(torch.bfloat16)
        elif dtype == "fp16":
            tensor = tensor.to(torch.float16)
        state_dict[f"{name}.weight"] = tensor

    def reshape_qkv(param, num_splits, num_heads, head_size):
        shape = param.size()
        saved = (num_heads, num_splits, head_size) + shape[1:]
        param = param.view(*saved).transpose(1, 0).contiguous()
        return param.view(*shape).contiguous()

    def split_gqa_qkv(layer, cfg):
        parts = cfg.num_attention_heads // cfg.num_key_value_heads + 2
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        qkv = layer.view(-1, parts, head_dim, cfg.hidden_size)
        q = qkv[:, :-2].reshape(-1, cfg.hidden_size)
        kv = qkv[:, -2:].reshape(-1, cfg.hidden_size)
        q  = reshape_qkv(q,  1, cfg.num_attention_heads, head_dim)
        kv = reshape_qkv(kv, 2, cfg.num_key_value_heads, head_dim)
        k, v = kv.chunk(2)
        return q, k, v

    # Embeddings
    if hf_config.tie_word_embeddings:
        emb = queue_get("embeddings")["word embeddings"]
        set_hf_param("model.embed_tokens", emb)
        set_hf_param("lm_head", emb)
    else:
        set_hf_param("model.embed_tokens", queue_get("embeddings")["word embeddings"])

    # Transformer layers
    for i in range(hf_config.num_hidden_layers):
        msg = queue_get(f"transformer layer {i}")
        pfx = f"model.layers.{i}."
        set_hf_param(pfx + "input_layernorm",          msg["input norm weight"])
        set_hf_param(pfx + "post_attention_layernorm", msg["post norm weight"])
        set_hf_param(pfx + "mlp.gate_proj",            msg["mlp l0 weight W"])
        set_hf_param(pfx + "mlp.up_proj",              msg["mlp l0 weight V"])
        set_hf_param(pfx + "mlp.down_proj",            msg["mlp l1 weight"])
        set_hf_param(pfx + "self_attn.o_proj",         msg["dense weight"])

        qkv = msg["qkv weight"]
        if hf_config.num_key_value_heads < hf_config.num_attention_heads:
            q, k, v = split_gqa_qkv(qkv, hf_config)
        else:
            head_dim = hf_config.hidden_size // hf_config.num_attention_heads
            qkv = qkv.view(hf_config.num_attention_heads, 3, head_dim, hf_config.hidden_size)
            qkv = qkv.transpose(0, 1).reshape(3, hf_config.hidden_size, hf_config.hidden_size)
            q, k, v = qkv.chunk(3)

        set_hf_param(pfx + "self_attn.q_proj", q.squeeze(0))
        set_hf_param(pfx + "self_attn.k_proj", k.squeeze(0))
        set_hf_param(pfx + "self_attn.v_proj", v.squeeze(0))

    set_hf_param("model.norm", queue_get("final norm")["weight"])

    if not hf_config.tie_word_embeddings:
        set_hf_param("lm_head", queue_get("output layer")["weight"])

    # Optional post-save weight verification
    check_hf = getattr(args, "check_hf", "")
    if check_hf:
        print(f"Checking against reference HF model: {check_hf}")
        ref_model = AutoModelForCausalLM.from_pretrained(check_hf)
        ref_sd = ref_model.state_dict()
        assert sorted(ref_sd.keys()) == sorted(state_dict.keys()), (
            f"Key mismatch:\n"
            f"  in ref but not saved : {sorted(set(ref_sd) - set(state_dict))}\n"
            f"  in saved but not ref : {sorted(set(state_dict) - set(ref_sd))}"
        )
        mismatches = []
        for key in state_dict:
            o = ref_sd[key].float()
            c = state_dict[key].float()
            if o.shape != c.shape and c.shape[0] > o.shape[0] and c.shape[1:] == o.shape[1:]:
                c = c[: o.shape[0]]
            if not torch.allclose(o, c, atol=1e-3):
                diff = (o - c).abs()
                mismatches.append(f"  {key}: max_diff={diff.max():.3e}")
        if mismatches:
            print(f"WARNING: {len(mismatches)} tensors differ from reference:")
            for m in mismatches[:20]:
                print(m)
        else:
            print(f"Check passed: weights match {check_hf}")

    print(f"Writing model to {args.save_dir}")
    torch.save(state_dict, os.path.join(args.save_dir, "pytorch_model.bin"))
    print("Finished saving model.")
