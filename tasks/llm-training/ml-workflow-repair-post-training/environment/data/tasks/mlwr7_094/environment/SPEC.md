# Conversion specification

Compare each GGUF tensor with its corresponding safetensors tensor in the table. The tensors have the same shapes and row-major layout. For example, `[1.0, 2.0]` and `[1.0, 2.0]` match, while `[1.0, 2.0]` and `[1.0, 2.5]` do not.

| GGUF | safetensors |
|---|---|
| token_embd.weight | model.embed_tokens.weight |
| output_norm.weight | model.norm.weight |
| output.weight | lm_head.weight |
| blk.0.attn_q.weight | model.layers.0.self_attn.q_proj.weight |
| blk.0.attn_v.weight | model.layers.0.self_attn.v_proj.weight |
| blk.0.ffn_norm.weight | model.layers.0.post_attention_layernorm.weight |

`tensor-dump FILE` prints a JSON object whose keys are tensor names and whose values are nested arrays of numbers. It accepts `.gguf` and `.safetensors` files. For example, a file containing a tensor named `example` with two values can produce `{ "example": [1.0, 2.0] }`.
