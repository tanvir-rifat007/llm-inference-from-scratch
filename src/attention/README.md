# Attention Module: GQA + RoPE + KV Cache

This module implements the **attention layer** of a Llama-3-style model: the part where each token looks back at previous tokens and decides which ones matter.

**Analogy:** think of a library.
- **Q (Query)** is the question a token asks: "what am I looking for?"
- **K (Key)** is the label on each earlier token's book: "here's what I'm about."
- **V (Value)** is what's inside the book, the actual information.

A token compares its Query with every Key, decides how relevant each book is, and reads a weighted mix of the Values.

Shapes below use **Llama 3 8B numbers**: `d_model=4096`, `num_heads=32`, `num_kv_heads=8`, `head_dim=128`, and a prompt of 5 tokens.

---

## Part 1: `KvCache` (the model's memory)

```rust
pub struct KvCache { k: Tensor, v: Tensor }
```

When generating token #6, the K and V of tokens #1 to #5 haven't changed, so recomputing them would be wasted work. The cache **saves them**.

`append` concatenates the new K/V onto the end along dimension 1 (the sequence axis):

```
cache k: [1, 5, 8, 128]  +  new k: [1, 1, 8, 128]  →  [1, 6, 8, 128]
```

**Analogy:** a notebook. Each step you add one new line instead of rewriting the whole notebook.

---

## Part 2: `GqaAttention` (the weights)

| Field | Shape | Meaning |
|---|---|---|
| `wq` | `[32×128, 4096]` = `[4096, 4096]` | makes 32 Query heads |
| `wk` | `[8×128, 4096]` = `[1024, 4096]` | makes only **8** Key heads |
| `wv` | `[1024, 4096]` | makes only **8** Value heads |
| `wo` | `[4096, 4096]` | mixes heads back together |

**Why fewer K/V heads? That's GQA (Grouped-Query Attention).** There are 32 Query heads but only 8 K/V heads, so each group of `32 / 8 = 4` Query heads **shares** one K/V head.

**Analogy:** 32 students (queries) share 8 textbooks (K/V), 4 students per book. They still learn nearly as well, and the bookshelf (the KV cache) is **4× smaller**. That memory saving is the whole point.

---

## Part 3: `forward`, step by step

Input `x`: `[batch=1, seqlen=5, 4096]`, which is 5 tokens with 4096 numbers each.

### Step 1: Project to Q, K, V

```rust
let q = x.broadcast_matmul(&self.wq.t()?)?.reshape((b, seqlen, 32, 128))?;
```

Math: `Q = x · Wqᵀ`. The `.t()` is needed because the weights are stored as `[out, in]` (PyTorch layout).

- Q: `[1, 5, 4096]` is reshaped to `[1, 5, 32, 128]`, giving 32 heads of 128 dims each.
- K, V: `[1, 5, 1024]` is reshaped to `[1, 5, 8, 128]`, giving 8 heads.

### Step 2: Use the cache, if there is one

```rust
if let Some(cache) = kv_cache { let (k_full, v_full) = cache.append(&k, &v)?; ... }
```

- **Prefill** (reading the prompt): there's no cache, so it uses just these 5 tokens.
- **Decode** (generating one token at a time): `seqlen = 1`, and K/V become **all past tokens plus the new one**.

### Step 3: Repeat K/V heads to match Q

```rust
k.reshape((b, klen, 8, 1, 128)).expand((b, klen, 8, 4, 128)).reshape((b, klen, 32, 128))
```

The math needs 32 K heads to pair with 32 Q heads, so each of the 8 K heads is copied 4 times:

```
KV heads: [A, B, C, ...]  →  [A,A,A,A, B,B,B,B, C,C,C,C, ...]
```

These are the students photocopying their shared textbook.

### Step 4: Move "heads" next to "batch"

```rust
q.transpose(1, 2)  // [1, 5, 32, 128] → [1, 32, 5, 128]
```

After this, each head behaves like its own independent mini-attention, and a single matmul handles all 32 heads at once.

### Step 5: Apply RoPE (position info)

```rust
let q = apply_rope(&q, start_pos, ...);   // Q at positions start_pos..start_pos+seqlen
let k = apply_rope(&k, 0, ...);           // K covers the whole sequence 0..klen
```

On its own, attention has no notion of word order. RoPE adds it by rotating Q and K according to position (see Part 5).

### Step 6: Attention scores

```rust
let attn_scores = q.matmul(&k.transpose(2, 3)?)?.affine(scale, 0.0)?;
```

Math: **`scores = Q · Kᵀ / √d_k`**, where `√128 ≈ 11.3`.

- `[1,32,5,128] × [1,32,128,5]` gives `[1, 32, 5, 5]`.
- `score[i][j]` means "how relevant is token j to token i?" It's a dot product, so similar vectors give big numbers.
- Dividing by `√d_k` keeps the numbers from getting huge, which would make softmax too spiky.

### Step 7: Causal mask + softmax

```rust
let attn_weights = causal_softmax(&attn_scores, start_pos)?;
```

This turns scores into percentages (each row sums to 1) and **blocks the future** (see Part 4).

### Step 8: Weighted sum of Values

```rust
let attn_output = attn_weights.matmul(&v)?;   // [1,32,5,5] × [1,32,5,128] → [1,32,5,128]
```

Math: `output_i = Σ_j weight[i][j] · V_j`. Each token gets a blend of the other tokens' information, weighted by relevance.

### Step 9: Merge heads and project out

```rust
attn_output.transpose(1, 2)?.reshape((b, seqlen, 4096))?.broadcast_matmul(&self.wo.t()?)
```

This goes `[1,32,5,128]` → `[1,5,32,128]` → `[1,5,4096]` (32 heads laid side by side), then `· Woᵀ` mixes the heads together.

Output: `[1, 5, 4096]`, the same shape as the input.

---

## Part 4: `causal_softmax` (no peeking at the future)

Builds a grid comparing the row position `i` (the query) with the column position `j` (the key):

```
rows = [start_pos, ..., start_pos+seqlen-1]   (column vector)
cols = [0, 1, ..., klen-1]                    (row vector)
mask = rows < cols   →  true means j is in the future
```

For 4 tokens with `start_pos = 0` (✗ = blocked):

```
        j=0  j=1  j=2  j=3
i=0      ✓    ✗    ✗    ✗
i=1      ✓    ✓    ✗    ✗
i=2      ✓    ✓    ✓    ✗
i=3      ✓    ✓    ✓    ✓
```

Blocked spots are set to `-∞`. Because `e^(-∞) = 0`, softmax gives them **0% weight**.

**Why `start_pos` matters:** during decode, the single new token is at, say, position 5. Its row value is 5, so it may see columns 0 through 5, which is everything. Without the offset it would think it's position 0 and see only token 0.

---

## Part 5: `apply_rope` (position as rotation)

**Analogy:** each token's vector is like a set of clock hands. A token at position `p` has its hands turned by an angle proportional to `p`. When two tokens are compared with a dot product, the result depends on the **difference** of their angles, which is their **relative distance**. That's how the model knows "this word was 3 tokens ago."

**The math:**

1. Split the 128 dims into 64 pairs: (dim0, dim1), (dim2, dim3), and so on.
2. Each pair `k` gets its own speed: `freq_k = θ^(-2k/d)`, where `θ = 500,000`.
   - Pair 0 spins fast, like a seconds hand, and tracks nearby words.
   - Pair 63 spins very slowly, like an hour hand, and tracks far-away words.
3. The angle is `angle = position × freq_k`.
4. Each pair `(x_even, x_odd)` is rotated with the standard 2D rotation:

```
new_even = x_even·cos(angle) − x_odd·sin(angle)
new_odd  = x_even·sin(angle) + x_odd·cos(angle)
```

**What the code does:**

- Builds the `angles` grid `[seqlen, 64]` in plain Rust.
- Reshapes `x` to `[..., 64, 2]` to pull out the even and odd halves of each pair.
- Applies the rotation formula, broadcasting cos/sin across batch and heads.
- Stacks the pairs back together and reshapes to `[..., 128]`.

---

## Things to watch out for

1. **Prefill doesn't fill the cache.** When `kv_cache` is `None`, the computed K/V are thrown away, and `KvCache::new` needs a starting tensor. You need to create the cache from the prefill K/V yourself.
2. **The cache stores *un-rotated* K.** RoPE is re-applied to the *whole* K from position 0 on every decode step. The result is correct but wasteful. Real engines rotate K once, before caching.
3. **RoPE pairing style.** This code pairs neighbours `(0,1), (2,3), ...`, which matches Meta's original Llama weights. **HuggingFace** Llama checkpoints instead pair `(0,64), (1,65), ...` (the "rotate_half" style). Load HF weights with this code and the output will be garbage, with no error message.
4. **dtype.** The `-∞` tensor is created from `f32`. If the model runs in `f16`/`bf16`, `where_cond` will fail on a dtype mismatch.
5. **Comment nit.** `wo` is really `[d_model, num_heads*head_dim]`. It only equals `[d_model, d_model]` because 32 × 128 = 4096.

---

## One-line summary

> Each token asks a question (Q), compares it with the labels of all past tokens (K, which RoPE rotates to encode position), turns the matches into percentages without peeking at the future (causal softmax), and reads a weighted blend of their contents (V). GQA saves memory by letting 4 query heads share each K/V head, and the KV cache avoids recomputing the past.
