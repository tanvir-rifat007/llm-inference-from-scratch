use candle_core::{Result, Tensor};
use candle_nn::ops::softmax_last_dim;

pub fn scaled_dot_product_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let d_k = q.dim(3)?;
    let scale = 1.0 / (d_k as f64).sqrt();

    let attn_scores = q.matmul(&k.transpose(2, 3)?)?;
    let attn_scores = attn_scores.affine(scale, 0.0)?;

    let attn_weights = softmax_last_dim(&attn_scores)?;

    attn_weights.matmul(v)
}
