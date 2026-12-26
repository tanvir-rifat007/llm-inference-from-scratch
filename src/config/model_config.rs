#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Vocabulary Size(number of token ids)
    pub vocal_size: usize,
    /// Number of Layers(depth of network)
    pub num_layers: usize,
    /// hidden dimension(embedding dimension of the model)
    pub hidden_size: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Dimension of each attention head(d_k = d_v)
    pub head_dim: usize,
    /// Number of KV heads(for GQA; equals num_heads for MHA)
    pub num_kv_heads: usize,
    /// Feed-forward expansion factor. The intermediate dimension
    /// is (hidden_size * ffn_hidden_dim / hidden_size) for SwiGLU.
    pub ffn_hidden_dim: usize,
    /// Maximum context length the model was trained on.
    pub max_context_length: usize,
    /// Number of attention heads to use for RoPE.
    pub rope_head_count: usize,
    /// Base frequency for RoPE (typically 1_000_000).
    pub rope_theta: f64,
    /// Epsilon for RMSNorm.
    pub rms_norm_eps: f64,
}

// struct associated function

impl ModelConfig {
    // associated function inside the struct
    pub fn llama3_8b() -> Self {
        Self {
            vocal_size: 128_256,
            num_layers: 32,
            hidden_size: 4096,
            num_heads: 32,
            head_dim: 128,
            num_kv_heads: 8, // GQA with factor 4
            ffn_hidden_dim: 14_336,
            max_context_length: 8_192,
            rope_head_count: 32,
            rope_theta: 500_000.0,
            rms_norm_eps: 1e-5,
        }
    }

    // associated function
    pub fn gpt2_small() -> Self {
        Self {
            vocal_size: 50_257,
            num_layers: 12,
            hidden_size: 768,
            num_heads: 12,
            head_dim: 64,
            num_kv_heads: 12, // MHA (GPT-2 has no GQA)
            ffn_hidden_dim: 3_072,
            max_context_length: 1_024,
            rope_head_count: 12,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
        }
    }
    // method because it takes the Self as the first parameter;
    pub fn param_count(&self, use_swiglu: bool, tie_embeddings: bool) -> usize {
        let embedding = self.vocal_size * self.hidden_size;

        // output projection is tied to embedding if tie_embeddings is true
        // gpt2_small has tied embeddings, while llama3_8b does not have tied embeddings
        let output_projection = if tie_embeddings {
            0
        } else {
            self.hidden_size * self.vocal_size
        };

        // per layer: attention + FFN + RMSNorm(and RMSNorms are small, so it's been ommited here)

        let per_layer = {
            let wq = self.hidden_size * self.num_heads * self.head_dim;
            let wk = self.hidden_size * self.num_kv_heads * self.head_dim;

            let wv = self.hidden_size * self.num_kv_heads * self.head_dim;

            let wo = self.num_heads * self.head_dim * self.hidden_size;

            let w1 = self.hidden_size * self.ffn_hidden_dim;

            let w3 = if use_swiglu {
                self.hidden_size * self.ffn_hidden_dim
            } else {
                0
            };

            let w2 = self.ffn_hidden_dim * self.hidden_size;

            wq + wk + wv + wo + w1 + w3 + w2
        };

        embedding + output_projection + self.num_layers * per_layer
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn test_llama3_8b_params_count() {
        let config = ModelConfig::llama3_8b();
        assert!(config.param_count(true, false) > 7_500_000_000);

        assert!(config.param_count(true, false) < 8_500_000_000);
    }
}
