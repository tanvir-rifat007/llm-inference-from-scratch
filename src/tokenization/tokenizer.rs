use tokenizers::{DecodeOptions, EncodeOptions, Result, Tokenizer};

pub struct LlmTokenizer {
    inner: Tokenizer,
    /// The BOS(Beginning of Sequence) token ID.
    pub bos_token_id: u32,

    /// The EOS(End of Sequence) token ID.
    pub eos_token_id: u32,
}

impl LlmTokenizer {
    pub fn from_file(path: &str) -> Result<Self> {
        let tokenizer = tokenizers::from_file(path)
            .map_err(|e| format!("Faileed to load tokenizer from {path} : {e}"))?;

        // Llama 3: <|begin_of_text|> / <|end_of_text|>, GPT-2: <|endoftext|> for both,
        // Llama 2 / Mistral: <s> / </s>.

        let bos_token_id = Self::special_id(
            &tokenizer,
            "bos_token",
            &["<|begin_of_text|>", "<s>", "<|endoftext|>"],
        )?;

        let eos_token_id = Self::special_id(
            &tokenizer,
            "eos_token",
            &["<|end_of_text|>", "</s>", "<|endoftext|>"],
        )?;

        Ok(Self {
            inner: tokenizer,
            bos_token_id,
            eos_token_id,
        })
    }

    fn special_id(tokenizer: &Tokenizer, role: &str, candidates: &[&str]) -> Result<u32> {
        tokenizer
            .get_token_for_role(role)
            .and_then(|token| tokenizer.token_to_id(token))
            .or_else(|| candidates.iter().find_map(|c| tokenizer.token_to_id(c)))
            .ok_or_else(|| format!("no {role} found in tokenizer vocab").into())
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        let encodings = self
            .inner
            .encode(text, &EncodeOptions::no_specials())
            .wait()?;

        let ids = encodings[0].ids();

        let mut out = Vec::with_capacity(ids.len() + 1);

        if add_bos {
            out.push(self.bos_token_id);
        }

        out.extend_from_slice(ids);

        Ok(out)
    }

    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String> {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special_tokens);

        self.inner.decode(tokens, &options)
    }

    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.encode(text, false)?.len())
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}
