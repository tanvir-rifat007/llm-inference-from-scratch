use tokenizers::Result;

use super::tokenizer::LlmTokenizer;

pub struct PromptAssembler {
    template: String,
}

impl PromptAssembler {
    pub fn llama3() -> Self {
        Self {
            // concat! joins the pieces at compile time, so no stray whitespace sneaks in.
            // Each <|end_header_id|> must be followed by exactly two newlines.
            template: concat!(
                "<|begin_of_text|>",
                "<|start_header_id|>system<|end_header_id|>\n\n",
                "{system_prompt}<|eot_id|>",
                "<|start_header_id|>user<|end_header_id|>\n\n",
                "{user_message}<|eot_id|>",
                "<|start_header_id|>assistant<|end_header_id|>\n\n",
            )
            .to_string(),
        }
    }

    pub fn gpt2() -> Self {
        Self {
            // GPT-2 is a base model with no chat tokens, so we fake a transcript in plain text.
            // <|endoftext|> doubles as GPT-2's BOS and is a single token (id 50256).
            template: concat!(
                "<|endoftext|>",
                "{system_prompt}\n\n",
                "User: {user_message}\n",
                "Assistant:",
            )
            .to_string(),
        }
    }

    pub fn assemble(&self, system_prompt: &str, user_message: &str) -> String {
        self.template
            .replace("{system_prompt}", system_prompt)
            .replace("{user_message}", user_message)
    }

    pub fn total_token_count(
        &self,
        tokenizer: &LlmTokenizer,
        system_prompt: &str,
        user_message: &str,
    ) -> Result<usize> {
        // BOS (<|begin_of_text|>) is already part of the template, so no +1 here.
        let prompt = self.assemble(system_prompt, user_message);
        tokenizer.count_tokens(&prompt)
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn test_llama3_assemble_exact_format() {
        let assembler = PromptAssembler::llama3();
        let prompt = assembler.assemble("Be nice.", "Hi!");

        let expected = "<|begin_of_text|>\
<|start_header_id|>system<|end_header_id|>\n\nBe nice.<|eot_id|>\
<|start_header_id|>user<|end_header_id|>\n\nHi!<|eot_id|>\
<|start_header_id|>assistant<|end_header_id|>\n\n";

        assert_eq!(prompt, expected);
    }

    #[test]
    fn test_gpt2_assemble_exact_format() {
        let assembler = PromptAssembler::gpt2();
        let prompt = assembler.assemble("Be nice.", "Hi!");

        assert_eq!(prompt, "<|endoftext|>Be nice.\n\nUser: Hi!\nAssistant:");
    }

    #[test]
    fn test_gpt2_bos_is_single_token() {
        let tokenizer = LlmTokenizer::from_file("./tokenizer.json").unwrap();
        let prompt = PromptAssembler::gpt2().assemble("Be nice.", "Hi!");

        let with_bos = tokenizer.encode(&prompt, false).unwrap();
        let without_bos = tokenizer
            .encode(prompt.trim_start_matches("<|endoftext|>"), false)
            .unwrap();

        // <|endoftext|> must become exactly one token (50256), not get chopped into pieces
        assert_eq!(with_bos[0], 50256);
        assert_eq!(with_bos.len(), without_bos.len() + 1);
    }
}
