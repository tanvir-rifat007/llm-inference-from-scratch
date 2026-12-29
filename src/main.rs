mod attention;
mod config;
mod tokenization;

use self::config::model_config::ModelConfig;
use self::tokenization::prompt_assembler::PromptAssembler;
use self::tokenization::tokenizer::LlmTokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let llama3_8b_config = ModelConfig::llama3_8b();

    // println!(
    //     "llama3_8b parametrs config: {}",
    //     llama3_8b_config.param_count(true, false)
    // );

    let gpt2small_config = ModelConfig::gpt2_small();

    // println!(
    //     "gpt2small_config parametrs config: {}",
    //     gpt2small_config.param_count(false, true)
    // );

    // gpt2 tokenizer:

    let txt = "My name is Tanvir Rifat";

    let tokenizers = LlmTokenizer::from_file("./tokenizer.json").unwrap();

    let encoder = tokenizers
        .encode(txt, true)
        .map_err(|e| format!("encoding error: {e}"))?;

    println!("{} enconding is : {:?}", txt, encoder);

    let docoder = tokenizers
        .decode(&encoder, false)
        .map_err(|e| format!("Decoding error :  {e}"))?;

    println!("{:?} decoding is : {}", encoder, docoder);

    let count_tokens = tokenizers
        .count_tokens(docoder.as_str())
        .map_err(|e| format!("count tokens err: {e}"))?;

    println!("total count tokens : {}", count_tokens);

    // gpt2 prompt:
    let system_prompt = "You are a helpful assistant.";
    let user_message = "What is Rust?";

    let assembler = PromptAssembler::gpt2();
    let prompt = assembler.assemble(system_prompt, user_message);

    println!("prompt:\n{prompt}");

    let prompt_tokens = assembler
        .total_token_count(&tokenizers, system_prompt, user_message)
        .map_err(|e| format!("prompt token count err: {e}"))?;

    println!("prompt tokens : {}", prompt_tokens);

    Ok(())
}
