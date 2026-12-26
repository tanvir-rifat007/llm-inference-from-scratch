mod config;

use self::config::model_config::ModelConfig;

fn main() {
    let llama3_8b_config = ModelConfig::llama3_8b();

    println!(
        "llama3_8b parametrs config: {}",
        llama3_8b_config.param_count(true, false)
    );

    let gpt2small_config = ModelConfig::gpt2_small();

    println!(
        "gpt2small_config parametrs config: {}",
        gpt2small_config.param_count(false, true)
    );
}
