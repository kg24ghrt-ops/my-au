use pocketmind_m1::backend::cpu::tensor::{self};
use pocketmind_m1::checkpoint::Checkpoint;
use pocketmind_m1::config::{ModelConfig, TrainConfig};
use pocketmind_m1::training::train::TrainState;

fn main() {
    // Tiny smoke-test config so the debug build runs quickly on device.
    let model_cfg = ModelConfig {
        vocab_size: 64,
        max_context: 16,
        num_layers: 2,
        num_heads: 2,
        head_dim: 8,
        hidden_dim: 16,
        ffn_dim: 32,
        rms_norm_eps: 1e-5,
        activation: pocketmind_m1::config::Activation::Swiglu,
        seed: 0x9e3779b97f4a7c15,
    };
    let train_cfg = TrainConfig {
        seq_len: 16,
        ..TrainConfig::default()
    };

    eprintln!("[pocketmind] config: {:?}", model_cfg);
    eprintln!("[pocketmind] param count: {}", model_cfg.param_count());

    let mut state = TrainState::new(&model_cfg, &train_cfg);

    let seq = train_cfg.seq_len.min(model_cfg.max_context);
    let vocab = model_cfg.vocab_size;
    let mut ids_data = Vec::new();
    let mut tgt_data = Vec::new();
    for b in 0..train_cfg.batch_size {
        for i in 0..seq {
            let id = ((b * seq + i) % vocab) as f32;
            ids_data.push(id);
            tgt_data.push(((b * seq + i + 1) % vocab) as f32);
        }
    }
    let ids = tensor::Tensor::new(ids_data, vec![train_cfg.batch_size * seq], false);
    let targets = tensor::Tensor::new(tgt_data, vec![train_cfg.batch_size * seq], false);

    let loss0 = state.train_step(&ids, &targets);
    eprintln!("[pocketmind] step 1 loss: {:.6}", loss0);
    for _ in 0..9 {
        let l = state.train_step(&ids, &targets);
        eprintln!("[pocketmind] step {} loss: {:.6}", state.step, l);
    }

    // checkpoint round trip
    let ckpt = Checkpoint::from_training(
        state.model.params(),
        &state.optim,
        &state.model.config,
        &state.config,
        state.step,
    );
    let path = std::env::temp_dir().join("pocketmind_m1_ckpt.bin");
    ckpt.save(&path).expect("save ckpt");
    let loaded = Checkpoint::load(&path).expect("load ckpt");
    loaded
        .apply_to_params(state.model.params_mut())
        .expect("apply params");
    loaded
        .restore_optimizer(&mut state.optim)
        .expect("restore optim");
    eprintln!("[pocketmind] checkpoint round-trip OK");

    eprintln!("[pocketmind] done");
}
