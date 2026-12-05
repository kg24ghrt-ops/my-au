//! PocketMind M1 CLI.
//!
//! Default (no subcommand): runs the synthetic smoke test.
//! Subcommands:
//!   train   --data <dir> [--epochs N] [--batch-size N] [--seq-len N]
//!             [--lr F] [--ckpt <path>] [--tokenizer <path>] [--resume <ckpt>]
//!   generate --ckpt <path> --prompt <text> [--max-new-tokens N]
//!   serve   (requires --features rest) --ckpt <path> [--port N]
//!
//! Data service: local UTF-8 .txt corpora in --data dir, English only,
//! byte-level BPE tokenized, no downloads, no safety alignment.

use std::path::PathBuf;

use pocketmind_m1::backend::cpu::tensor::{self};
use pocketmind_m1::checkpoint::Checkpoint;
use pocketmind_m1::config::{ModelConfig, TrainConfig};
use pocketmind_m1::dataset::{self, DatasetConfig, SequenceBuilder};
use pocketmind_m1::inference::Inference;
use pocketmind_m1::model::transformer::Transformer;
use pocketmind_m1::tokenizer::Tokenizer;

fn usage() {
    eprintln!(
        "usage: pocketmind-m1 <train|generate|serve|smoke>\n\
         train   --data <dir> [--epochs N] [--batch-size N] [--seq-len N] [--lr F] \
         [--ckpt <path>] [--tokenizer <path>] [--resume <ckpt>]\n\
         generate --ckpt <path> --prompt <text> [--max-new-tokens N]\n\
         serve   --ckpt <path> [--port N]   (requires --features rest)\n\
         smoke   (default) synthetic training smoke test"
    );
}

fn parse_u32(args: &[String], i: &mut usize, out: &mut usize) {
    if *i + 1 < args.len() {
        *out = args[*i + 1].parse().unwrap_or(*out);
        *i += 2;
    } else {
        *i += 1;
    }
}

fn parse_path(args: &[String], i: &mut usize, out: &mut PathBuf) {
    if *i + 1 < args.len() {
        *out = PathBuf::from(&args[*i + 1]);
        *i += 2;
    } else {
        *i += 1;
    }
}

fn parse_str(args: &[String], i: &mut usize, out: &mut String) {
    if *i + 1 < args.len() {
        *out = args[*i + 1].clone();
        *i += 2;
    } else {
        *i += 1;
    }
}

fn build_model_config(max_context: usize, vocab_size: usize) -> ModelConfig {
    ModelConfig {
        max_context,
        vocab_size,
        ..Default::default()
    }
}

fn save_artifacts(
    state: &pocketmind_m1::training::train::TrainState,
    model_cfg: &ModelConfig,
    train_cfg: &TrainConfig,
    ckpt_path: &PathBuf,
    tok_path: &PathBuf,
    tokenizer: &Tokenizer,
) {
    let ckpt = Checkpoint::from_training(
        state.model.params(),
        &state.optim,
        model_cfg,
        train_cfg,
        state.step,
    );
    ckpt.save(ckpt_path).expect("save checkpoint");
    tokenizer.save(tok_path).expect("save tokenizer");
    eprintln!(
        "[pocketmind] checkpoint step {} saved to {:?} (tokenizer {:?})",
        state.step, ckpt_path, tok_path
    );
}
fn train_cli(args: &[String]) {
    let mut data_dir = PathBuf::from("data");
    let mut epochs: Option<usize> = None;
    let mut batch_size: Option<usize> = None;
    let mut seq_len: Option<usize> = None;
    let mut lr: Option<f32> = None;
    let mut max_context: Option<usize> = None;
    let mut ckpt_path = PathBuf::from("pocketmind_m1_ckpt.bin");
    let mut tok_path = PathBuf::from("pocketmind_m1_tokenizer.json");
    let mut resume: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => parse_path(args, &mut i, &mut data_dir),
            "--epochs" => {
                epochs = Some(args.get(i + 1).map(|s| s.parse().unwrap_or(1)).unwrap_or(1));
                i += 2;
            }
            "--batch-size" => {
                batch_size = Some(args.get(i + 1).map(|s| s.parse().unwrap_or(4)).unwrap_or(4));
                i += 2;
            }
            "--seq-len" => {
                seq_len = Some(
                    args.get(i + 1)
                        .map(|s| s.parse().unwrap_or(128))
                        .unwrap_or(128),
                );
                i += 2;
            }
            "--lr" => {
                lr = Some(
                    args.get(i + 1)
                        .map(|s| s.parse().unwrap_or(3e-4f32))
                        .unwrap_or(3e-4f32),
                );
                i += 2;
            }
            "--max-context" => {
                max_context = Some(
                    args.get(i + 1)
                        .map(|s| s.parse().unwrap_or(1024))
                        .unwrap_or(1024),
                );
                i += 2;
            }
            "--ckpt" => parse_path(args, &mut i, &mut ckpt_path),
            "--tokenizer" => parse_path(args, &mut i, &mut tok_path),
            "--resume" => {
                resume = Some(PathBuf::new());
                parse_path(args, &mut i, resume.as_mut().unwrap());
            }
            _ => {
                eprintln!("[pocketmind] unknown train arg: {}", args[i]);
                i += 1;
            }
        }
    }

    // Data service: local UTF-8 .txt corpora, English only, deduplicated.
    let loader = dataset::DatasetLoader::new(DatasetConfig::default());
    let result = loader.load_directory(&data_dir).unwrap_or_else(|e| {
        eprintln!("[pocketmind] failed to load data dir {:?}: {}", data_dir, e);
        std::process::exit(1);
    });
    if result.documents.is_empty() {
        eprintln!("[pocketmind] no documents found in {:?}", data_dir);
        std::process::exit(1);
    }

    // Collect raw bytes of every document for tokenizer training.
    let corpus_bytes: Vec<Vec<u8>> = result
        .documents
        .iter()
        .map(|d| d.text.as_bytes().to_vec())
        .collect();

    // Tokenizer: English-only byte-level BPE.
    // Train BPE merges on the actual training corpus, save, freeze, then use
    // this exact tokenizer for training, validation, checkpointing, inference.
    let tokenizer = if tok_path.exists() {
        Tokenizer::load(&tok_path).expect("load tokenizer")
    } else {
        let mut t = Tokenizer::new();
        t.train_merges_from_texts(&corpus_bytes, 764);
        eprintln!(
            "[pocketmind] trained tokenizer vocab={} on {} documents",
            t.vocab_size(),
            corpus_bytes.len()
        );
        t
    };
    let vocab_size = tokenizer.vocab_size();

    // Save (or re-save) the frozen tokenizer so inference/checkpointing use the
    // identical merge table.
    tokenizer.save(&tok_path).expect("save tokenizer");

    // Efficiency metrics on the training corpus.
    let atw = tokenizer.avg_tokens_per_word(&corpus_bytes);
    let abpt = tokenizer.avg_bytes_per_token(&corpus_bytes);
    eprintln!(
        "[pocketmind] tokenizer efficiency: {:.2} tokens/word, {:.2} bytes/token",
        atw, abpt
    );

    // Encode all documents with the frozen tokenizer.
    let mut all_tokens: Vec<u32> = Vec::new();
    for doc in &result.documents {
        let ids = tokenizer.encode(&doc.text);
        all_tokens.extend(ids);
    }
    eprintln!(
        "[pocketmind] docs={} tokens={}",
        result.documents.len(),
        all_tokens.len()
    );

    // Resolve effective sequence length for sequence construction:
    // explicit CLI override > checkpoint train config > default.
    let eff_seq_len = if let Some(s) = seq_len {
        s
    } else if let Some(resume_path) = &resume {
        Checkpoint::load(resume_path)
            .map(|c| c.train_config.seq_len)
            .unwrap_or(128)
    } else {
        128
    };

    let builder = SequenceBuilder::new(eff_seq_len);
    let (inputs, targets) = builder.build(&all_tokens);
    if inputs.is_empty() {
        eprintln!("[pocketmind] not enough tokens to build sequences (need > seq_len)");
        std::process::exit(1);
    }
    let n_sequences = inputs.len() / eff_seq_len;

    // Resolve model config and training configuration.
    // On resume: restore the complete configuration from the checkpoint,
    // then apply only explicitly supported CLI overrides (batch_size, seq_len,
    // learning_rate, num_epochs). All other fields (weight_decay, grad_clip,
    // checkpoint_interval, cpu_threads, use_gpu) come from the checkpoint.
    let (model_cfg, mut state, train_cfg) = if let Some(resume_path) = resume {
        let ckpt = Checkpoint::load(&resume_path).expect("load resume checkpoint");
        let cfg = ckpt.config.clone();
        let mut tc = ckpt.train_config.clone();
        // Explicitly supported overrides only.
        if let Some(v) = batch_size {
            tc.batch_size = v;
        }
        if let Some(v) = seq_len {
            tc.seq_len = v;
        }
        if let Some(v) = lr {
            tc.learning_rate = v;
        }
        if let Some(v) = epochs {
            tc.num_epochs = v;
        }
        tc.validate().expect("resumed train config validation");
        let mut st = pocketmind_m1::training::train::TrainState::new(&cfg, &tc);
        ckpt.apply_to_params(st.model.params_mut())
            .expect("apply params");
        let _ = st.optim.load_state(ckpt.optimizer);
        st.step = ckpt.step;
        (cfg, st, tc)
    } else {
        let cfg = build_model_config(max_context.unwrap_or(1024), vocab_size);
        let tc = TrainConfig {
            batch_size: batch_size.unwrap_or(4),
            seq_len: seq_len.unwrap_or(128),
            learning_rate: lr.unwrap_or(3e-4f32),
            num_epochs: epochs.unwrap_or(1),
            ..TrainConfig::default()
        };
        tc.validate().expect("train config validation");
        let st = pocketmind_m1::training::train::TrainState::new(&cfg, &tc);
        (cfg, st, tc)
    };

    let checkpoint_interval = train_cfg.checkpoint_interval.max(1);
    let batch_size = train_cfg.batch_size;
    let seq_len = train_cfg.seq_len;
    let epochs = train_cfg.num_epochs;
    let n_sequences_batches = n_sequences / batch_size;
    eprintln!(
        "[pocketmind] training: {} sequences, {} batches/epoch, {} epochs",
        n_sequences, n_sequences_batches, epochs
    );

    for epoch in 0..epochs {
        for b in 0..n_sequences_batches {
            let start = b * batch_size * seq_len;
            let end = start + batch_size * seq_len;
            let ids = tensor::Tensor::new(
                inputs[start..end].to_vec(),
                vec![batch_size * seq_len],
                false,
            );
            let tgts = tensor::Tensor::new(
                targets[start..end].to_vec(),
                vec![batch_size * seq_len],
                false,
            );
            let loss = state.train_step(&ids, &tgts);
            if state.step % 10 == 0 {
                eprintln!(
                    "[pocketmind] epoch {} step {} loss {:.6}",
                    epoch, state.step, loss
                );
            }
            if state.step % checkpoint_interval == 0 {
                save_artifacts(
                    &state, &model_cfg, &train_cfg, &ckpt_path, &tok_path, &tokenizer,
                );
            }
        }
    }

    save_artifacts(
        &state, &model_cfg, &train_cfg, &ckpt_path, &tok_path, &tokenizer,
    );
    eprintln!("[pocketmind] training done: final step {}", state.step);
}
fn generate_cli(args: &[String]) {
    let mut ckpt_path = PathBuf::from("pocketmind_m1_ckpt.bin");
    let mut prompt = String::from("hello world");
    let mut max_new_tokens = 50usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" => parse_path(args, &mut i, &mut ckpt_path),
            "--prompt" => parse_str(args, &mut i, &mut prompt),
            "--max-new-tokens" => parse_u32(args, &mut i, &mut max_new_tokens),
            _ => {
                eprintln!("[pocketmind] unknown generate arg: {}", args[i]);
                i += 1;
            }
        }
    }

    let ckpt = Checkpoint::load(&ckpt_path).expect("load checkpoint");
    let tokenizer = Tokenizer::load(ckpt_path.with_extension("json"))
        .or_else(|_| Tokenizer::load(PathBuf::from("pocketmind_m1_tokenizer.json")))
        .unwrap_or_else(|_| Tokenizer::new());
    let mut model = Transformer::new(&ckpt.config);
    ckpt.apply_to_params(model.params_mut())
        .expect("apply params");

    let inference = Inference::new(tokenizer);
    let result = inference.generate_text(&model, &prompt, max_new_tokens);
    println!("{}", result.text);
}

fn smoke_test() {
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

    let mut state = pocketmind_m1::training::train::TrainState::new(&model_cfg, &train_cfg);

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

    let ckpt_path = std::env::temp_dir().join("pocketmind_m1_ckpt.bin");
    let ckpt = Checkpoint::from_training(
        state.model.params(),
        &state.optim,
        &state.model.config,
        &state.config,
        state.step,
    );
    ckpt.save(&ckpt_path).expect("save ckpt");
    let loaded = Checkpoint::load(&ckpt_path).expect("load ckpt");
    loaded
        .apply_to_params(state.model.params_mut())
        .expect("apply params");
    loaded
        .restore_optimizer(&mut state.optim)
        .expect("restore optim");
    eprintln!("[pocketmind] checkpoint round-trip OK");
    eprintln!("[pocketmind] done");
}

#[cfg(feature = "rest")]
async fn serve_cli(args: &[String]) {
    use axum::{
        extract::State,
        http::StatusCode,
        response::Json,
        routing::{get, post},
        Router,
    };
    use serde::{Deserialize, Serialize};

    let mut ckpt_path = PathBuf::from("pocketmind_m1_ckpt.bin");
    let mut port: u16 = 3030;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" => parse_path(args, &mut i, &mut ckpt_path),
            "--port" => {
                if i + 1 < args.len() {
                    port = args[i + 1].parse().unwrap_or(port);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            _ => {
                eprintln!("[pocketmind] unknown serve arg: {}", args[i]);
                i += 1;
            }
        }
    }

    #[derive(Clone)]
    struct AppState {
        ckpt_path: PathBuf,
    }

    #[derive(Deserialize)]
    struct GenerateReq {
        prompt: Option<String>,
        max_new_tokens: Option<usize>,
    }

    #[derive(Serialize)]
    struct GenerateRes {
        text: String,
        token_ids: Vec<u32>,
    }

    #[derive(Serialize)]
    struct HealthRes {
        status: String,
        model: String,
        language: String,
    }

    #[derive(Serialize)]
    struct StatusRes {
        param_count: usize,
        vocab_size: usize,
        max_context: usize,
        layers: usize,
    }

    async fn health() -> Json<HealthRes> {
        Json(HealthRes {
            status: "ok".to_string(),
            model: "pocketmind-m1".to_string(),
            language: "en".to_string(),
        })
    }

    async fn status(State(state): State<AppState>) -> Result<Json<StatusRes>, StatusCode> {
        let ckpt = Checkpoint::load(&state.ckpt_path).map_err(|_| StatusCode::NOT_FOUND)?;
        let cfg = &ckpt.config;
        Ok(Json(StatusRes {
            param_count: cfg.param_count(),
            vocab_size: cfg.vocab_size,
            max_context: cfg.max_context,
            layers: cfg.num_layers,
        }))
    }

    async fn generate(
        State(state): State<AppState>,
        Json(req): Json<GenerateReq>,
    ) -> Result<Json<GenerateRes>, StatusCode> {
        let ckpt = Checkpoint::load(&state.ckpt_path).map_err(|_| StatusCode::NOT_FOUND)?;
        let tokenizer = Tokenizer::load(state.ckpt_path.with_extension("json"))
            .unwrap_or_else(|_| Tokenizer::new());
        let mut model = Transformer::new(&ckpt.config);
        ckpt.apply_to_params(model.params_mut())
            .expect("apply params");

        let inference = Inference::new(tokenizer);
        let prompt = req.prompt.unwrap_or_else(|| "hello world".to_string());
        let max_new = req.max_new_tokens.unwrap_or(50);
        let result = inference.generate_text(&model, &prompt, max_new);
        Ok(Json(GenerateRes {
            text: result.text,
            token_ids: result.token_ids,
        }))
    }

    let app = Router::new()
        .route("/health", get(health))
        .route("/status", get(status))
        .route("/generate", post(generate))
        .with_state(AppState {
            ckpt_path: ckpt_path.clone(),
        });

    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{}", port))
        .await
        .expect("bind");
    eprintln!(
        "[pocketmind] REST server listening on http://0.0.0.0:{}",
        port
    );
    axum::serve(listener, app).await.expect("serve");
}

#[cfg(not(feature = "rest"))]
fn serve_cli(_args: &[String]) {
    eprintln!(
        "[pocketmind] 'serve' requires the 'rest' feature: cargo run --features rest -- serve"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        smoke_test();
        return;
    }
    match args[1].as_str() {
        "train" => train_cli(&args[2..]),
        "generate" => generate_cli(&args[2..]),
        "serve" => {
            #[cfg(feature = "rest")]
            {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("tokio runtime");
                rt.block_on(serve_cli(&args[2..]));
            }
            #[cfg(not(feature = "rest"))]
            serve_cli(&args[2..]);
        }
        "smoke" | "--smoke" | "--help" | "-h" => {
            if args[1] == "--help" || args[1] == "-h" {
                usage();
            } else {
                smoke_test();
            }
        }
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}
