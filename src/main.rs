use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
    AdamW, Embedding, LayerNorm, LayerNormConfig, Linear, Module, Optimizer, ParamsAdamW,
    VarBuilder, embedding, layer_norm, linear,
};
use rand::Rng;
use tokenizers::Tokenizer; // 이 트레이트를 가져와야 from_pretrained를 쓸 수 있습니다. // 이 줄이 있어야 random_range를 사용할 수 있습니다.

struct PositionalEncoding {
    encoding: Tensor,
}

impl PositionalEncoding {
    fn new(dims: usize, max_len: usize, device: &Device) -> Result<Self> {
        // 1. 위치 정보(pos)와 차원 인덱스(i)를 위한 행렬 계산
        // 공식: PE(pos, 2i) = sin(pos / 10000^(2i/d_model))

        let mut inv_timescale = (0..dims)
            .step_by(2)
            .map(|i| 1.0 / 10000f32.powf(i as f32 / dims as f32))
            .collect::<Vec<_>>();

        let inv_timescale = Tensor::new(inv_timescale.as_slice(), device)?;
        let pos = Tensor::arange(0u32, max_len as u32, device)?.to_dtype(DType::F32)?;

        // 행렬 곱을 통해 모든 위치의 각도를 계산 (Outer product)
        let sin_inp = pos.unsqueeze(1)?.matmul(&inv_timescale.unsqueeze(0)?)?;

        // 사인과 코사인 값을 합쳐서 인코딩 행렬 생성
        let enc_sin = sin_inp.sin()?;
        let enc_cos = sin_inp.cos()?;
        let encoding = Tensor::cat(&[&enc_sin, &enc_cos], 1)?;

        Ok(Self { encoding })
    }
}

// Module 트레이트를 구현하여 TinyLLM에서 사용할 수 있게 만듭니다.
impl Module for PositionalEncoding {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // 입력 텐서(xs)에 미리 계산된 위치 정보를 더해줍니다.
        let seq_len = xs.dim(1)?;
        let encoding = self.encoding.narrow(0, 0, seq_len)?;
        xs.broadcast_add(&encoding)
    }
}

struct SelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl SelfAttention {
    fn new(vs: VarBuilder, dims: usize, num_heads: usize) -> Result<Self> {
        let head_dim = dims / num_heads;
        let query = linear(dims, dims, vs.pp("q"))?;
        let key = linear(dims, dims, vs.pp("k"))?;
        let value = linear(dims, dims, vs.pp("v"))?;

        Ok(Self {
            query,
            key,
            value,
            num_heads,
            head_dim,
        })
    }
}

impl Module for SelfAttention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b_sz, seq_len, dims) = x.dims3()?;

        // 1. Q, K, V 계산
        let q = self.query.forward(x)?;
        let k = self.key.forward(x)?;
        let v = self.value.forward(x)?;

        // 2. 다중 헤드(Multi-head)로 분리 (차원 재구성)
        // [batch, seq_len, dims] -> [batch, num_heads, seq_len, head_dim]
        let q = q
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // 3. Scaled Dot-Product Attention
        // Q와 K의 전치행렬을 곱함 (단어 간 유사도)
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        // k.transpose(2, 3)? 결과도 matmul 전에 contiguous가 필요할 수 있습니다.
        let k_t = k.transpose(2, 3)?.contiguous()?;
        let scores = (q.matmul(&k_t)? * scale)?;

        // 4. Softmax를 통해 확률값으로 변환
        let weights = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;

        // 5. 최종 가중치가 적용된 Value 계산
        let attention_out = weights.matmul(&v)?;

        // 6. 다시 원래 차원으로 복구
        attention_out
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, dims))
    }
}

struct FeedForward {
    linear1: Linear,
    linear2: Linear,
}

impl FeedForward {
    fn new(vs: VarBuilder, dims: usize, intermediate_size: usize) -> Result<Self> {
        // 보통 중간 차원은 dims의 4배 정도로 잡습니다 (예: 512 -> 2048)
        let linear1 = linear(dims, intermediate_size, vs.pp("l1"))?;
        let linear2 = linear(intermediate_size, dims, vs.pp("l2"))?;
        Ok(Self { linear1, linear2 })
    }
}

impl Module for FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Linear -> Gelu(활성화 함수) -> Linear
        let x = self.linear1.forward(x)?;
        let x = x.gelu()?; // Transformer에서 자주 쓰이는 활성화 함수
        self.linear2.forward(&x)
    }
}

struct TransformerBlock {
    attention: SelfAttention,
    layernorm1: LayerNorm,
    feed_forward: FeedForward,
    layernorm2: LayerNorm,
}

impl TransformerBlock {
    fn new(vs: VarBuilder, dims: usize, num_heads: usize) -> Result<Self> {
        let attention = SelfAttention::new(vs.pp("attn"), dims, num_heads)?;
        let layernorm1 = layer_norm(dims, LayerNormConfig::default(), vs.pp("ln1"))?;
        let feed_forward = FeedForward::new(vs.pp("ffn"), dims, dims * 4)?;
        let layernorm2 = layer_norm(dims, LayerNormConfig::default(), vs.pp("ln2"))?;

        Ok(Self {
            attention,
            layernorm1,
            feed_forward,
            layernorm2,
        })
    }
}

impl Module for TransformerBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // 1. Self-Attention + Residual Connection
        let x = (x + self.attention.forward(&self.layernorm1.forward(x)?)?)?;

        // 2. Feed Forward + Residual Connection
        let x = (&x + self.feed_forward.forward(&self.layernorm2.forward(&x)?)?)?;

        Ok(x)
    }
}
struct TinyLlama {
    embed: candle_nn::Embedding,
    pos_embed: PositionalEncoding,
    blocks: Vec<TransformerBlock>, // 여러 층의 블록들
    ln_f: LayerNorm,               // 최종 정규화
    lm_head: Linear,               // 숫자를 다시 단어로 변환
}

impl TinyLlama {
    fn new(vs: VarBuilder, vocab_size: usize, dims: usize, num_layers: usize) -> Result<Self> {
        let embed = candle_nn::embedding(vocab_size, dims, vs.pp("wte"))?;
        let pos_embed = PositionalEncoding::new(dims, 1024, vs.device())?;

        // 블록을 num_layers만큼 생성하여 Vec에 담습니다.
        let mut blocks = Vec::new();
        let vs_blocks = vs.pp("h");
        for i in 0..num_layers {
            blocks.push(TransformerBlock::new(vs_blocks.pp(i), dims, 8)?);
        }

        let ln_f = candle_nn::layer_norm(dims, LayerNormConfig::default(), vs.pp("ln_f"))?;
        let lm_head = candle_nn::linear(dims, vocab_size, vs.pp("lm_head"))?;

        Ok(Self {
            embed,
            pos_embed,
            blocks,
            ln_f,
            lm_head,
        })
    }
}

impl Module for TinyLlama {
    fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut x = self.embed.forward(input_ids)?;
        x = self.pos_embed.forward(&x)?;

        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        x = self.ln_f.forward(&x)?;

        // [수정] narrow로 마지막 토큰만 자르는 대신, 전체 시퀀스를 lm_head에 통과시킵니다.
        // 출력 차원: [batch_size, seq_len, vocab_size]
        self.lm_head.forward(&x)
    }
}

fn main() -> Result<()> {
    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);

    // 1. 토크나이저 및 모델 설정
    let tokenizer = Tokenizer::from_file("tokenizer.json")
        .map_err(|e| candle_core::Error::msg(e.to_string()))?;
    let vocab_size = tokenizer.get_vocab_size(true);

    // 나중에 불러올 때 사용하는 코드 예시
    let mut varmap = candle_nn::VarMap::new();

    // 저장된 파일이 있으면 불러오고, 없으면 무작위로 시작
    if std::path::Path::new("trained_tiny_llama.safetensors").exists() {
        varmap.load("trained_tiny_llama.safetensors")?;
        println!("저장된 가중치를 성공적으로 불러왔습니다!");
    }

    let vs = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = TinyLlama::new(vs, vocab_size, 128, 4)?;

    // 2. 최적화 도구 (가중치를 업데이트하는 역할)
    let mut opt = AdamW::new_lr(varmap.all_vars(), 1e-3)?; // 학습률 0.001

    // --- 3. 학습 데이터 준비 (파일 읽기 방식) ---
    use std::fs;

    // study.txt 파일을 읽어옵니다.
    let file_path = "study.txt";
    let raw_text = fs::read_to_string(file_path)
        .expect("study.txt 파일을 찾을 수 없습니다. 파일을 프로젝트 폴더에 생성해 주세요.");

    println!("파일 로드 완료: {} 글자", raw_text.len());

    // 텍스트를 토큰으로 변환
    let encoding = tokenizer
        .encode(raw_text, true)
        .map_err(|e| candle_core::Error::msg(e.to_string()))?;
    let tokens = encoding.get_ids();

    println!("토큰 변환 완료: {} 개의 토큰", tokens.len());

    // 데이터가 너무 짧으면 학습이 안 되므로 체크
    if tokens.len() < 2 {
        panic!("학습 데이터가 너무 짧습니다. study.txt에 더 많은 텍스트를 넣어주세요.");
    }

    println!("학습 시작...");

    // --- 학습 루프 내부 ---
    let mut window_size = 64; // 기본값
    let num_tokens = tokens.len();

    // 만약 토큰 개수가 64개보다 적다면, 가능한 최대 길이로 조절합니다.
    if num_tokens <= window_size + 1 {
        if num_tokens < 3 {
            panic!("학습 데이터가 너무 적습니다! study.txt에 내용을 더 채워주세요.");
        }
        window_size = num_tokens - 2; // 안전한 최대로 설정
    }

    for epoch in 1..=500 {
        let mut rng = rand::rng();

        // 이제 오버플로우가 나지 않습니다.
        let start_idx = rng.random_range(0..num_tokens - window_size - 1);

        let input_ids = &tokens[start_idx..start_idx + window_size];
        let target_ids = &tokens[start_idx + 1..start_idx + window_size + 1];

        let input_tensor = Tensor::from_slice(input_ids, (1, window_size), &device)?;
        let target_tensor = Tensor::from_slice(target_ids, window_size, &device)?;

        // ... 이후 로직 동일 ...
    }

    println!("학습된 모델 테스트:");
    let prompt = "apple";
    let encoding = tokenizer
        .encode(prompt, true)
        .map_err(|e| candle_core::Error::msg(e.to_string()))?;
    let mut test_tokens = encoding.get_ids().to_vec();

    for _ in 0..10 {
        let input = Tensor::from_slice(&test_tokens, (1, test_tokens.len()), &device)?;
        let logits = model.forward(&input)?;

        // forward가 전체 시퀀스를 주므로, 여기서 마지막 단어의 index를 직접 선택합니다.
        let (b_sz, seq_len, v_sz) = logits.dims3()?;
        let last_logit = logits.narrow(1, seq_len - 1, 1)?.reshape(v_sz)?;

        let next_id = last_logit
            .argmax(candle_core::D::Minus1)?
            .to_scalar::<u32>()?;
        test_tokens.push(next_id);
    }

    let decoded = tokenizer
        .decode(&test_tokens, true)
        .map_err(|e| candle_core::Error::msg(e.to_string()))?;
    println!("결과: {}", decoded);

    // 1. 학습된 가중치를 파일로 저장
    println!("가중치 저장 중...");
    varmap.save("trained_tiny_llama.safetensors")?;
    println!("저장 완료: 'trained_tiny_llama.safetensors'");

    Ok(())
}
