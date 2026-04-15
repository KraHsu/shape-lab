// cnn.rs — 手写 CNN，仅使用 burn 基础张量运算 + Autodiff
//
// 网络结构:
//   Conv1(3→8, 3×3)  → ReLU → MaxPool2×2   28→26→13
//   Conv2(8→16, 3×3) → ReLU → MaxPool2×2   13→11→5
//   Flatten(16×5×5=400) → FC1(400→32) → ReLU → FC2(32→3)
//
// 卷积使用 im2col + matmul 实现，池化使用 reshape + max_dim 实现。

use burn::prelude::{Backend, ElementConversion};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Distribution, Int, Tensor};

// ──────────────────────────── 权重容器 ────────────────────────────

/// CNN 所有可训练参数。泛型 B 应为 `Autodiff<InnerBackend>` 以支持自动微分。
pub struct CnnWeights<B: Backend> {
    // Conv1: in=3, out=8, kernel=3×3
    pub conv1_w: Tensor<B, 4>, // [8, 3, 3, 3]
    pub conv1_b: Tensor<B, 1>, // [8]
    // Conv2: in=8, out=16, kernel=3×3
    pub conv2_w: Tensor<B, 4>, // [16, 8, 3, 3]
    pub conv2_b: Tensor<B, 1>, // [16]
    // FC1: 400 → 32
    pub fc1_w: Tensor<B, 2>, // [32, 400]
    pub fc1_b: Tensor<B, 1>, // [32]
    // FC2: 32 → 3
    pub fc2_w: Tensor<B, 2>, // [3, 32]
    pub fc2_b: Tensor<B, 1>, // [3]
}

impl<B: AutodiffBackend> CnnWeights<B> {
    /// Kaiming (He) 初始化，所有参数均标记为 require_grad。
    pub fn init(device: &B::Device) -> Self {
        let he = |fan_in: usize| -> f64 { (2.0 / fan_in as f64).sqrt() };

        Self {
            conv1_w: Tensor::random(
                [8, 3, 3, 3],
                Distribution::Normal(0.0, he(3 * 3 * 3)),
                device,
            )
            .require_grad(),
            conv1_b: Tensor::zeros([8], device).require_grad(),
            conv2_w: Tensor::random(
                [16, 8, 3, 3],
                Distribution::Normal(0.0, he(8 * 3 * 3)),
                device,
            )
            .require_grad(),
            conv2_b: Tensor::zeros([16], device).require_grad(),
            fc1_w: Tensor::random([32, 400], Distribution::Normal(0.0, he(400)), device)
                .require_grad(),
            fc1_b: Tensor::zeros([32], device).require_grad(),
            fc2_w: Tensor::random([3, 32], Distribution::Normal(0.0, he(32)), device)
                .require_grad(),
            fc2_b: Tensor::zeros([3], device).require_grad(),
        }
    }
}

// ──────────────────────────── 前向推理 ────────────────────────────

/// 完整前向传播，返回 logits `[N, 3]`。
pub fn forward<B: Backend>(w: &CnnWeights<B>, x: Tensor<B, 4>) -> Tensor<B, 2> {
    // Conv1 + ReLU + MaxPool
    let x = conv2d(x, w.conv1_w.clone(), w.conv1_b.clone()); // [N,8,26,26]
    let x = relu(x);
    let x = max_pool_2x2(x); // [N,8,13,13]

    // Conv2 + ReLU + MaxPool
    let x = conv2d(x, w.conv2_w.clone(), w.conv2_b.clone()); // [N,16,11,11]
    let x = relu(x);
    let x = max_pool_2x2(x); // [N,16,5,5]

    // Flatten
    let [n, _c, _h, _w] = x.dims();
    let x = x.reshape([n, 16 * 5 * 5]); // [N,400]

    // FC1 + ReLU
    let x = linear(x, w.fc1_w.clone(), w.fc1_b.clone()); // [N,32]
    let x = relu_2d(x);

    // FC2
    linear(x, w.fc2_w.clone(), w.fc2_b.clone()) // [N,3]
}

// ──────────────────────────── 损失 ────────────────────────────

/// 数值稳定的交叉熵损失。
/// logits: [N, C]   labels: [N] (值域 0..C)
/// 返回标量张量（可反向传播）。
pub fn cross_entropy_loss<B: Backend>(
    logits: Tensor<B, 2>,
    labels: Tensor<B, 1, Int>,
) -> Tensor<B, 1> {
    let [n, _c] = logits.dims();

    // log-softmax: log_softmax(x) = x - max(x) - log(sum(exp(x - max(x))))
    let max_val = logits.clone().max_dim(1); // [N, 1]
    let shifted = logits.clone() - max_val; // [N, C]  数值稳定
    let log_sum_exp = shifted.clone().exp().sum_dim(1).log(); // [N, 1]
    let log_softmax = shifted - log_sum_exp; // [N, C]

    // gather: 取出每个样本对应标签的 log 概率
    let labels_2d: Tensor<B, 2, Int> = labels.reshape([n, 1]);
    let nll = log_softmax.gather(1, labels_2d); // [N, 1]

    // -mean(nll)
    nll.mul_scalar(-1.0).mean()
}

/// 从 logits 取 argmax，返回预测标签 [N]。
pub fn predict<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 1, Int> {
    let n = logits.dims()[0];
    logits.argmax(1).reshape([n])
}

/// 计算准确率（返回 0.0..1.0 的 f32）。
pub fn accuracy(predictions: &[i32], labels: &[i32]) -> f32 {
    let correct = predictions
        .iter()
        .zip(labels.iter())
        .filter(|(p, l)| p == l)
        .count();
    correct as f32 / predictions.len() as f32
}

// ──────────────────────────── SGD 更新 ────────────────────────────

/// 一步 SGD 训练。返回 (loss_value, accuracy)。
pub fn train_step<AB: AutodiffBackend>(
    weights: &mut CnnWeights<AB>,
    images: Tensor<AB, 4>,
    labels: Tensor<AB, 1, Int>,
    lr: f64,
) -> (f32, f32) {
    // ---------- 前向 ----------
    let logits = forward(weights, images);
    let loss = cross_entropy_loss(logits.clone(), labels.clone());
    let loss_val: f32 = loss.clone().into_scalar().elem();

    // 准确率（在内部后端计算，不影响计算图）
    let preds = predict(logits.clone().inner());
    let pred_data: Vec<i32> = preds.into_data().to_vec().expect("pred data conversion");
    let label_data: Vec<i32> = labels
        .clone()
        .inner()
        .into_data()
        .to_vec()
        .expect("label data conversion");
    let acc = accuracy(&pred_data, &label_data);

    // ---------- 反向 ----------
    let grads = loss.backward();

    // ---------- SGD 更新每组参数 ----------
    macro_rules! sgd_update {
        ($field:ident) => {{
            let grad = weights
                .$field
                .grad(&grads)
                .expect(concat!("grad for ", stringify!($field)));
            let inner = weights.$field.clone().inner() - grad.mul_scalar(lr);
            weights.$field = Tensor::from_inner(inner).require_grad();
        }};
    }

    sgd_update!(conv1_w);
    sgd_update!(conv1_b);
    sgd_update!(conv2_w);
    sgd_update!(conv2_b);
    sgd_update!(fc1_w);
    sgd_update!(fc1_b);
    sgd_update!(fc2_w);
    sgd_update!(fc2_b);

    (loss_val, acc)
}

// ──────────────────────────── 手写算子 ────────────────────────────

/// im2col + matmul 实现的 2D 卷积（无 padding，stride=1）。
///
/// input:  [N, C_in, H, W]
/// weight: [C_out, C_in, KH, KW]
/// bias:   [C_out]
/// output: [N, C_out, H-KH+1, W-KW+1]
fn conv2d<B: Backend>(
    input: Tensor<B, 4>,
    weight: Tensor<B, 4>,
    bias: Tensor<B, 1>,
) -> Tensor<B, 4> {
    let [n, c_in, h, w] = input.dims();
    let [c_out, _, kh, kw] = weight.dims();
    let h_out = h - kh + 1;
    let w_out = w - kw + 1;
    let spatial = h_out * w_out;

    // ── im2col ──
    // 对每个核位置 (ki, kj)，narrow 出 [N, C_in, H_out, W_out]，
    // 然后 reshape 为 [N, C_in, spatial]。
    // 拼接 KH×KW 份后得到 [N, KH*KW*C_in, spatial]。
    let mut cols: Vec<Tensor<B, 3>> = Vec::with_capacity(kh * kw);
    for ki in 0..kh {
        for kj in 0..kw {
            let patch = input
                .clone()
                .narrow(2, ki, h_out)
                .narrow(3, kj, w_out)
                .reshape([n, c_in, spatial]);
            cols.push(patch);
        }
    }
    let col_matrix = Tensor::cat(cols, 1); // [N, KH*KW*C_in, spatial]

    // ── weight 变形 ──
    // [C_out, C_in, KH, KW] → swap_dims → [C_out, KH, KW, C_in] → reshape [C_out, KH*KW*C_in]
    let weight_2d = weight
        .swap_dims(1, 2) // [C_out, KH, C_in, KW]
        .swap_dims(2, 3) // [C_out, KH, KW, C_in]
        .reshape([c_out, kh * kw * c_in]);

    // ── matmul：[1, C_out, KH*KW*C_in] × [N, KH*KW*C_in, spatial] → [N, C_out, spatial] ──
    let weight_3d = weight_2d.reshape([1, c_out, kh * kw * c_in]);
    let output = weight_3d.matmul(col_matrix);

    // ── 加偏置 ──
    let bias_3d = bias.reshape([1, c_out, 1]);
    let output = output + bias_3d;

    output.reshape([n, c_out, h_out, w_out])
}

/// 2×2 最大池化（stride=2），使用 reshape + max_dim 实现。
///
/// 原理：
///   1. [N, C, H, W] → reshape [N, C, H, W/2, 2] → max_dim(4) → [N, C, H, W/2]
///   2. [N, C, H, W/2] → reshape [N, C, H/2, 2, W/2] → max_dim(3) → [N, C, H/2, W/2]
fn max_pool_2x2<B: Backend>(input: Tensor<B, 4>) -> Tensor<B, 4> {
    let [n, c, h, w] = input.dims();
    let h2 = h / 2;
    let w2 = w / 2;

    // 截断到偶数尺寸
    let x = input.narrow(2, 0, h2 * 2).narrow(3, 0, w2 * 2);

    // 宽度方向池化
    let x = x.reshape([n, c, h2 * 2, w2, 2]);
    let x = x.max_dim(4).reshape([n, c, h2 * 2, w2]); // squeeze dim 4

    // 高度方向池化
    let x = x.reshape([n, c, h2, 2, w2]);
    let x = x.max_dim(3).reshape([n, c, h2, w2]); // squeeze dim 3

    x
}

/// 全连接层: output = input @ weight^T + bias
///
/// input:  [N, in_features]
/// weight: [out_features, in_features]
/// bias:   [out_features]
/// output: [N, out_features]
fn linear<B: Backend>(
    input: Tensor<B, 2>,
    weight: Tensor<B, 2>,
    bias: Tensor<B, 1>,
) -> Tensor<B, 2> {
    let [_n, _] = input.dims();
    let [out_f, _] = weight.dims();
    // input @ weight^T → [N, out_features]
    let wt = weight.transpose(); // [in_features, out_features]
    let out = input.matmul(wt);
    let bias_2d = bias.reshape([1, out_f]);
    out + bias_2d
}

/// 4D ReLU: max(0, x)
fn relu<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
    x.clamp_min(0.0)
}

/// 2D ReLU
fn relu_2d<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.clamp_min(0.0)
}
