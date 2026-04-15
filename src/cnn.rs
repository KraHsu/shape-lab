use burn::prelude::{Backend, ElementConversion};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Distribution, Int, Tensor};

/// 卷积与全连接层的可训练参数。
pub struct CnnWeights<B: Backend> {
    pub conv1_w: Tensor<B, 4>,
    pub conv1_b: Tensor<B, 1>,
    pub conv2_w: Tensor<B, 4>,
    pub conv2_b: Tensor<B, 1>,
    pub fc1_w: Tensor<B, 2>,
    pub fc1_b: Tensor<B, 1>,
    pub fc2_w: Tensor<B, 2>,
    pub fc2_b: Tensor<B, 1>,
}

impl<B: AutodiffBackend> CnnWeights<B> {
    /// 使用 He 初始化，并为所有参数开启梯度。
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

/// 执行完整前向传播，返回 logits `[N, 3]`。
pub fn forward<B: Backend>(w: &CnnWeights<B>, x: Tensor<B, 4>) -> Tensor<B, 2> {
    let x = conv2d(x, w.conv1_w.clone(), w.conv1_b.clone());
    let x = relu(x);
    let x = max_pool_2x2(x);

    let x = conv2d(x, w.conv2_w.clone(), w.conv2_b.clone());
    let x = relu(x);
    let x = max_pool_2x2(x);

    let [n, _c, _h, _w] = x.dims();
    let x = x.reshape([n, 16 * 5 * 5]);

    let x = linear(x, w.fc1_w.clone(), w.fc1_b.clone());
    let x = relu_2d(x);

    linear(x, w.fc2_w.clone(), w.fc2_b.clone())
}

/// 计算数值稳定的交叉熵损失。
pub fn cross_entropy_loss<B: Backend>(
    logits: Tensor<B, 2>,
    labels: Tensor<B, 1, Int>,
) -> Tensor<B, 1> {
    let [n, _c] = logits.dims();

    let max_val = logits.clone().max_dim(1);
    let shifted = logits.clone() - max_val;
    let log_sum_exp = shifted.clone().exp().sum_dim(1).log();
    let log_softmax = shifted - log_sum_exp;

    let labels_2d: Tensor<B, 2, Int> = labels.reshape([n, 1]);
    let nll = log_softmax.gather(1, labels_2d);

    nll.mul_scalar(-1.0).mean()
}

/// 从 logits 生成预测标签 `[N]`。
pub fn predict<B: Backend>(logits: Tensor<B, 2>) -> Tensor<B, 1, Int> {
    let n = logits.dims()[0];
    logits.argmax(1).reshape([n])
}

/// 计算预测结果的准确率。
pub fn accuracy(predictions: &[i32], labels: &[i32]) -> f32 {
    let correct = predictions
        .iter()
        .zip(labels.iter())
        .filter(|(p, l)| p == l)
        .count();
    correct as f32 / predictions.len() as f32
}

/// 执行一次 SGD 更新，返回 `(loss, accuracy)`。
pub fn train_step<AB: AutodiffBackend>(
    weights: &mut CnnWeights<AB>,
    images: Tensor<AB, 4>,
    labels: Tensor<AB, 1, Int>,
    lr: f64,
) -> (f32, f32) {
    let logits = forward(weights, images);
    let loss = cross_entropy_loss(logits.clone(), labels.clone());
    let loss_val: f32 = loss.clone().into_scalar().elem();

    let preds = predict(logits.clone().inner());
    let pred_data: Vec<i32> = preds.into_data().to_vec().expect("pred data conversion");
    let label_data: Vec<i32> = labels
        .clone()
        .inner()
        .into_data()
        .to_vec()
        .expect("label data conversion");
    let acc = accuracy(&pred_data, &label_data);

    let grads = loss.backward();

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

/// 使用 `im2col + matmul` 实现二维卷积。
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
    let col_matrix = Tensor::cat(cols, 1);

    let weight_2d = weight
        .swap_dims(1, 2)
        .swap_dims(2, 3)
        .reshape([c_out, kh * kw * c_in]);

    let weight_3d = weight_2d.reshape([1, c_out, kh * kw * c_in]);
    let output = weight_3d.matmul(col_matrix);

    let bias_3d = bias.reshape([1, c_out, 1]);
    let output = output + bias_3d;

    output.reshape([n, c_out, h_out, w_out])
}

/// 使用 `reshape + max_dim` 实现 2x2 最大池化。
fn max_pool_2x2<B: Backend>(input: Tensor<B, 4>) -> Tensor<B, 4> {
    let [n, c, h, w] = input.dims();
    let h2 = h / 2;
    let w2 = w / 2;

    let x = input.narrow(2, 0, h2 * 2).narrow(3, 0, w2 * 2);

    let x = x.reshape([n, c, h2 * 2, w2, 2]);
    let x = x.max_dim(4).reshape([n, c, h2 * 2, w2]);

    let x = x.reshape([n, c, h2, 2, w2]);
    let x = x.max_dim(3).reshape([n, c, h2, w2]);

    x
}

/// 计算全连接层输出 `input @ weight^T + bias`。
fn linear<B: Backend>(
    input: Tensor<B, 2>,
    weight: Tensor<B, 2>,
    bias: Tensor<B, 1>,
) -> Tensor<B, 2> {
    let [_n, _] = input.dims();
    let [out_f, _] = weight.dims();
    let wt = weight.transpose();
    let out = input.matmul(wt);
    let bias_2d = bias.reshape([1, out_f]);
    out + bias_2d
}

fn relu<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
    x.clamp_min(0.0)
}

fn relu_2d<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.clamp_min(0.0)
}
