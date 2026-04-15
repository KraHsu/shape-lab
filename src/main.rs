mod canvas;
mod cnn;

use crate::canvas::Canvas;
use crate::canvas::color::Color;
use crate::canvas::shape::{Circle, Rectangle, Triangle};
use crate::cnn::CnnWeights;

use anyhow::Result;
use burn::backend::{Autodiff, Wgpu};
use burn::prelude::ElementConversion;
use burn::tensor::{Int, Tensor};
use rand::prelude::*;
use tracing::info;
use tracing_subscriber::{EnvFilter, fmt};

type InnerBackend = Wgpu;
type AB = Autodiff<InnerBackend>;

const HEIGHT: u32 = 28;
const WIDTH: u32 = HEIGHT;
const SAMPLES_PER_SHAPE: usize = 200;
const SHAPES: usize = 3;

const DATASET_RRD: &str = "shape_dataset.rrd";
const TRAIN_RATIO: f32 = 0.8;
const EPOCHS: usize = 2000;
const LEARNING_RATE: f64 = 0.005;
const INFERENCE_SAMPLES: usize = 12;

// ──────────────────────────── ShapeLabel ────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum ShapeLabel {
    Circle = 0,
    Rectangle = 1,
    Triangle = 2,
}

impl ShapeLabel {
    pub const COUNT: usize = 3;

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Circle),
            1 => Some(Self::Rectangle),
            2 => Some(Self::Triangle),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Circle => "circle",
            Self::Rectangle => "rectangle",
            Self::Triangle => "triangle",
        }
    }
}

// ──────────────────────────── Dataset ────────────────────────────

struct Dataset<B: burn::prelude::Backend> {
    images: Tensor<B, 4>,
    labels: Tensor<B, 1, Int>,
}

impl<B: burn::prelude::Backend> Dataset<B> {
    fn len(&self) -> usize {
        self.images.dims()[0]
    }

    /// 按索引范围切片出子集。
    fn slice(&self, start: usize, end: usize) -> Dataset<B> {
        let images = self.images.clone().narrow(0, start, end - start);
        let labels = self.labels.clone().narrow(0, start, end - start);
        Dataset { images, labels }
    }
}

// ──────────────────────────── main ────────────────────────────

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    info!("Application started");

    let mut rng = rand::rng();
    let device: <AB as burn::prelude::Backend>::Device = Default::default();
    let mut canvas = Canvas::new(WIDTH, HEIGHT);

    // ────── Rerun: 实时 viewer 连接 ──────
    let rec = rerun::RecordingStreamBuilder::new("shape_classifier")
        .connect_grpc()
        .unwrap_or_else(|e| {
            tracing::warn!("Rerun Viewer connection failed ({e}), using in-memory sink");
            rerun::RecordingStreamBuilder::new("shape_classifier")
                .buffered()
                .expect("buffered stream")
        });

    // ────── Rerun: 数据集保存到 .rrd 文件 ──────
    let dataset_rec = rerun::RecordingStreamBuilder::new("shape_dataset").save(DATASET_RRD)?;
    info!(path = DATASET_RRD, "Dataset .rrd file created");

    // ══════════════════════ 阶段 1: 生成数据集 → .rrd ══════════════════════

    let total = SAMPLES_PER_SHAPE * SHAPES;
    info!(
        samples = total,
        width = WIDTH,
        height = HEIGHT,
        classes = ShapeLabel::COUNT,
        "Generating dataset"
    );

    let (image_data, label_data) = generate_raw_data(&mut rng, &mut canvas, &rec, &dataset_rec)?;

    // 显式 drop 以确保 .rrd 写完
    drop(dataset_rec);
    info!(path = DATASET_RRD, samples = total, "Dataset saved to .rrd");

    // ══════════════════════ 阶段 2: 内存数据 → 张量 ══════════════════════

    let dataset = Dataset::<AB> {
        images: Tensor::<AB, 1>::from_floats(image_data.as_slice(), &device).reshape([
            total,
            3,
            HEIGHT as usize,
            WIDTH as usize,
        ]),
        labels: Tensor::<AB, 1, Int>::from_data(label_data.as_slice(), &device),
    };

    // 打乱并拆分 train / test
    let perm = {
        let mut idx: Vec<usize> = (0..total).collect();
        idx.shuffle(&mut rng);
        idx
    };
    let dataset = shuffle_dataset(&dataset, &perm, &device);
    let train_end = (total as f32 * TRAIN_RATIO) as usize;

    let train_ds = dataset.slice(0, train_end);
    let test_ds = dataset.slice(train_end, total);
    info!(
        train = train_ds.len(),
        test = test_ds.len(),
        "Dataset split"
    );

    // ══════════════════════ 阶段 3: 训练 CNN ══════════════════════

    info!(epochs = EPOCHS, lr = LEARNING_RATE, "Starting training");

    let mut weights = CnnWeights::<AB>::init(&device);

    for epoch in 0..EPOCHS {
        // ---- 训练 ----
        let (train_loss, train_acc) = cnn::train_step(
            &mut weights,
            train_ds.images.clone(),
            train_ds.labels.clone(),
            LEARNING_RATE,
        );

        // ---- 测试 (在内部后端上做前向，无需梯度) ----
        let test_logits = cnn::forward(&weights, test_ds.images.clone());
        let test_loss_val: f32 =
            cnn::cross_entropy_loss(test_logits.clone(), test_ds.labels.clone())
                .into_scalar()
                .elem();
        let test_preds = cnn::predict(test_logits.inner());
        let test_pred_vec: Vec<i32> = test_preds.into_data().to_vec().expect("test preds");
        let test_label_vec: Vec<i32> = test_ds
            .labels
            .clone()
            .inner()
            .into_data()
            .to_vec()
            .expect("test labels");
        let test_acc = cnn::accuracy(&test_pred_vec, &test_label_vec);

        // ---- Rerun 可视化训练过程 ----
        rec.set_time_sequence("epoch", epoch as i64);

        rec.log("training/loss", &rerun::Scalars::new([train_loss as f64]))?;
        rec.log(
            "training/accuracy",
            &rerun::Scalars::new([train_acc as f64]),
        )?;
        rec.log(
            "validation/loss",
            &rerun::Scalars::new([test_loss_val as f64]),
        )?;
        rec.log(
            "validation/accuracy",
            &rerun::Scalars::new([test_acc as f64]),
        )?;

        if epoch % 5 == 0 || epoch == EPOCHS - 1 {
            info!(
                epoch,
                train_loss,
                train_acc = format!("{:.1}%", train_acc * 100.0),
                test_loss = test_loss_val,
                test_acc = format!("{:.1}%", test_acc * 100.0),
                "Epoch"
            );
        }
    }

    // ══════════════════════ 阶段 4: 推理可视化 ══════════════════════

    info!(samples = INFERENCE_SAMPLES, "Running inference demo");
    run_inference_demo(&mut rng, &mut canvas, &weights, &device, &rec)?;

    info!("Done — open Rerun Viewer to inspect results");
    info!("Dataset .rrd can be viewed later: rerun {DATASET_RRD}");
    Ok(())
}

// ──────────────────────────── 数据集生成 ────────────────────────────

/// 生成原始 f32 图像数据与 i64 标签。
/// 同时将样本写入实时 viewer (`rec`) 和持久化 .rrd 文件 (`rrd_rec`)。
fn generate_raw_data(
    rng: &mut impl Rng,
    canvas: &mut Canvas,
    rec: &rerun::RecordingStream,
    rrd_rec: &rerun::RecordingStream,
) -> Result<(Vec<f32>, Vec<i64>)> {
    let total = SAMPLES_PER_SHAPE * SHAPES;
    let mut image_data = Vec::with_capacity(total * (WIDTH * HEIGHT * 3) as usize);
    let mut label_data = Vec::with_capacity(total);

    for round in 0..SAMPLES_PER_SHAPE {
        // Circle
        canvas.clear(Color::BLACK);
        let circle = random_circle(rng, WIDTH as f32, HEIGHT as f32);
        canvas.render_shape(&circle);
        image_data.extend(canvas_to_chw_f32(canvas));
        label_data.push(ShapeLabel::Circle as i64);
        log_sample_to_rerun(rec, round as i64, ShapeLabel::Circle, canvas)?;
        log_sample_to_rerun(rrd_rec, round as i64, ShapeLabel::Circle, canvas)?;

        // Rectangle
        canvas.clear(Color::BLACK);
        let rect = random_rectangle(rng, WIDTH as f32, HEIGHT as f32);
        canvas.render_shape(&rect);
        image_data.extend(canvas_to_chw_f32(canvas));
        label_data.push(ShapeLabel::Rectangle as i64);
        log_sample_to_rerun(rec, round as i64, ShapeLabel::Rectangle, canvas)?;
        log_sample_to_rerun(rrd_rec, round as i64, ShapeLabel::Rectangle, canvas)?;

        // Triangle
        canvas.clear(Color::BLACK);
        let tri = random_triangle(rng, WIDTH as f32, HEIGHT as f32);
        canvas.render_shape(&tri);
        image_data.extend(canvas_to_chw_f32(canvas));
        label_data.push(ShapeLabel::Triangle as i64);
        log_sample_to_rerun(rec, round as i64, ShapeLabel::Triangle, canvas)?;
        log_sample_to_rerun(rrd_rec, round as i64, ShapeLabel::Triangle, canvas)?;
    }

    Ok((image_data, label_data))
}

// ──────────────────────────── 推理交互 ────────────────────────────

fn run_inference_demo(
    rng: &mut impl Rng,
    canvas: &mut Canvas,
    weights: &CnnWeights<AB>,
    device: &<AB as burn::prelude::Backend>::Device,
    rec: &rerun::RecordingStream,
) -> Result<()> {
    for i in 0..INFERENCE_SAMPLES {
        // 随机选一个类别
        let class_id: u8 = rng.random_range(0..3);
        let true_label = ShapeLabel::from_u8(class_id).unwrap();

        canvas.clear(Color::BLACK);
        match true_label {
            ShapeLabel::Circle => {
                canvas.render_shape(&random_circle(rng, WIDTH as f32, HEIGHT as f32));
            }
            ShapeLabel::Rectangle => {
                canvas.render_shape(&random_rectangle(rng, WIDTH as f32, HEIGHT as f32));
            }
            ShapeLabel::Triangle => {
                canvas.render_shape(&random_triangle(rng, WIDTH as f32, HEIGHT as f32));
            }
        }

        // 构造输入张量
        let chw = canvas_to_chw_f32(canvas);
        let input = Tensor::<AB, 1>::from_floats(chw.as_slice(), device).reshape([
            1,
            3,
            HEIGHT as usize,
            WIDTH as usize,
        ]);

        // 推理
        let logits = cnn::forward(weights, input);
        let logits_inner = logits.inner();

        // softmax 概率
        let max_val = logits_inner.clone().max_dim(1);
        let shifted = logits_inner.clone() - max_val;
        let exp = shifted.exp();
        let sum_exp = exp.clone().sum_dim(1);
        let probs = exp / sum_exp;
        let prob_vec: Vec<f32> = probs.reshape([3]).into_data().to_vec().expect("probs");

        let pred_label_id = logits_inner
            .argmax(1)
            .reshape([1])
            .into_data()
            .to_vec::<i32>()
            .expect("pred")[0] as u8;
        let pred_label = ShapeLabel::from_u8(pred_label_id).unwrap();
        let correct = pred_label == true_label;

        // Rerun 可视化
        rec.set_time_sequence("inference_idx", i as i64);
        rec.log("inference/image", &Into::<rerun::Image>::into(&*canvas))?;
        rec.log(
            "inference/prediction",
            &rerun::TextDocument::new(format!(
                "True: {}\nPred: {} {}\n\n  circle:    {:.1}%\n  rectangle: {:.1}%\n  triangle:  {:.1}%",
                true_label.name(),
                pred_label.name(),
                if correct { "✓" } else { "✗" },
                prob_vec[0] * 100.0,
                prob_vec[1] * 100.0,
                prob_vec[2] * 100.0,
            )),
        )?;
        rec.log(
            "inference/probabilities/circle",
            &rerun::Scalars::new([prob_vec[0] as f64]),
        )?;
        rec.log(
            "inference/probabilities/rectangle",
            &rerun::Scalars::new([prob_vec[1] as f64]),
        )?;
        rec.log(
            "inference/probabilities/triangle",
            &rerun::Scalars::new([prob_vec[2] as f64]),
        )?;

        info!(
            sample = i,
            true_label = true_label.name(),
            pred_label = pred_label.name(),
            correct,
            "Inference"
        );
    }
    Ok(())
}

// ──────────────────────────── 工具函数 ────────────────────────────

fn shuffle_dataset(
    ds: &Dataset<AB>,
    perm: &[usize],
    device: &<AB as burn::prelude::Backend>::Device,
) -> Dataset<AB> {
    let _n = perm.len();
    let idx_tensor = Tensor::<AB, 1, Int>::from_data(
        perm.iter()
            .map(|&i| i as i64)
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    );

    // select 逐个采样（简单但可行，数据量不大）
    let images = ds.images.clone().select(0, idx_tensor.clone());
    let labels = ds.labels.clone().select(0, idx_tensor);
    Dataset { images, labels }
}

fn log_sample_to_rerun(
    rec: &rerun::RecordingStream,
    sample_idx: i64,
    label: ShapeLabel,
    canvas: &Canvas,
) -> Result<()> {
    rec.set_time_sequence("sample_idx", sample_idx);

    let class_path = format!("dataset/{}", label.name());
    rec.log(class_path.as_str(), &Into::<rerun::Image>::into(canvas))?;

    rec.log(
        format!("{}/label", class_path).as_str(),
        &rerun::TextDocument::new(format!(
            "sample_idx: {}\nclass_id: {}\nclass_name: {}",
            sample_idx,
            label as u8,
            label.name()
        )),
    )?;

    Ok(())
}

impl From<&Canvas> for rerun::Image {
    fn from(canvas: &Canvas) -> Self {
        rerun::Image::from_rgba32(canvas.pixels(), [canvas.width(), canvas.height()])
    }
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn,nn_rs=info"));

    fmt()
        .with_env_filter(filter)
        .with_target(true)
        .with_thread_ids(true)
        .with_line_number(true)
        .init();
}

fn shape_color() -> Color {
    Color::rgb(255, 255, 255)
}

fn random_circle(rng: &mut impl Rng, width: f32, height: f32) -> Circle {
    let radius = rng.random_range((width / 7.0)..(width / 4.0));
    let cx = rng.random_range(radius..(width - radius));
    let cy = rng.random_range(radius..(height - radius));
    Circle {
        cx,
        cy,
        radius,
        color: shape_color(),
    }
}

fn random_rectangle(rng: &mut impl Rng, width: f32, height: f32) -> Rectangle {
    let rect_w = rng.random_range((width / 4.0)..(width / 2.0));
    let rect_h = rng.random_range((height / 4.0)..(height / 2.0));
    let x = rng.random_range(1.0..(width - rect_w - 1.0));
    let y = rng.random_range(1.0..(height - rect_h - 1.0));
    Rectangle {
        x,
        y,
        width: rect_w,
        height: rect_h,
        color: shape_color(),
    }
}

fn random_triangle(rng: &mut impl Rng, width: f32, height: f32) -> Triangle {
    loop {
        let margin = 2.0;
        let x1 = rng.random_range(margin..(width - margin));
        let y1 = rng.random_range(margin..(height - margin));
        let x2 = rng.random_range(margin..(width - margin));
        let y2 = rng.random_range(margin..(height - margin));
        let x3 = rng.random_range(margin..(width - margin));
        let y3 = rng.random_range(margin..(height - margin));

        let area = ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)).abs() * 0.5;
        if area >= 18.0 {
            return Triangle {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
                color: shape_color(),
            };
        }
    }
}

fn canvas_to_chw_f32(canvas: &Canvas) -> Vec<f32> {
    let pixels = canvas.pixels();
    let mut data = vec![0.0f32; (WIDTH * HEIGHT * 3) as usize];
    for c in 0..3 {
        for h in 0..HEIGHT {
            for w in 0..WIDTH {
                let dst = (c * WIDTH * HEIGHT + h * WIDTH + w) as usize;
                let src = ((h * WIDTH + w) * 4 + c) as usize;
                data[dst] = pixels[src] as f32 / 255.0;
            }
        }
    }
    data
}
