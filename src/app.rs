use crate::canvas::Canvas;
use crate::canvas::color::Color;
use crate::canvas::shape::{Circle, Rectangle, Triangle};
use crate::cnn::{self, CnnWeights};

use anyhow::Result;
use burn::backend::{Autodiff, Wgpu};
use burn::prelude::{Backend, ElementConversion};
use burn::tensor::{Int, Tensor};
use rand::prelude::*;
use tracing::info;
use tracing_subscriber::{EnvFilter, fmt};

pub type InnerBackend = Wgpu;
pub type AppBackend = Autodiff<InnerBackend>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    Dataset,
    Train,
    Run,
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub width: u32,
    pub height: u32,
    pub samples_per_shape: usize,
    pub dataset_rrd: String,
    pub train_ratio: f32,
    pub epochs: usize,
    pub learning_rate: f64,
    pub inference_samples: usize,
    pub connect_viewer: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            width: 28,
            height: 28,
            samples_per_shape: 200,
            dataset_rrd: "shape_dataset.rrd".to_string(),
            train_ratio: 0.8,
            epochs: 2000,
            learning_rate: 0.005,
            inference_samples: 12,
            connect_viewer: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub mode: RunMode,
    pub app: AppConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum ShapeLabel {
    Circle = 0,
    Rectangle = 1,
    Triangle = 2,
}

impl ShapeLabel {
    const COUNT: usize = 3;

    fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Circle),
            1 => Some(Self::Rectangle),
            2 => Some(Self::Triangle),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Circle => "circle",
            Self::Rectangle => "rectangle",
            Self::Triangle => "triangle",
        }
    }
}

struct Dataset<B: Backend> {
    images: Tensor<B, 4>,
    labels: Tensor<B, 1, Int>,
}

impl<B: Backend> Dataset<B> {
    fn len(&self) -> usize {
        self.images.dims()[0]
    }

    fn slice(&self, start: usize, end: usize) -> Self {
        let images = self.images.clone().narrow(0, start, end - start);
        let labels = self.labels.clone().narrow(0, start, end - start);
        Self { images, labels }
    }
}

pub async fn run(config: RunConfig) -> Result<()> {
    init_tracing();

    let app = &config.app;
    let total_samples = app.samples_per_shape * ShapeLabel::COUNT;
    let mut rng = rand::rng();
    let device: <AppBackend as Backend>::Device = Default::default();
    let mut canvas = Canvas::new(app.width, app.height);

    let live_rec = build_live_recording(app.connect_viewer);
    let dataset_rec =
        rerun::RecordingStreamBuilder::new("shape_dataset").save(app.dataset_rrd.as_str())?;

    info!(
        width = app.width,
        height = app.height,
        samples_per_shape = app.samples_per_shape,
        total_samples,
        mode = ?config.mode,
        "starting pipeline"
    );

    let (image_data, label_data) =
        generate_raw_data(&mut rng, &mut canvas, app, &live_rec, &dataset_rec)?;
    drop(dataset_rec);

    info!(path = app.dataset_rrd.as_str(), "dataset recording saved");

    if matches!(config.mode, RunMode::Dataset) {
        info!("dataset command finished");
        return Ok(());
    }

    let dataset = build_dataset(&image_data, &label_data, app, &device);
    let dataset = shuffle_dataset(&dataset, total_samples, &mut rng, &device);
    let train_end = (total_samples as f32 * app.train_ratio) as usize;
    let train_ds = dataset.slice(0, train_end);
    let test_ds = dataset.slice(train_end, total_samples);

    info!(
        train = train_ds.len(),
        test = test_ds.len(),
        epochs = app.epochs,
        learning_rate = app.learning_rate,
        "training model"
    );

    let weights = train_model(app, &live_rec, &train_ds, &test_ds, &device);

    if matches!(config.mode, RunMode::Train) {
        info!("training command finished");
        return Ok(());
    }

    info!(samples = app.inference_samples, "running inference demo");
    run_inference_demo(&mut rng, &mut canvas, &weights, &device, &live_rec, app)?;

    info!("pipeline finished");
    Ok(())
}

fn build_live_recording(connect_viewer: bool) -> rerun::RecordingStream {
    let builder = rerun::RecordingStreamBuilder::new("shape_classifier");

    if connect_viewer {
        builder.connect_grpc().unwrap_or_else(|error| {
            tracing::warn!("failed to connect to Rerun Viewer ({error}), using buffered stream");
            rerun::RecordingStreamBuilder::new("shape_classifier")
                .buffered()
                .expect("buffered stream")
        })
    } else {
        builder.buffered().expect("buffered stream")
    }
}

fn build_dataset(
    image_data: &[f32],
    label_data: &[i64],
    app: &AppConfig,
    device: &<AppBackend as Backend>::Device,
) -> Dataset<AppBackend> {
    let total_samples = app.samples_per_shape * ShapeLabel::COUNT;

    Dataset {
        images: Tensor::<AppBackend, 1>::from_floats(image_data, device).reshape([
            total_samples,
            3,
            app.height as usize,
            app.width as usize,
        ]),
        labels: Tensor::<AppBackend, 1, Int>::from_data(label_data, device),
    }
}

fn train_model(
    app: &AppConfig,
    rec: &rerun::RecordingStream,
    train_ds: &Dataset<AppBackend>,
    test_ds: &Dataset<AppBackend>,
    device: &<AppBackend as Backend>::Device,
) -> CnnWeights<AppBackend> {
    let mut weights = CnnWeights::<AppBackend>::init(device);

    for epoch in 0..app.epochs {
        let (train_loss, train_acc) = cnn::train_step(
            &mut weights,
            train_ds.images.clone(),
            train_ds.labels.clone(),
            app.learning_rate,
        );

        let test_logits = cnn::forward(&weights, test_ds.images.clone());
        let test_loss: f32 = cnn::cross_entropy_loss(test_logits.clone(), test_ds.labels.clone())
            .into_scalar()
            .elem();
        let test_predictions = cnn::predict(test_logits.inner());
        let test_pred_vec: Vec<i32> = test_predictions
            .into_data()
            .to_vec()
            .expect("test predictions");
        let test_label_vec: Vec<i32> = test_ds
            .labels
            .clone()
            .inner()
            .into_data()
            .to_vec()
            .expect("test labels");
        let test_acc = cnn::accuracy(&test_pred_vec, &test_label_vec);

        rec.set_time_sequence("epoch", epoch as i64);
        let _ = rec.log("training/loss", &rerun::Scalars::new([train_loss as f64]));
        let _ = rec.log(
            "training/accuracy",
            &rerun::Scalars::new([train_acc as f64]),
        );
        let _ = rec.log("validation/loss", &rerun::Scalars::new([test_loss as f64]));
        let _ = rec.log(
            "validation/accuracy",
            &rerun::Scalars::new([test_acc as f64]),
        );

        if epoch % 5 == 0 || epoch + 1 == app.epochs {
            info!(
                epoch,
                train_loss,
                train_acc = format!("{:.1}%", train_acc * 100.0),
                test_loss,
                test_acc = format!("{:.1}%", test_acc * 100.0),
                "epoch complete"
            );
        }
    }

    weights
}

fn generate_raw_data(
    rng: &mut impl Rng,
    canvas: &mut Canvas,
    app: &AppConfig,
    live_rec: &rerun::RecordingStream,
    dataset_rec: &rerun::RecordingStream,
) -> Result<(Vec<f32>, Vec<i64>)> {
    let total_samples = app.samples_per_shape * ShapeLabel::COUNT;
    let image_size = (app.width * app.height * 3) as usize;
    let mut image_data = Vec::with_capacity(total_samples * image_size);
    let mut label_data = Vec::with_capacity(total_samples);

    for round in 0..app.samples_per_shape {
        canvas.clear(Color::BLACK);
        let circle = random_circle(rng, app.width as f32, app.height as f32);
        canvas.render_shape(&circle);
        image_data.extend(canvas_to_chw_f32(canvas, app.width, app.height));
        label_data.push(ShapeLabel::Circle as i64);
        log_sample(live_rec, round as i64, ShapeLabel::Circle, canvas)?;
        log_sample(dataset_rec, round as i64, ShapeLabel::Circle, canvas)?;

        canvas.clear(Color::BLACK);
        let rectangle = random_rectangle(rng, app.width as f32, app.height as f32);
        canvas.render_shape(&rectangle);
        image_data.extend(canvas_to_chw_f32(canvas, app.width, app.height));
        label_data.push(ShapeLabel::Rectangle as i64);
        log_sample(live_rec, round as i64, ShapeLabel::Rectangle, canvas)?;
        log_sample(dataset_rec, round as i64, ShapeLabel::Rectangle, canvas)?;

        canvas.clear(Color::BLACK);
        let triangle = random_triangle(rng, app.width as f32, app.height as f32);
        canvas.render_shape(&triangle);
        image_data.extend(canvas_to_chw_f32(canvas, app.width, app.height));
        label_data.push(ShapeLabel::Triangle as i64);
        log_sample(live_rec, round as i64, ShapeLabel::Triangle, canvas)?;
        log_sample(dataset_rec, round as i64, ShapeLabel::Triangle, canvas)?;
    }

    Ok((image_data, label_data))
}

fn run_inference_demo(
    rng: &mut impl Rng,
    canvas: &mut Canvas,
    weights: &CnnWeights<AppBackend>,
    device: &<AppBackend as Backend>::Device,
    rec: &rerun::RecordingStream,
    app: &AppConfig,
) -> Result<()> {
    for index in 0..app.inference_samples {
        let true_label =
            ShapeLabel::from_u8(rng.random_range(0..ShapeLabel::COUNT as u8)).expect("shape label");

        canvas.clear(Color::BLACK);
        match true_label {
            ShapeLabel::Circle => {
                let circle = random_circle(rng, app.width as f32, app.height as f32);
                canvas.render_shape(&circle);
            }
            ShapeLabel::Rectangle => {
                let rectangle = random_rectangle(rng, app.width as f32, app.height as f32);
                canvas.render_shape(&rectangle);
            }
            ShapeLabel::Triangle => {
                let triangle = random_triangle(rng, app.width as f32, app.height as f32);
                canvas.render_shape(&triangle);
            }
        }

        let chw = canvas_to_chw_f32(canvas, app.width, app.height);
        let input = Tensor::<AppBackend, 1>::from_floats(chw.as_slice(), device).reshape([
            1,
            3,
            app.height as usize,
            app.width as usize,
        ]);

        let logits = cnn::forward(weights, input);
        let logits_inner = logits.inner();
        let max_val = logits_inner.clone().max_dim(1);
        let shifted = logits_inner.clone() - max_val;
        let exp = shifted.exp();
        let sum_exp = exp.clone().sum_dim(1);
        let probabilities = exp / sum_exp;
        let probability_vec: Vec<f32> = probabilities
            .reshape([ShapeLabel::COUNT])
            .into_data()
            .to_vec()
            .expect("probabilities");

        let predicted_id = logits_inner
            .argmax(1)
            .reshape([1])
            .into_data()
            .to_vec::<i32>()
            .expect("prediction")[0] as u8;
        let predicted_label = ShapeLabel::from_u8(predicted_id).expect("predicted label");
        let is_correct = predicted_label == true_label;

        rec.set_time_sequence("inference_idx", index as i64);
        rec.log("inference/image", &Into::<rerun::Image>::into(&*canvas))?;
        rec.log(
            "inference/prediction",
            &rerun::TextDocument::new(format!(
                "true: {}\npred: {} {}\n\ncircle:    {:.1}%\nrectangle: {:.1}%\ntriangle:  {:.1}%",
                true_label.name(),
                predicted_label.name(),
                if is_correct { "✓" } else { "✗" },
                probability_vec[0] * 100.0,
                probability_vec[1] * 100.0,
                probability_vec[2] * 100.0,
            )),
        )?;
        rec.log(
            "inference/probabilities/circle",
            &rerun::Scalars::new([probability_vec[0] as f64]),
        )?;
        rec.log(
            "inference/probabilities/rectangle",
            &rerun::Scalars::new([probability_vec[1] as f64]),
        )?;
        rec.log(
            "inference/probabilities/triangle",
            &rerun::Scalars::new([probability_vec[2] as f64]),
        )?;

        info!(
            sample = index,
            true_label = true_label.name(),
            pred_label = predicted_label.name(),
            correct = is_correct,
            "inference sample"
        );
    }

    Ok(())
}

fn shuffle_dataset(
    dataset: &Dataset<AppBackend>,
    total_samples: usize,
    rng: &mut impl Rng,
    device: &<AppBackend as Backend>::Device,
) -> Dataset<AppBackend> {
    let mut permutation: Vec<usize> = (0..total_samples).collect();
    permutation.shuffle(rng);

    let indices = Tensor::<AppBackend, 1, Int>::from_data(
        permutation
            .iter()
            .map(|&index| index as i64)
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    );

    let images = dataset.images.clone().select(0, indices.clone());
    let labels = dataset.labels.clone().select(0, indices);
    Dataset { images, labels }
}

fn log_sample(
    rec: &rerun::RecordingStream,
    sample_idx: i64,
    label: ShapeLabel,
    canvas: &Canvas,
) -> Result<()> {
    rec.set_time_sequence("sample_idx", sample_idx);

    let class_path = format!("dataset/{}", label.name());
    rec.log(class_path.as_str(), &Into::<rerun::Image>::into(canvas))?;
    rec.log(
        format!("{class_path}/label").as_str(),
        &rerun::TextDocument::new(format!(
            "sample_idx: {sample_idx}\nclass_id: {}\nclass_name: {}",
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
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn,shape_lab=info"));

    let _ = fmt()
        .with_env_filter(filter)
        .with_target(true)
        .with_thread_ids(true)
        .with_line_number(true)
        .try_init();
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
    let rect_width = rng.random_range((width / 4.0)..(width / 2.0));
    let rect_height = rng.random_range((height / 4.0)..(height / 2.0));
    let x = rng.random_range(1.0..(width - rect_width - 1.0));
    let y = rng.random_range(1.0..(height - rect_height - 1.0));

    Rectangle {
        x,
        y,
        width: rect_width,
        height: rect_height,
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

fn canvas_to_chw_f32(canvas: &Canvas, width: u32, height: u32) -> Vec<f32> {
    let pixels = canvas.pixels();
    let mut data = vec![0.0f32; (width * height * 3) as usize];

    for channel in 0..3 {
        for row in 0..height {
            for column in 0..width {
                let dst = (channel * width * height + row * width + column) as usize;
                let src = ((row * width + column) * 4 + channel) as usize;
                data[dst] = pixels[src] as f32 / 255.0;
            }
        }
    }

    data
}
