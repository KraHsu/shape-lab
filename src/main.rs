use clap::{Args, Parser, Subcommand};
use shape_lab::app::{self, AppConfig, RunConfig, RunMode};

#[derive(Parser, Debug)]
#[command(
    name = "shape-lab",
    version,
    about = "Generate shape datasets, train a small CNN, and inspect results in Rerun."
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Generate a dataset, train the model, and run inference examples.
    Run(CommonArgs),
    /// Only generate the synthetic dataset and write the `.rrd` file.
    Dataset(CommonArgs),
    /// Generate a dataset and train the model without inference playback.
    Train(CommonArgs),
}

#[derive(Args, Debug, Clone)]
struct CommonArgs {
    /// Canvas width in pixels.
    #[arg(long, default_value_t = 28)]
    width: u32,

    /// Canvas height in pixels.
    #[arg(long, default_value_t = 28)]
    height: u32,

    /// Number of samples generated for each shape class.
    #[arg(long, default_value_t = 200)]
    samples_per_shape: usize,

    /// Output path for the dataset recording.
    #[arg(long, default_value = "shape_dataset.rrd")]
    dataset_rrd: String,

    /// Fraction of samples used for training.
    #[arg(long, default_value_t = 0.8)]
    train_ratio: f32,

    /// Number of training epochs.
    #[arg(long, default_value_t = 2000)]
    epochs: usize,

    /// SGD learning rate.
    #[arg(long, default_value_t = 0.005)]
    learning_rate: f64,

    /// Number of inference samples shown after training.
    #[arg(long, default_value_t = 12)]
    inference_samples: usize,

    /// Skip the live Rerun Viewer connection and use a buffered recording only.
    #[arg(long)]
    no_viewer: bool,
}

impl Default for CommonArgs {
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
            no_viewer: false,
        }
    }
}

impl CommonArgs {
    fn into_app_config(self) -> AppConfig {
        AppConfig {
            width: self.width,
            height: self.height,
            samples_per_shape: self.samples_per_shape,
            dataset_rrd: self.dataset_rrd,
            train_ratio: self.train_ratio,
            epochs: self.epochs,
            learning_rate: self.learning_rate,
            inference_samples: self.inference_samples,
            connect_viewer: !self.no_viewer,
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    let (mode, args) = match cli.command {
        Some(Command::Run(args)) => (RunMode::Run, args),
        Some(Command::Dataset(args)) => (RunMode::Dataset, args),
        Some(Command::Train(args)) => (RunMode::Train, args),
        None => (RunMode::Run, CommonArgs::default()),
    };

    let config = RunConfig {
        mode,
        app: args.into_app_config(),
    };

    app::run(config).await
}
