// dataset.rs — 数据集的序列化 / 反序列化（原始二进制格式）
//
// 文件格式:
//   [u32 num_samples] [u32 channels] [u32 height] [u32 width]
//   [f32 × N×C×H×W  image data, row-major CHW per sample]
//   [i64 × N         label data]

use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// 将图像数据 (CHW f32) 和标签 (i64) 保存到磁盘。
pub fn save_dataset(
    path: impl AsRef<Path>,
    images: &[f32],
    labels: &[i64],
    num_samples: u32,
    channels: u32,
    height: u32,
    width: u32,
) -> Result<()> {
    let expected_len =
        (num_samples as usize) * (channels as usize) * (height as usize) * (width as usize);
    anyhow::ensure!(
        images.len() == expected_len,
        "image data length mismatch: got {} expected {}",
        images.len(),
        expected_len
    );
    anyhow::ensure!(
        labels.len() == num_samples as usize,
        "label data length mismatch: got {} expected {}",
        labels.len(),
        num_samples
    );

    let file = File::create(path.as_ref()).context("create dataset file")?;
    let mut w = BufWriter::new(file);

    // header
    w.write_all(&num_samples.to_le_bytes())?;
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&height.to_le_bytes())?;
    w.write_all(&width.to_le_bytes())?;

    // image data
    for &v in images {
        w.write_all(&v.to_le_bytes())?;
    }

    // label data
    for &v in labels {
        w.write_all(&v.to_le_bytes())?;
    }

    w.flush()?;
    Ok(())
}

/// 从磁盘加载数据集，返回 (images, labels, num_samples, channels, height, width)。
pub fn load_dataset(path: impl AsRef<Path>) -> Result<(Vec<f32>, Vec<i64>, u32, u32, u32, u32)> {
    let file = File::open(path.as_ref()).context("open dataset file")?;
    let mut r = BufReader::new(file);

    let read_u32 = |r: &mut BufReader<File>| -> Result<u32> {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    };

    let num_samples = read_u32(&mut r)?;
    let channels = read_u32(&mut r)?;
    let height = read_u32(&mut r)?;
    let width = read_u32(&mut r)?;

    let pixel_count =
        (num_samples as usize) * (channels as usize) * (height as usize) * (width as usize);

    let mut images = vec![0.0f32; pixel_count];
    for v in images.iter_mut() {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        *v = f32::from_le_bytes(buf);
    }

    let mut labels = vec![0i64; num_samples as usize];
    for v in labels.iter_mut() {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        *v = i64::from_le_bytes(buf);
    }

    Ok((images, labels, num_samples, channels, height, width))
}
