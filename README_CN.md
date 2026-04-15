# shape-lab

[简体中文](./README_CN.md) | [English](./README.md)

`shape-lab` 是一个用 Rust 写的轻量实验项目：先生成圆形、矩形、三角形图像数据集，再用手写 CNN 进行训练，并通过 Rerun 观察数据与训练过程。**灵感来源** [Neural Network in C that Recognizes Shapes](https://youtu.be/fST6s4aOxuE?si=bMtj9YeX4khFOdw-)

## 项目结构

```text
src/
├── app.rs        # 训练流水线、数据生成、推理演示
├── cnn.rs        # 手写 CNN 与训练步骤
├── lib.rs        # 模块导出
├── main.rs       # CLI 入口
└── canvas/       # 画布、颜色、采样与形状定义
```

## 功能

- 随机生成 `28x28` 的几何图形数据集
- 使用 `burn` + `wgpu` 训练一个小型卷积网络
- 将数据集、训练指标和推理结果写入 Rerun
- 通过命令行参数调整样本数、训练轮数、学习率等配置

## 运行方式

安装依赖后，直接执行：

```bash
cargo run --
```

默认会完成整条流程：生成数据集、训练模型、运行推理演示。

### 常用命令

```bash
# 只生成数据集并保存 shape_dataset.rrd
cargo run -- dataset

# 生成数据集并训练模型
cargo run -- train --epochs 500 --samples-per-shape 300

# 运行完整流程，但不尝试连接 Rerun Viewer
cargo run -- run --no-viewer
```

### 常用参数

```bash
--width 28
--height 28
--samples-per-shape 200
--epochs 2000
--learning-rate 0.005
--train-ratio 0.8
--inference-samples 12
--dataset-rrd shape_dataset.rrd
```

可以通过下面的命令查看完整帮助：

```bash
cargo run -- --help
```

## 开发

```bash
cargo fmt
cargo check
```

如果本地已经启动了 Rerun Viewer，程序会优先连接；否则会回退到内存缓冲模式，同时继续输出 `.rrd` 文件。
