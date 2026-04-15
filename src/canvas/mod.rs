pub mod color;
pub mod sample;
pub mod shape;

use color::Color;
use sample::Sample;
use shape::Shape;

pub struct Canvas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Canvas {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .expect("canvas is too large");

        Self {
            width,
            height,
            pixels: vec![0; len],
        }
    }

    fn pixel_index(&self, x: u32, y: u32) -> usize {
        ((y as usize * self.width as usize) + x as usize) * 4
    }

    pub fn clear(&mut self, color: Color) -> &mut Self {
        for px in self.pixels.chunks_exact_mut(4) {
            px[0] = color.r;
            px[1] = color.g;
            px[2] = color.b;
            px[3] = color.a;
        }
        self
    }

    pub fn blend_pixel(&mut self, x: u32, y: u32, sample: Sample) {
        if x >= self.width || y >= self.height {
            return;
        }

        let src_a = sample.alpha();
        if src_a <= 0.0 {
            return;
        }

        let i = self.pixel_index(x, y);

        let dst_r = self.pixels[i] as f32 / 255.0;
        let dst_g = self.pixels[i + 1] as f32 / 255.0;
        let dst_b = self.pixels[i + 2] as f32 / 255.0;
        let dst_a = self.pixels[i + 3] as f32 / 255.0;

        let src_r = sample.color.r as f32 / 255.0;
        let src_g = sample.color.g as f32 / 255.0;
        let src_b = sample.color.b as f32 / 255.0;

        let out_a = src_a + dst_a * (1.0 - src_a);

        let (out_r, out_g, out_b) = if out_a > 0.0 {
            let src_r_p = src_r * src_a;
            let src_g_p = src_g * src_a;
            let src_b_p = src_b * src_a;

            let dst_r_p = dst_r * dst_a;
            let dst_g_p = dst_g * dst_a;
            let dst_b_p = dst_b * dst_a;

            let out_r_p = src_r_p + dst_r_p * (1.0 - src_a);
            let out_g_p = src_g_p + dst_g_p * (1.0 - src_a);
            let out_b_p = src_b_p + dst_b_p * (1.0 - src_a);

            (out_r_p / out_a, out_g_p / out_a, out_b_p / out_a)
        } else {
            (0.0, 0.0, 0.0)
        };

        self.pixels[i] = (out_r * 255.0).round() as u8;
        self.pixels[i + 1] = (out_g * 255.0).round() as u8;
        self.pixels[i + 2] = (out_b * 255.0).round() as u8;
        self.pixels[i + 3] = (out_a * 255.0).round() as u8;
    }

    pub fn render_shape<S: Shape>(&mut self, shape: &S) -> &mut Self {
        if self.width == 0 || self.height == 0 {
            return self;
        }

        let (min_x, min_y, max_x, max_y) = shape.bounds(self.width, self.height);
        let color = shape.color();

        let subsamples = [
            (0.25_f32, 0.25_f32),
            (0.75_f32, 0.25_f32),
            (0.25_f32, 0.75_f32),
            (0.75_f32, 0.75_f32),
        ];

        for y in min_y..=max_y.min(self.height - 1) {
            for x in min_x..=max_x.min(self.width - 1) {
                let mut sum = 0.0;

                for &(ox, oy) in &subsamples {
                    let sx = x as f32 + ox;
                    let sy = y as f32 + oy;
                    sum += shape.coverage(sx, sy).clamp(0.0, 1.0);
                }

                // 4 个子采样点的平均覆盖率可以让边缘更平滑。
                let coverage = sum / subsamples.len() as f32;
                if coverage > 0.0 {
                    self.blend_pixel(x, y, Sample { color, coverage });
                }
            }
        }

        self
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}
