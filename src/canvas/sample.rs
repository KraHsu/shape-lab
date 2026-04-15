use super::color::Color;

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub color: Color,
    pub coverage: f32, // 0..=1
}

impl Sample {
    pub const fn transparent() -> Self {
        Self {
            color: Color::rgba(0, 0, 0, 0),
            coverage: 0.0,
        }
    }

    pub fn alpha(self) -> f32 {
        let a = self.color.a as f32 / 255.0;
        (self.coverage.clamp(0.0, 1.0) * a).clamp(0.0, 1.0)
    }
}
