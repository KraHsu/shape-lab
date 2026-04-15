use super::color::Color;

pub trait Shape {
    fn bounds(&self, canvas_width: u32, canvas_height: u32) -> (u32, u32, u32, u32);
    fn coverage(&self, x: f32, y: f32) -> f32;
    fn color(&self) -> Color;
}

pub struct Circle {
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    pub color: Color,
}

impl Shape for Circle {
    fn bounds(&self, canvas_width: u32, canvas_height: u32) -> (u32, u32, u32, u32) {
        let min_x = ((self.cx - self.radius - 1.0).floor().max(0.0)) as u32;
        let min_y = ((self.cy - self.radius - 1.0).floor().max(0.0)) as u32;
        let max_x = ((self.cx + self.radius + 1.0)
            .ceil()
            .min(canvas_width as f32 - 1.0)) as u32;
        let max_y = ((self.cy + self.radius + 1.0)
            .ceil()
            .min(canvas_height as f32 - 1.0)) as u32;
        (min_x, min_y, max_x, max_y)
    }

    fn coverage(&self, x: f32, y: f32) -> f32 {
        let dx = x - self.cx;
        let dy = y - self.cy;
        let d2 = dx * dx + dy * dy;
        let r2 = self.radius * self.radius;

        if d2 <= r2 { 1.0 } else { 0.0 }
    }

    fn color(&self) -> Color {
        self.color
    }
}

pub struct Rectangle {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub color: Color,
}

impl Shape for Rectangle {
    fn bounds(&self, canvas_width: u32, canvas_height: u32) -> (u32, u32, u32, u32) {
        let min_x = (self.x.floor().max(0.0)) as u32;
        let min_y = (self.y.floor().max(0.0)) as u32;
        let max_x = ((self.x + self.width + 1.0)
            .ceil()
            .min(canvas_width as f32 - 1.0)) as u32;
        let max_y = ((self.y + self.height + 1.0)
            .ceil()
            .min(canvas_height as f32 - 1.0)) as u32;
        (min_x, min_y, max_x, max_y)
    }

    fn coverage(&self, x: f32, y: f32) -> f32 {
        let inside_x = x >= self.x && x <= self.x + self.width;
        let inside_y = y >= self.y && y <= self.y + self.height;
        if inside_x && inside_y { 1.0 } else { 0.0 }
    }

    fn color(&self) -> Color {
        self.color
    }
}

pub struct Triangle {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub x3: f32,
    pub y3: f32,
    pub color: Color,
}

impl Shape for Triangle {
    fn bounds(&self, canvas_width: u32, canvas_height: u32) -> (u32, u32, u32, u32) {
        let min_x = (self.x1.min(self.x2).min(self.x3).floor().max(0.0)) as u32;
        let min_y = (self.y1.min(self.y2).min(self.y3).floor().max(0.0)) as u32;
        let max_x = ((self.x1.max(self.x2).max(self.x3) + 1.0)
            .ceil()
            .min(canvas_width as f32 - 1.0)) as u32;
        let max_y = ((self.y1.max(self.y2).max(self.y3) + 1.0)
            .ceil()
            .min(canvas_height as f32 - 1.0)) as u32;
        (min_x, min_y, max_x, max_y)
    }

    fn coverage(&self, x: f32, y: f32) -> f32 {
        fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
            (px - ax) * (by - ay) - (py - ay) * (bx - ax)
        }

        let e1 = edge(self.x1, self.y1, self.x2, self.y2, x, y);
        let e2 = edge(self.x2, self.y2, self.x3, self.y3, x, y);
        let e3 = edge(self.x3, self.y3, self.x1, self.y1, x, y);

        let has_neg = e1 < 0.0 || e2 < 0.0 || e3 < 0.0;
        let has_pos = e1 > 0.0 || e2 > 0.0 || e3 > 0.0;

        if !(has_neg && has_pos) { 1.0 } else { 0.0 }
    }

    fn color(&self) -> Color {
        self.color
    }
}
