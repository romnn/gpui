//! A card that turns under a light, drawn in perspective by a shader of the
//! example's own.
//!
//! GPUI's own primitives are flat, so nothing but a shader can show a card in
//! perspective. The label under it is an ordinary element.
#![cfg_attr(target_family = "wasm", no_main)]

#[path = "example_support/fonts.rs"]
mod example_support;

use gpui::{
    App, Bounds, Context, Shader, Window, WindowBounds, WindowOptions, canvas, div, prelude::*, px,
    rgb, size,
};
use gpui_platform::application;
use gpui_scheduler::Instant;

/// Reads the angle the card is turned by, in radians, and the scale factor.
static CARD: Shader = Shader {
    name: "card",
    source: r#"
const HALF_SIZE = vec2<f32>(90.0, 130.0);
const RADIUS = 14.0;
const EYE = 620.0;

// How much of a pixel lies where `value`, which falls off across an edge, is positive.
fn covered(value: f32) -> f32 {
    return clamp(0.5 + value / max(fwidth(value), 0.0001), 0.0, 1.0);
}

fn shade(surface: ShaderSurface, position: vec2<f32>) -> vec4<f32> {
    let angle = number(surface, 0u);
    let scale = number(surface, 1u);
    let at = (position - surface.origin - surface.size / 2.0) / scale;

    // Follow the line of sight through the pixel to where it meets the card,
    // which stands upright in the middle, turned about its own height.
    let turned = vec2<f32>(cos(angle), sin(angle));
    let toward = EYE * turned.x - at.x * turned.y;
    let across = at.x * EYE / toward;
    let depth = EYE + across * turned.y;
    let point = vec2<f32>(across, at.y * depth / EYE);

    // How far the point lies outside the card.
    let corner = abs(point) - HALF_SIZE + RADIUS;
    let outside = length(max(corner, vec2<f32>(0.0))) + min(max(corner.x, corner.y), 0.0) - RADIUS;
    let cover = covered(-outside);

    // Checks on one side and rings on the other, lit from the upper left.
    let front = turned.x > 0.0;
    let checks = covered(sin(point.x * 0.14) * sin(point.y * 0.14));
    let rings = covered(sin(length(point) * 0.2));
    let color = select(
        mix(vec3<f32>(0.16, 0.33, 0.62), vec3<f32>(0.93, 0.91, 0.85), rings),
        mix(vec3<f32>(0.80, 0.27, 0.20), vec3<f32>(0.96, 0.84, 0.62), checks),
        front,
    );
    let normal = vec3<f32>(-turned.y, 0.0, turned.x) * select(-1.0, 1.0, front);
    let light = 0.35 + 0.65 * max(dot(normal, normalize(vec3<f32>(-0.5, 0.0, 0.8))), 0.0);
    return vec4<f32>(color * light, cover);
}
"#,
};

struct ShaderExample {
    started: Instant,
}

impl Render for ShaderExample {
    fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        window.request_animation_frame();
        let angle = self.started.elapsed().as_secs_f32();
        div()
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_4()
            .bg(rgb(0x1f2329))
            .text_color(rgb(0xd7dae0))
            .child(
                canvas(
                    |_, _, _| {},
                    move |bounds, (), window, _| {
                        let numbers = [angle, window.scale_factor()];
                        if let Err(error) = window.paint_shader(&CARD, bounds, None, numbers) {
                            log::error!("painting the card: {error:#}");
                        }
                    },
                )
                .w(px(260.))
                .h(px(320.)),
            )
            .child("Turned, lit and smoothed by one shader")
    }
}

fn run_example() {
    application().run(|cx: &mut App| {
        if !example_support::load_fonts(cx) {
            return;
        }
        let bounds = Bounds::centered(None, size(px(480.), px(460.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| {
                cx.new(|_| ShaderExample {
                    started: Instant::now(),
                })
            },
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    run_example();
}

#[cfg(target_family = "wasm")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    gpui_platform::web_init();
    run_example();
}
