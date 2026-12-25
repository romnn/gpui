use super::Window;
use crate::{AtlasTile, Bounds, PaintSurface, Pixels, RenderImage};
use anyhow::Result;
use std::sync::Arc;

/// A fragment shader of the application's own, which [`Window::paint_shader`]
/// fills an area with.
///
/// Declare it as a `static`: each window compiles a shader when it is first
/// painted there, and tells one from another by its address.
///
/// Compiling can take most of a second. Until it is done the shader paints
/// nothing, and then the window is drawn again. With OpenGL and on the web, the
/// frame waits for it instead. To have a shader ready in time, paint it once
/// ahead of time, for example with an opacity of zero.
///
/// The WGSL in `source` defines this function, which returns the color of the
/// pixel centered on `position`. As in GPUI's own colors, its parts are sRGB
/// values that aren't multiplied by its alpha.
///
/// ```wgsl
/// fn shade(surface: ShaderSurface, position: vec2<f32>) -> vec4<f32>
/// ```
///
/// Positions and sizes are in device pixels, from the window's top left. The
/// source can use what GPUI compiles it with:
///
/// - `surface.origin` and `surface.size`, the painted area.
/// - `number(surface, index)`, the `f32` at `index` in the data. Reading past
///   its end gives an arbitrary number.
/// - `image_size(surface)`, the image's size in its own pixels.
/// - `sample_image(surface, at)`, the image's color at `at`, from 0 to 1 across
///   and down it, blended from the four nearest pixels. An image drawn much
///   smaller than it is needs several samples a pixel to look smooth.
///
/// A source that doesn't compile, or samples an image it isn't painted with,
/// is reported in the log and paints nothing. On the web, it keeps the whole
/// window from being drawn.
#[derive(Debug)]
pub struct Shader {
    /// The name GPU errors and debuggers show.
    pub name: &'static str,
    /// The WGSL source.
    pub source: &'static str,
}

/// A [`Shader`] with what it is painted with.
#[derive(Clone, Debug)]
pub struct PaintedShader {
    /// The shader.
    pub shader: &'static Shader,
    /// The image it samples.
    pub tile: Option<AtlasTile>,
    /// The numbers it reads.
    pub data: Arc<[f32]>,
    /// The opacity its colors are drawn with.
    pub opacity: f32,
}

impl PaintSurface {
    /// Returns the shader that fills the surface, if one does.
    pub fn shader(&self) -> Option<&PaintedShader> {
        #[cfg(any(target_os = "linux", target_os = "freebsd", target_family = "wasm"))]
        return Some(&self.shader);
        #[cfg(not(any(target_os = "linux", target_os = "freebsd", target_family = "wasm")))]
        return None;
    }
}

impl Window {
    /// Fills `bounds` with `shader` at the current z-index, giving it `data`
    /// to read and `image` to sample. The first frame of an image is used.
    /// The `shader` example draws a card in perspective this way.
    ///
    /// Only the wgpu renderer, which draws on Linux, FreeBSD and the web, runs
    /// shaders. On macOS, iOS and Windows this paints nothing.
    ///
    /// This method should only be called as part of the paint phase of element
    /// drawing.
    pub fn paint_shader(
        &mut self,
        shader: &'static Shader,
        bounds: Bounds<Pixels>,
        image: Option<&Arc<RenderImage>>,
        data: impl Into<Arc<[f32]>>,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();
        #[cfg(any(target_os = "linux", target_os = "freebsd", target_family = "wasm"))]
        {
            let bounds = self.snap_bounds(bounds);
            let content_mask = self.snapped_content_mask();
            if bounds.intersect(&content_mask.bounds).is_empty() {
                return Ok(());
            }
            let tile = match image {
                Some(image) => {
                    let Some(tile) = self.image_tile_for_paint(image, 0, None)? else {
                        return Ok(());
                    };
                    Some(tile)
                }
                None => None,
            };
            let surface = PaintSurface {
                order: 0,
                bounds,
                content_mask,
                shader: PaintedShader {
                    shader,
                    tile,
                    data: data.into(),
                    opacity: self.element_opacity(),
                },
            };
            self.rendered_frame.insert_primitive(surface);
        }
        #[cfg(not(any(target_os = "linux", target_os = "freebsd", target_family = "wasm")))]
        let _ = (shader, bounds, image, data);
        Ok(())
    }
}

#[cfg(all(
    test,
    any(target_os = "linux", target_os = "freebsd", target_family = "wasm")
))]
mod tests {
    use super::*;
    use crate::{
        AppContext as _, Context, Entity, IntoElement, ParentElement as _, Render,
        RenderImageParams, ScaledPixels, StyleRefinement, Styled as _, TestAppContext, canvas, div,
        point, px, size,
    };
    use image::{Frame, RgbaImage};

    static SHADER: Shader = Shader {
        name: "test",
        source: "",
    };

    struct Painter {
        renders: usize,
        image: Arc<RenderImage>,
    }

    impl Render for Painter {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders += 1;
            let image = self.image.clone();
            canvas(
                |_, _, _| {},
                move |bounds, (), window, _| {
                    window
                        .paint_shader(&SHADER, bounds, Some(&image), [1., 2.])
                        .unwrap();
                },
            )
            .size_full()
        }
    }

    struct Root {
        painter: Entity<Painter>,
        left: Pixels,
    }

    impl Render for Root {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let size = StyleRefinement::default().w(px(20.)).h(px(10.));
            div()
                .opacity(0.5)
                .ml(self.left)
                .child(self.painter.clone().cached(size))
        }
    }

    fn painter(cx: &mut TestAppContext) -> Entity<Painter> {
        let frame = Frame::new(RgbaImage::new(4, 3));
        cx.new(|_| Painter {
            renders: 0,
            image: Arc::new(RenderImage::new([frame])),
        })
    }

    /// A shader reaches the scene with its image, numbers and opacity, and does
    /// so again when a cached view reuses its paint.
    #[gpui::test]
    fn painted_shaders_are_reused_by_cached_views(cx: &mut TestAppContext) {
        let painter = painter(cx);
        let root = Root {
            painter: painter.clone(),
            left: px(0.),
        };
        let window = cx.add_window(|_, _| root);
        for _ in 0..2 {
            window.update(cx, |_, _, cx| cx.notify()).unwrap();
            cx.update_window(window.into(), |_, window, cx| {
                window.draw(cx).clear(cx);
                let scale = window.scale_factor();
                let [surface] = &window.rendered_frame.scene.surfaces[..] else {
                    panic!("one surface should be painted");
                };
                let expected = Bounds::new(point(px(0.), px(0.)), size(px(20.), px(10.)));
                assert_eq!(
                    surface.bounds,
                    expected.map(|side| ScaledPixels(side.0 * scale))
                );
                let painted = surface.shader().unwrap();
                assert!(std::ptr::eq(painted.shader, &SHADER));
                assert_eq!(painted.tile.unwrap().bounds.size, size(4.into(), 3.into()));
                assert_eq!(painted.data[..], [1., 2.]);
                assert_eq!(painted.opacity, 0.5);
            })
            .unwrap();
        }
        painter.read_with(cx, |painter, _| assert_eq!(painter.renders, 1));
    }

    /// An area outside the window paints nothing and uploads no image.
    #[gpui::test]
    fn unseen_shaders_upload_nothing(cx: &mut TestAppContext) {
        let painter = painter(cx);
        let image = painter.read_with(cx, |painter, _| painter.image.clone());
        let left = px(100_000.);
        let window = cx.add_window(|_, _| Root { painter, left });
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            assert!(window.rendered_frame.scene.surfaces.is_empty());
            let key = RenderImageParams {
                image_id: image.id,
                frame_index: 0,
            };
            let mut missing = false;
            window
                .sprite_atlas
                .get_or_insert_with(key.into(), &mut || {
                    missing = true;
                    Ok(None)
                })
                .unwrap();
            assert!(missing);
        })
        .unwrap();
    }
}
