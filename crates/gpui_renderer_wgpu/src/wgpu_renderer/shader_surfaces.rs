//! Surfaces filled by the application's own shaders, painted with
//! [`gpui::Window::paint_shader`].

use super::{
    DEPTH_FORMAT, InstanceBinding, WgpuBindGroupLayouts, WgpuRendererCore, instance_range,
};
use anyhow::Result;
use gpui::{AtlasTextureId, PaintSurface, PaintedShader, Scene, Shader};
use gpui_util::collections::FxHashMap;
use smallvec::SmallVec;
use std::{
    ops::Range,
    sync::{
        Arc,
        mpsc::{Receiver, TryRecvError},
    },
};

const PRELUDE: &str = include_str!("../shader_surface.wgsl");
const STORAGE_WORDS: &str = include_str!("../shader_surface_storage.wgsl");
const WEBGL_WORDS: &str = include_str!("../shader_surface_webgl.wgsl");

/// The size of a surface's record in `shader_surface.wgsl`.
const RECORD_WORDS: usize = 16;

/// A shader's address, and whether it is painted with an image.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    shader: usize,
    samples_image: bool,
}

impl PipelineKey {
    fn new(painted: &PaintedShader) -> Self {
        Self {
            shader: std::ptr::from_ref(painted.shader).addr(),
            samples_image: painted.tile.is_some(),
        }
    }
}

/// The pipeline of a shader that was painted.
enum ShaderPipeline {
    /// Another thread is compiling it and sends what comes of it.
    #[cfg_attr(
        target_family = "wasm",
        expect(dead_code, reason = "the web has no threads")
    )]
    Compiling(Receiver<Option<wgpu::RenderPipeline>>),
    /// `None` for one that doesn't compile.
    Compiled(Option<wgpu::RenderPipeline>),
}

impl ShaderPipeline {
    /// Takes what the compiling thread sent, for which `waits` waits, and
    /// returns whether it is still compiling.
    fn is_compiling(&mut self, waits: bool) -> bool {
        let Self::Compiling(receiver) = self else {
            return false;
        };
        let sent = if waits {
            receiver.recv().map_err(TryRecvError::from)
        } else {
            receiver.try_recv()
        };
        *self = match sent {
            Ok(pipeline) => Self::Compiled(pipeline),
            Err(TryRecvError::Empty) => return true,
            // The thread panicked.
            Err(TryRecvError::Disconnected) => Self::Compiled(None),
        };
        false
    }
}

/// The pipelines of the shaders painted so far.
pub(super) struct ShaderPipelines {
    target: wgpu::ColorTargetState,
    pipelines: FxHashMap<PipelineKey, ShaderPipeline>,
    /// Whether a frame waits for its shaders, as a picture of it has to.
    pub(super) waits: bool,
    /// Whether the last frame was drawn without one that is still compiling.
    pub(super) compiling: bool,
}

impl ShaderPipelines {
    pub(super) fn new(target: wgpu::ColorTargetState) -> Self {
        Self {
            target,
            pipelines: FxHashMap::default(),
            waits: false,
            compiling: false,
        }
    }
}

/// The atlas textures `scene`'s surfaces sample.
pub(super) fn sampled_textures(scene: &Scene) -> SmallVec<[AtlasTextureId; 8]> {
    let mut texture_ids = SmallVec::new();
    let painted = scene.surfaces.iter().filter_map(PaintSurface::shader);
    for tile in painted.filter_map(|painted| painted.tile) {
        if !texture_ids.contains(&tile.texture_id) {
            texture_ids.push(tile.texture_id);
        }
    }
    texture_ids
}

/// Lays out `surfaces` for `shader_surface.wgsl`: a record for each, then the
/// numbers of them all, in as many words as whole records take.
fn records(surfaces: &[PaintSurface]) -> Result<Vec<u32>> {
    let mut words = vec![0; surfaces.len() * RECORD_WORDS];
    for (index, surface) in surfaces.iter().enumerate() {
        let Some(painted) = surface.shader() else {
            continue;
        };
        let bounds = surface.bounds;
        let clipped = bounds.intersect(&surface.content_mask.bounds);
        let (from, to) = (clipped.origin, clipped.bottom_right());
        let tile = painted.tile.map(|tile| tile.bounds).unwrap_or_default();
        let start = index * RECORD_WORDS;
        let record = [
            from.x.0,
            from.y.0,
            to.x.0,
            to.y.0,
            bounds.origin.x.0,
            bounds.origin.y.0,
            bounds.size.width.0,
            bounds.size.height.0,
            tile.origin.x.0 as f32,
            tile.origin.y.0 as f32,
            tile.size.width.0 as f32,
            tile.size.height.0 as f32,
        ]
        .map(f32::to_bits);
        let numbers = u32::try_from(words.len() - start)?;
        words[start..start + record.len()].copy_from_slice(&record);
        words[start + 12] = numbers;
        words[start + 13] = painted.opacity.to_bits();
        words.extend(painted.data.iter().map(|number| number.to_bits()));
    }
    words.resize(words.len().next_multiple_of(RECORD_WORDS), 0);
    Ok(words)
}

impl WgpuRendererCore {
    /// Starts to compile the shaders that the scene's surfaces are filled by
    /// and writes what they read, unless there are none.
    pub(super) fn prepare_shader_surfaces(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<Option<InstanceBinding>> {
        let resources = &mut self.resources;
        let ShaderPipelines {
            target,
            pipelines,
            waits,
            compiling,
        } = &mut resources.pipelines.shader_surfaces;
        *compiling = false;
        let painted = || scene.surfaces.iter().filter_map(PaintSurface::shader);
        if painted().next().is_none() {
            return Ok(None);
        }
        for painted in painted() {
            let key = PipelineKey::new(painted);
            let pipeline = pipelines.entry(key).or_insert_with(|| {
                PipelineSource {
                    device: Arc::clone(&resources.device),
                    layouts: resources.bind_group_layouts.of_shader(key.samples_image),
                    target: target.clone(),
                    shader: painted.shader,
                    uses_texture_instance_data: self.uses_texture_instance_data,
                }
                .compile(self.adapter_info.backend)
            });
            *compiling |= pipeline.is_compiling(*waits);
        }
        let words = records(&scene.surfaces)?;
        let (records, _) = words.as_chunks::<RECORD_WORDS>();
        self.write_instance_binding("shader_surfaces_bind_group", instance_offset, records)
            .map(Some)
    }

    /// Draws a batch of surfaces, those in a row that share a shader and an
    /// atlas texture at once.
    pub(super) fn draw_shader_surfaces(
        &self,
        records: &InstanceBinding,
        surfaces: &[PaintSurface],
        range: Range<usize>,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        let look = |surface: &PaintSurface| {
            let painted = surface.shader()?;
            let texture_id = painted.tile.map(|tile| tile.texture_id);
            Some((PipelineKey::new(painted), texture_id))
        };
        let mut start = range.start;
        for run in surfaces[range].chunk_by(|one, next| look(one) == look(next)) {
            let instances = instance_range(start..start + run.len());
            start += run.len();
            let Some((key, texture_id)) = run.first().and_then(look) else {
                continue;
            };
            let pipelines = &self.resources().pipelines.shader_surfaces.pipelines;
            let Some(ShaderPipeline::Compiled(Some(pipeline))) = pipelines.get(&key) else {
                continue;
            };
            match texture_id {
                Some(id) => self.draw_sprites(records, id, pipeline, instances, pass)?,
                None => self.draw_instances(records, pipeline, instances, pass),
            }
        }
        Ok(())
    }
}

impl WgpuBindGroupLayouts {
    /// What a shader's pipeline binds, the image last.
    fn of_shader(&self, samples_image: bool) -> Vec<wgpu::BindGroupLayout> {
        let mut layouts = vec![self.globals.clone(), self.instances.clone()];
        layouts.extend(samples_image.then(|| self.texture.clone()));
        layouts
    }
}

/// What a shader's pipeline is made from, on whichever thread.
struct PipelineSource {
    device: Arc<wgpu::Device>,
    layouts: Vec<wgpu::BindGroupLayout>,
    target: wgpu::ColorTargetState,
    shader: &'static Shader,
    uses_texture_instance_data: bool,
}

impl PipelineSource {
    /// Compiles the shader without keeping the frame waiting, where that is
    /// possible.
    ///
    /// The driver can take most of a second for a shader it hasn't seen. OpenGL
    /// has one context, which compiling keeps from the frame on any thread, and
    /// the web has no threads.
    fn compile(self, backend: wgpu::Backend) -> ShaderPipeline {
        #[cfg(not(target_family = "wasm"))]
        if backend != wgpu::Backend::Gl {
            let (sender, receiver) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                // Nobody receives it once the renderer is gone.
                sender.send(self.create_pipeline()).ok();
            });
            return ShaderPipeline::Compiling(receiver);
        }
        _ = backend;
        ShaderPipeline::Compiled(self.create_pipeline())
    }

    fn create_pipeline(&self) -> Option<wgpu::RenderPipeline> {
        let Self {
            device,
            layouts,
            target,
            shader,
            uses_texture_instance_data,
        } = self;
        // Drawing with a pipeline that failed would lose the whole frame. The source
        // fails validation, and a driver that refuses it is an internal error. A
        // browser reports either only after this frame, so the web can't tell in time.
        #[cfg(not(target_family = "wasm"))]
        let (refusals, errors) = (
            device.push_error_scope(wgpu::ErrorFilter::Internal),
            device.push_error_scope(wgpu::ErrorFilter::Validation),
        );
        let words = if *uses_texture_instance_data {
            WEBGL_WORDS
        } else {
            STORAGE_WORDS
        };
        let label = Some(shader.name);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl([PRELUDE, words, shader.source].concat().into()),
        });
        let bind_group_layouts: Vec<_> = layouts.iter().map(Some).collect();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &bind_group_layouts,
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label,
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_shader_surface"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_shader_surface"),
                targets: &[Some(target.clone())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        #[cfg(not(target_family = "wasm"))]
        {
            let error = gpui::block_on(errors.pop());
            if let Some(error) = gpui::block_on(refusals.pop()).or(error) {
                log::error!("shader {:?} doesn't compile: {error}", shader.name);
                return None;
            }
        }
        Some(pipeline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use {
        crate::wgpu_renderer::{WgpuHeadlessRenderer, WgpuResources},
        gpui::{Bounds, ContentMask, DevicePixels, PlatformHeadlessRenderer as _, point, size},
    };

    #[cfg(target_os = "linux")]
    static WHITE: Shader = Shader {
        name: "white",
        source: "
            fn shade(surface: ShaderSurface, position: vec2<f32>) -> vec4<f32> {
                return vec4<f32>(1.0);
            }",
    };

    /// Draws a scene that `WHITE` fills and returns whether it is white.
    #[cfg(target_os = "linux")]
    fn draws_white(renderer: &mut WgpuHeadlessRenderer) -> Result<bool> {
        let bounds = Bounds::new(point(0., 0.), size(8., 8.)).map(gpui::ScaledPixels::from);
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            shader: PaintedShader {
                shader: &WHITE,
                tile: None,
                data: Vec::new().into(),
                opacity: 1.0,
            },
        });
        scene.finish();
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(8), DevicePixels(8)))?;
        Ok(image.as_bytes().iter().all(|part| *part == 255))
    }

    /// A frame leaves out a shader that is still compiling and asks for
    /// another, which draws it once it is there.
    #[cfg(target_os = "linux")]
    #[test]
    fn frames_go_on_while_a_shader_compiles() -> Result<()> {
        fn surfaces(renderer: &mut WgpuHeadlessRenderer) -> &mut ShaderPipelines {
            &mut renderer.core.resources.pipelines.shader_surfaces
        }
        // A headless renderer waits, so its pictures are complete.
        let mut renderer = WgpuHeadlessRenderer::new()?;
        assert!(draws_white(&mut renderer)?);
        assert!(!surfaces(&mut renderer).compiling);

        // Give the shader back to a thread that isn't done.
        let (sender, receiver) = std::sync::mpsc::channel();
        let shaders = surfaces(&mut renderer);
        shaders.waits = false;
        let Some((key, ShaderPipeline::Compiled(pipeline))) = shaders.pipelines.drain().next()
        else {
            anyhow::bail!("the shader isn't compiled");
        };
        let compiling = ShaderPipeline::Compiling(receiver);
        shaders.pipelines.insert(key, compiling);
        for _ in 0..2 {
            assert!(!draws_white(&mut renderer)?);
            assert!(surfaces(&mut renderer).compiling);
        }

        // A scene without it doesn't go on asking for frames.
        renderer.render_scene(&Scene::default(), size(DevicePixels(8), DevicePixels(8)))?;
        assert!(!surfaces(&mut renderer).compiling);

        sender.send(pipeline)?;
        assert!(draws_white(&mut renderer)?);
        assert!(!surfaces(&mut renderer).compiling);
        Ok(())
    }

    /// OpenGL's one context can't draw while it compiles, so there a thread
    /// would only hide the wait.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_compiles_where_frames_can_go_on() -> Result<()> {
        let renderer = WgpuHeadlessRenderer::new()?;
        let WgpuResources {
            device,
            pipelines,
            bind_group_layouts,
            ..
        } = &renderer.core.resources;
        let compile = |backend| {
            PipelineSource {
                device: Arc::clone(device),
                layouts: bind_group_layouts.of_shader(false),
                target: pipelines.shader_surfaces.target.clone(),
                shader: &WHITE,
                uses_texture_instance_data: renderer.core.uses_texture_instance_data,
            }
            .compile(backend)
        };
        let mut vulkan = compile(wgpu::Backend::Vulkan);
        assert!(matches!(vulkan, ShaderPipeline::Compiling(_)));
        assert!(!vulkan.is_compiling(true));
        assert!(matches!(vulkan, ShaderPipeline::Compiled(Some(_))));
        let gl = compile(wgpu::Backend::Gl);
        assert!(matches!(gl, ShaderPipeline::Compiled(Some(_))));
        Ok(())
    }

    /// A shader that uses everything the prelude offers compiles with both ways
    /// its words reach it.
    #[test]
    fn shaders_compile_with_both_transports() {
        let source = "
            fn shade(surface: ShaderSurface, position: vec2<f32>) -> vec4<f32> {
                let at = (position - surface.origin) / surface.size;
                let texel = 1.0 / image_size(surface);
                return sample_image(surface, at + texel) * number(surface, 1u);
            }";
        for words in [STORAGE_WORDS, WEBGL_WORDS] {
            let module = naga::front::wgsl::parse_str(&[PRELUDE, words, source].concat())
                .expect("shader should parse");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .expect("shader should validate");
        }
    }
}
