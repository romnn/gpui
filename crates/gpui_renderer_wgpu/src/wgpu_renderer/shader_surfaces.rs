//! Surfaces filled by the application's own shaders, painted with
//! [`gpui::Window::paint_shader`].

use super::{
    DEPTH_FORMAT, InstanceBinding, WgpuBindGroupLayouts, WgpuRendererCore, instance_range,
};
use anyhow::Result;
use gpui::{AtlasTextureId, DevicePixels, PaintSurface, Scene, Shader, Size};
use gpui_util::collections::FxHashMap;
use std::ops::Range;

const PRELUDE: &str = include_str!("../shader_surface.wgsl");
const STORAGE_WORDS: &str = include_str!("../shader_surface_storage.wgsl");
const WEBGL_WORDS: &str = include_str!("../shader_surface_webgl.wgsl");

/// Sixteen words: a surface's record, or as many of the numbers that follow them.
type Record = [u32; 16];

/// A shader's address, and whether it is painted with an image.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    shader: usize,
    samples_image: bool,
}

impl PipelineKey {
    fn new(shader: &'static Shader, texture_id: Option<AtlasTextureId>) -> Self {
        Self {
            shader: std::ptr::from_ref(shader).addr(),
            samples_image: texture_id.is_some(),
        }
    }
}

/// The pipelines of the shaders painted so far, `None` for one that doesn't compile.
pub(super) struct ShaderPipelines {
    target: wgpu::ColorTargetState,
    pipelines: FxHashMap<PipelineKey, Option<wgpu::RenderPipeline>>,
}

impl ShaderPipelines {
    pub(super) fn new(target: wgpu::ColorTargetState) -> Self {
        Self {
            target,
            pipelines: FxHashMap::default(),
        }
    }
}

/// What a frame's shader surfaces are drawn with.
pub(super) struct ShaderSurfaces {
    records: InstanceBinding,
    images: FxHashMap<AtlasTextureId, wgpu::BindGroup>,
}

/// Lays out `surfaces` for `shader_surface.wgsl`: a record for each, then the
/// numbers of them all.
fn records(
    surfaces: &[PaintSurface],
    size: Size<DevicePixels>,
    premultiplied_alpha: bool,
) -> Result<Vec<Record>> {
    let mut words = vec![0; surfaces.len() * size_of::<Record>() / size_of::<u32>()];
    let viewport = size.map(|side| side.0 as f32);
    for (index, surface) in surfaces.iter().enumerate() {
        let Some(painted) = surface.shader() else {
            continue;
        };
        let bounds = surface.bounds;
        let clipped = bounds.intersect(&surface.content_mask.bounds);
        let (from, to) = (clipped.origin, clipped.bottom_right());
        let tile = painted.tile.map(|tile| tile.bounds).unwrap_or_default();
        let start = index * size_of::<Record>() / size_of::<u32>();
        let record = [
            from.x.0 / viewport.width * 2.0 - 1.0,
            1.0 - from.y.0 / viewport.height * 2.0,
            to.x.0 / viewport.width * 2.0 - 1.0,
            1.0 - to.y.0 / viewport.height * 2.0,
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
        words[start + 14] = premultiplied_alpha.into();
        words.extend(painted.data.iter().map(|number| number.to_bits()));
    }
    words.resize(words.len().next_multiple_of(16), 0);
    let (records, _) = words.as_chunks();
    Ok(records.to_vec())
}

impl WgpuRendererCore {
    /// Prepares the pipelines, images and numbers of the scene's shader surfaces.
    pub(super) fn prepare_shader_surfaces(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        instance_offset: &mut u64,
    ) -> Result<Option<ShaderSurfaces>> {
        let painted = || scene.surfaces.iter().filter_map(PaintSurface::shader);
        if painted().next().is_none() {
            return Ok(None);
        }
        let premultiplied_alpha = self.resources.pipelines.premultiplied_alpha;
        let records = records(&scene.surfaces, size, premultiplied_alpha)?;
        let records =
            self.write_instance_binding("shader_surfaces_bind_group", instance_offset, &records)?;

        let mut images = FxHashMap::default();
        for painted in painted() {
            let texture_id = painted.tile.map(|tile| tile.texture_id);
            if let Some(texture_id) = texture_id
                && !images.contains_key(&texture_id)
                && let Some(texture) = self.atlas.get_texture_info(texture_id)
            {
                let image = self.create_texture_bind_group("shader_surface_image", &texture.view);
                images.insert(texture_id, image);
            }
            let resources = &mut self.resources;
            let ShaderPipelines { target, pipelines } = &mut resources.pipelines.shader_surfaces;
            let key = PipelineKey::new(painted.shader, texture_id);
            pipelines.entry(key).or_insert_with(|| {
                create_pipeline(
                    &resources.device,
                    &resources.bind_group_layouts,
                    target,
                    painted.shader,
                    key.samples_image,
                    self.uses_texture_instance_data,
                )
            });
        }
        Ok(Some(ShaderSurfaces { records, images }))
    }

    /// Draws a batch of surfaces, those in a row that share a shader and an
    /// atlas texture at once.
    pub(super) fn draw_shader_surfaces(
        &self,
        prepared: &ShaderSurfaces,
        surfaces: &[PaintSurface],
        range: Range<usize>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let look = |surface: &PaintSurface| {
            let painted = surface.shader()?;
            let texture_id = painted.tile.map(|tile| tile.texture_id);
            Some((PipelineKey::new(painted.shader, texture_id), texture_id))
        };
        let mut start = range.start;
        for run in surfaces[range].chunk_by(|one, next| look(one) == look(next)) {
            let instances = instance_range(start..start + run.len());
            start += run.len();
            let Some((key, texture_id)) = run.first().and_then(look) else {
                continue;
            };
            let pipelines = &self.resources().pipelines.shader_surfaces.pipelines;
            let Some(Some(pipeline)) = pipelines.get(&key) else {
                continue;
            };
            if let Some(texture_id) = texture_id {
                // As with sprites, the atlas may have released a texture that a
                // stale paint still names.
                let Some(image) = prepared.images.get(&texture_id) else {
                    continue;
                };
                pass.set_bind_group(2, image, &[]);
            }
            self.draw_instances(&prepared.records, pipeline, instances, pass);
        }
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layouts: &WgpuBindGroupLayouts,
    target: &wgpu::ColorTargetState,
    shader: &'static Shader,
    samples_image: bool,
    uses_texture_instance_data: bool,
) -> Option<wgpu::RenderPipeline> {
    // Drawing with a pipeline that failed would lose the whole frame. A browser
    // reports the failure only after this frame, so the web can't tell in time.
    #[cfg(not(target_family = "wasm"))]
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let words = if uses_texture_instance_data {
        WEBGL_WORDS
    } else {
        STORAGE_WORDS
    };
    let label = Some(shader.name);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl([PRELUDE, words, shader.source].concat().into()),
    });
    let mut bind_group_layouts = vec![Some(&layouts.globals), Some(&layouts.instances)];
    bind_group_layouts.extend(samples_image.then_some(Some(&layouts.texture)));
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
    if let Some(error) = gpui::block_on(errors.pop()) {
        log::error!("shader {:?} doesn't compile: {error}", shader.name);
        return None;
    }
    Some(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(!WEBGL_WORDS.contains("var<storage"));
    }
}
