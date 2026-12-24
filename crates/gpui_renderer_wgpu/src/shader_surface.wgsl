// What an application's own shader is compiled with. It defines
// `fn shade(surface: ShaderSurface, position: vec2<f32>) -> vec4<f32>`,
// and `shader_surface_storage.wgsl` or `shader_surface_webgl.wgsl` defines
// `fn word(index: u32) -> u32`.

struct ShaderSurface {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) origin: vec2<f32>,
    @location(1) @interpolate(flat) size: vec2<f32>,
    // Where the image lies in its atlas texture, in texels.
    @location(2) @interpolate(flat) tile_origin: vec2<f32>,
    @location(3) @interpolate(flat) tile_size: vec2<f32>,
    // The index of the first number's word.
    @location(4) @interpolate(flat) numbers: u32,
    @location(5) @interpolate(flat) opacity: f32,
}

// As in `shaders.wgsl`.
struct GlobalParams {
    viewport_size: vec2<f32>,
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> globals: GlobalParams;

@group(2) @binding(0) var t_image: texture_2d<f32>;
@group(2) @binding(1) var s_image: sampler;

fn number(surface: ShaderSurface, index: u32) -> f32 {
    return bitcast<f32>(word(surface.numbers + index));
}

fn image_size(surface: ShaderSurface) -> vec2<f32> {
    return surface.tile_size;
}

fn sample_image(surface: ShaderSurface, at: vec2<f32>) -> vec4<f32> {
    // Half a texel in from its edges, filtering doesn't reach the image next to it.
    let texel = clamp(at * surface.tile_size, vec2<f32>(0.5), surface.tile_size - 0.5);
    let atlas_size = vec2<f32>(textureDimensions(t_image, 0));
    return textureSampleLevel(t_image, s_image, (surface.tile_origin + texel) / atlas_size, 0.0);
}

fn vec2_at(index: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(word(index)), bitcast<f32>(word(index + 1u)));
}

@vertex
fn vs_shader_surface(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> ShaderSurface {
    // The words are laid out by `records` in `shader_surfaces.rs`.
    let record = instance * 16u;
    let corner = vec2<f32>(f32(vertex & 1u), f32(vertex >> 1u));

    var out: ShaderSurface;
    let at = mix(vec2_at(record), vec2_at(record + 2u), corner) / globals.viewport_size;
    out.position = vec4<f32>(at * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.origin = vec2_at(record + 4u);
    out.size = vec2_at(record + 6u);
    out.tile_origin = vec2_at(record + 8u);
    out.tile_size = vec2_at(record + 10u);
    out.numbers = record + word(record + 12u);
    out.opacity = bitcast<f32>(word(record + 13u));
    return out;
}

@fragment
fn fs_shader_surface(surface: ShaderSurface) -> @location(0) vec4<f32> {
    let color = shade(surface, surface.position.xy);
    let alpha = color.a * surface.opacity;
    return vec4<f32>(color.rgb * select(1.0, alpha, globals.premultiplied_alpha != 0u), alpha);
}
