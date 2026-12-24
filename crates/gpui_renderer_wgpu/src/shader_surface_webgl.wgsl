@group(1) @binding(0) var t_words: texture_2d<u32>;

fn word(index: u32) -> u32 {
    let texel = index / 4u;
    let width = textureDimensions(t_words).x;
    return textureLoad(t_words, vec2<u32>(texel % width, texel / width), 0)[index % 4u];
}
