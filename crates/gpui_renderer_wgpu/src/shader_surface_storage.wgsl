@group(1) @binding(0) var<storage, read> b_words: array<u32>;

fn word(index: u32) -> u32 {
    return b_words[index];
}
