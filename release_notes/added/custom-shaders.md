gpui: Added `Window::paint_shader`, which fills an area with a WGSL fragment
shader of the application's own. It runs on Linux, FreeBSD and the web, and
paints nothing on macOS, iOS and Windows.
