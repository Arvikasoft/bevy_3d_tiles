# Third-party notices

`bevy_3d_tiles_prepare` is licensed under either of MIT or Apache-2.0, at your
option (see `LICENSE-MIT` and `LICENSE-APACHE`). Parts of it are ports of other
open-source code. Their notices follow.

## meshoptimizer

`src/meshopt.rs` is a Rust port of the reference decoder
`js/meshopt_decoder_reference.js` of
[meshoptimizer](https://github.com/zeux/meshoptimizer) (reference decoder by
Jasper St. Pierre, library by Arseny Kapoulkine), used under the MIT license:

```text
MIT License

Copyright (c) 2016-2026 Arseny Kapoulkine

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Bevy and glam

`src/normals.rs` is a Rust port of `Mesh::compute_normals` of `bevy_mesh` 0.20
([Bevy](https://github.com/bevyengine/bevy)) and of the vector math of
[glam](https://github.com/bitshifter/glam-rs) 0.33 that it calls. Both are
licensed under either of MIT or Apache-2.0, at your option, the same terms as
this crate.
