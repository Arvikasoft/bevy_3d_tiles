# bevy_3d_tiles

**An [OGC 3D Tiles 1.1](https://docs.ogc.org/cs/22-025r4/22-025r4.html)
streaming renderer for [Bevy](https://bevyengine.org)** — the tiled-LOD
format used by Cesium, Google Photorealistic 3D Tiles, and most large-scale
photogrammetry/BIM/GIS pipelines. Native and WebGPU/wasm.

Extracted from [TurboTwin](https://turbotwin.cloud)'s production digital-twin
viewer, where it streams multi-hundred-MB site meshes, LiDAR point clouds,
and gaussian-splat captures in the browser.

**[▶ Live demo](https://www.arvikasoft.se/bevy-3d-tiles)** — the [`viewer/`](viewer/)
example compiled to wasm, streaming Swiss federal buildings and Tokyo's
PLATEAU model; paste any CORS-enabled tileset URL to view your own.

**Community:** [Discord — #bevy-3d-tiles](https://discord.gg/SPqnj4pdAE) for
questions and dev chat · [GitHub issues](https://github.com/Arvikasoft/bevy_3d_tiles/issues)
for bugs and feature requests.

## What it does

- **3D Tiles 1.1 traversal** — per-tile `geometricError` screen-space-error
  selection with replacement refinement, zoom-out protection, frame-history
  kicking (no holes while streaming), Urgent/Normal/Preload request
  priorities recomputed per frame, and cancellation of out-of-cut fetches.
- **Packed `.3tz` archives streamed over HTTP range requests** — one blob per
  asset, no unpacking, no server compute. Opening costs a single parallel
  round-trip pair (suffix: EOCD + central directory + `@3dtilesIndex1@`;
  speculative head: a front-packed `tileset.json` + root tile render with
  **zero further requests**), and each other tile is exactly one range-GET —
  its byte span is derived from the index, so header and data arrive
  together. As far as we know no other runtime (including Cesium's) streams
  `.3tz` from a URL.
- **Exploded `tileset.json` tilesets** too, of course — local paths or URLs,
  including external-tileset grafting (`content.uri` → sub-tileset.json).
- **glTF tile content**: meshes, `POINTS` point clouds (`points` feature →
  [`bevy_pointcloud_x`](https://github.com/Arvikasoft/bevy_pointcloud_x)),
  and `KHR_gaussian_splatting` splat tiles (`splats` feature →
  [`bevy_gaussian_splatting`](https://github.com/mosure/bevy_gaussian_splatting),
  with `COLOR_0` point fallback). The splat extension is decoded from its
  Release-Candidate spec — expect follow-ups if ratification shifts it.
- **Compressed content**: `EXT_meshopt_compression` (pure-Rust decoder — no C
  toolchain, wasm-friendly), `KHR_texture_basisu`/KTX2 (BC7 on desktop,
  clean untextured fallback where GPU block formats are absent), and Draco
  *read* for foreign tilesets (browser shim).
- **Feature metadata + picking**: `EXT_mesh_features` +
  `EXT_structural_metadata` decode into a per-tile triangle→feature table, so
  a raycast hit resolves to the source-model node — click a pump in a
  10M-triangle tiled plant and know which pump.
- **Georeferenced (ECEF) tilesets**: `region`/planetary volumes detected and
  built in f64, placed through a host-supplied `EcefOrigin` (helper:
  [`geodesy::world_from_ecef`]) — including **Google Photorealistic 3D
  Tiles** with the full session protocol, attribution aggregation, cache
  bypass, and a client-side daily request cap (see the ToS note below).
- **Opt-in load policy** — skip intermediate levels on the way to the final
  cut, and hold back new loads for tiles the camera is flying past (see
  [Load policy](#load-policy-opt-in)).
- **Legacy `b3dm` containers** — unwrapped to their embedded glTF with
  feature-table `RTC_CENTER`/`CESIUM_RTC` placement, because the big open
  fleets (swisstopo's swissBUILDINGS3D, Japan's PLATEAU) still serve 1.0
  tilesets. Batch tables are not surfaced (no per-feature picking on b3dm).

## What it deliberately does not do

Raster overlays, quantized-mesh terrain, vector/voxel tiles, time-dynamic
tiles, Cesium ion / iTwin clients, implicit tiling (explicit tilesets are
fine to ~100M points), legacy `pnts`/`i3dm`/`cmpt` content (deprecated in
1.1; plain `b3dm` IS supported, see above). If you need those,
[cesium-native](https://github.com/CesiumGS/cesium-native)
is the reference implementation.

## Quickstart

```rust,no_run
use bevy::prelude::*;
use bevy_3d_tiles::{Tiles3dAttach, Tiles3dCamera, Tiles3dPlugin};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(Tiles3dPlugin)
        .add_systems(Startup, |mut commands: Commands,
                               mut attach: MessageWriter<Tiles3dAttach>| {
            commands.spawn((
                Camera3d::default(),
                Transform::from_xyz(60.0, 45.0, 90.0).looking_at(Vec3::ZERO, Vec3::Y),
                Tiles3dCamera, // ← SSE is computed against this camera
            ));
            let anchor = commands.spawn((Transform::IDENTITY, Visibility::default())).id();
            attach.write(Tiles3dAttach {
                anchor,
                url: "https://example.com/asset.3tz".into(), // or …/tileset.json
                label: "my tileset".into(),
                // local transform, owner id, P3DT session, per-set SSE override,
                // request headers
                ..default()
            });
        })
        .run();
}
```

Try it now — a small fixture tileset ships in the repo:

```sh
cargo run --example local_tileset                 # bundled 3-level demo tileset
cargo run --example local_tileset -- <path-or-url>
GOOGLE_MAPS_API_KEY=… cargo run --example google_p3dt   # photorealistic Earth
(cd viewer && trunk serve)                        # the web viewer (live-demo source)
```

Dev trigger (works in any host app): `TT_TILES3D=fixture|<path>|<url>` on
native, `?tiles3d=…` on wasm.

## Host integration (the seams)

The crate is backend-agnostic: it knows nothing about your data model. These
optional seams wire it into a host app:

| Seam | What the host does with it |
|---|---|
| `EcefOrigin` (Resource) | supply the ECEF→world matrix for georeferenced sets ([`geodesy::world_from_ecef`] for the common case) |
| `Tiles3dCamera` (marker) | tag the camera SSE selection follows |
| `TileOwner` (Component) | read it back — every spawned tile entity carries the attach's `owner_id`, so selection/highlight map to your domain |
| `TileFeatureResolver` (Resource) | map `EXT_mesh_features` node paths, or the values of the property with the semantic `ID`, to your own sub-entity ids |
| `TilePickMesh` (Component) | read it back — the CPU geometry of every tile mesh entity (positions, visible triangles with stable ordinals, a ray-restricted walk, `raycast()`), since tile meshes are `RENDER_WORLD`-only |
| `HiddenTileFeatures` (Resource) | hide `EXT_mesh_features` features by resolved owner id; affected tiles are re-cut on the GPU in place |
| `TileSseMultiplier` (Component) | per-set refine-threshold dial on the anchor — coarsen ground/background sets without touching the twins |
| `PointTileMaterial` (Resource, `points`) | own the point material (sizing/shading) |
| `Tiles3dAttach::request_headers` (field) | send your own HTTP headers (`Authorization`, …) with one tileset's requests |
| `Tiles3dLoadPolicy` (Resource) | opt in to skipping levels and to the fly-past filter (below) |

All have inert defaults — a standalone viewer can ignore every one of them.

## Signed URLs and request headers

The query of an exploded tileset URL (a signature, a token, `?v=42`) rides on
every request of that tileset: `tileset.json`, every content file, and
external tilesets with their children. The crate neither decodes nor
re-encodes it (the URL parser still percent-encodes a character that is not
allowed raw in a query, such as a space or `"`), and a content URI's own
value for a parameter wins. A packed `.3tz` URL already
sends its query with every ranged read.

For credentials that belong in a header, set `request_headers` on the attach.
The crate asks the closure once per request, so a short-lived token rotates as
soon as you swap it:

```rust,no_run
use std::sync::{Arc, PoisonError, RwLock};
use bevy::prelude::*;
use bevy_3d_tiles::{TileRequestHeaders, Tiles3dAttach};

/// Refreshed by your own auth code, before the token expires.
#[derive(Resource, Clone)]
struct TileToken(Arc<RwLock<String>>);

fn attach(mut commands: Commands, mut attach: MessageWriter<Tiles3dAttach>, token: Res<TileToken>) {
    let token = token.0.clone();
    let anchor = commands.spawn((Transform::IDENTITY, Visibility::default())).id();
    attach.write(Tiles3dAttach {
        anchor,
        url: "https://tiles.example.com/site/tileset.json?v=42".into(),
        request_headers: Some(TileRequestHeaders(Arc::new(move |_url| {
            let token = token.read().unwrap_or_else(PoisonError::into_inner);
            vec![("Authorization".into(), format!("Bearer {token}"))]
        }))),
        ..default()
    });
}
```

What to know:

- **Credentials stay on the tileset's host.** Every content URI is joined as
  a path under the tileset URL, and no request that carries the root query or
  the headers leaves the tileset's host. An absolute content URL
  (`https://other.example/x`, `//host/x`) is not fetched from its own host
  but requested under the tileset URL, with the root query and the headers.
  For an absolute tileset URL every request stays on its host. Two kinds of
  URI are requested without the root query and the headers, and the closure
  is not called for them: a URI with a control character other than tab, CR
  or LF; and, on the web with a relative tileset URL, a URI that the browser
  reads as another host (`/\host/x`, tab or newline forms). For a tileset at
  the page's root path such a URI is still requested from that other host,
  as before, but without any credential. An exploded tileset at a
  protocol-relative URL (`//cdn.example/…`) gets no credentials: use an
  absolute one. A `.3tz` archive's requests all go to its own URL as given,
  with the headers.
- **One tileset only.** The headers belong to that attach. A rebind of the
  anchor to another URL does not inherit them, and a Google Photorealistic 3D
  Tiles attach (`p3dt: Some`) never calls them.
- **The closure** runs on a worker thread on native (several requests can
  call it at the same time) and on the main thread on the web, once per
  request and retry. Keep it cheap, non-blocking and
  panic-free. A header the crate cannot send (CR/LF or non-ASCII in a value, a
  name that is not a token or repeats, `Range`, a browser-reserved name such
  as `Host` or `Cookie`) fails that request with a terminal error. A `401` is
  terminal for that tile, so refresh before expiry.
- **On the web** any custom header makes each cross-origin request
  preflighted: the server must answer `OPTIONS` and allow the header in
  `Access-Control-Allow-Headers`. The browser follows redirects itself and
  drops only `Authorization` on a cross-origin one, so put a secret there.
  On native, a redirect to another origin is not followed when headers were
  sent, and `Referer` is never sent.
- **Cache.** A tileset with a root query or with headers skips the persistent
  web content cache (a `.3tz` keeps its cache unless it has headers). Log
  lines that name the tileset, errors and `Debug` output show the tileset URL
  and request URLs without their query. A content URI is logged as the
  tileset JSON writes it.

## Load policy (opt-in)

`Tiles3dLoadPolicy` decides how the streamer spends its loads, for every
tileset. It is read every frame, so a host can change it at runtime. Both
options are off by default, and with both off the load requests and the render
cut are exactly those of 0.6.0.

```rust,no_run
use bevy::prelude::*;
use bevy_3d_tiles::{SkipLevels, Tiles3dLoadPolicy, Tiles3dPlugin};

App::new()
    .add_plugins(DefaultPlugins)
    // Before the plugin (it uses `init_resource`), or at any time later.
    .insert_resource(Tiles3dLoadPolicy {
        skip_levels: Some(SkipLevels::default()),
        min_dwell_s: Some(0.5),
        ..default()
    })
    .add_plugins(Tiles3dPlugin)
    .run();
```

| Option | Default | What it does | Limits |
|---|---|---|---|
| `skip_levels: Option<SkipLevels>` | `None`: every level loads | REPLACE refinement loads fewer levels on the way down. An intermediate tile loads only when its geometric error is at most `1 / min_ratio` of the nearest tile above it that is loaded or on its way (`min_ratio`, default 4: two halvings), when it is in the present cut, or when it is in the coarse base (`base_factor`, default 64: from the root down, the first tiles whose screen-space error is within 64 times the refine threshold). With the camera at the leaf of a nine-level halving chain, 5 of the 9 levels load; from another camera position the coarse base can add a level. | An area keeps its coarser tile longer and then swaps straight to the finer cut. The base is one tile per path: levels coarser than it are judged by the ratio too, and with the camera inside the bounding volumes (infinite screen-space error) no base forms, so only the root and the ratio steps load above the cut. `min_ratio` NaN or at most 1 skips nothing and runs exactly as `None`; `base_factor` NaN or below 1 counts as 1. |
| `min_dwell_s: Option<f32>` | `None`: off | Fly-past filter: no new load starts for a tile that would stay on screen for less than this many seconds at the camera's present motion (its movement and turn, in the tileset's own frame, measured over 0.1 s of `Time<Real>`, so the frame rate does not change the decision). | Off without a `Time<Real>` resource, in a frame whose real time did not advance, and for a zero, negative or non-finite value. The screen model is the tile's bounding sphere crossing the vertical field of view: a gate, not a visibility prediction (a non-uniform anchor scale makes it approximate). A load held back starts once the camera slows down. |

What stays the same with either option on:

- **No holes, one rung at a time.** A skipped tile is never shown, so a swap
  goes from the coarser tile straight to the finer cut, still atomically. An
  area that paints nothing still loads its shallowest tile Urgent. A
  rendered ADD tile paints only its own content, so the REPLACE area below
  it counts as painting nothing. The fly-past filter never holds back the
  shallowest load of an area that paints nothing (that Urgent fill, or the
  load of a gap next to tiles on screen or under a rendered ADD tile; with
  `skip_levels`, also the new cut of a zoom-out over such an area), nor,
  under a tile that paints, the load of a sibling of a finer tile that
  already waits for the swap (Ready and hidden). Every other load is judged,
  Urgent or not: the finer levels under a fill, and under a tile that
  already paints every missing level except those siblings, so a fast pan
  keeps the coarser tile on screen. A tile the camera is inside never
  leaves the screen, so it is never held back. Loads in flight are never
  cancelled by either option.
- **Memory.** Tiles that landed and wait hidden for a swap are resident and
  count in `resident_content_bytes()` and the memory budget like any other
  tile. With `skip_levels` on, while new loads are halted (`halt_new_loads`,
  or the hard stop at 1.5 times the budget), a Ready tile that waits hidden
  under a rendered REPLACE tile is let go of after `grace_frames`, unless a
  tile below it is rendered (it is an ancestor of the cut) or a load under
  that rendered tile is still in flight (it may complete the swap). The
  rendered tile keeps painting. A rendered ADD tile does not paint the area
  below it, so a tile whose nearest rendered tile above is an ADD tile is
  kept. Under the hard stop this
  can repeat: eviction lifts the stop, the swap's tiles load again and may
  cross the stop again, until the memory-pressure valve has coarsened the cut
  enough. Skipping also leaves fewer intermediate tiles resident.
- **Zooming out** loads the new, coarser cut, not the levels skipped on the
  way in.
- **ADD refinement, points and splats.** ADD tiles always load (their content
  is part of the final picture). Selection does not look at the content kind,
  so REPLACE point or splat sets skip like meshes.
- **External tilesets.** Content-free tiles (grouping nodes, consumed graft
  points) pass the rule through, so nested tilesets skip at the same ratio
  across their roots. Skipping saves content loads only: a graft point is in
  the cut until its `tileset.json` arrives, so each nested `tileset.json` is
  still fetched in turn.
- **One camera.** Selection follows the single `Tiles3dCamera`, and so do both
  options.

The coarse base follows the effective refine threshold, so memory pressure and
a `TileSseMultiplier` coarsen it with the cut. With the same static camera and
no memory pressure, the cut every load converges to is the same with and
without `skip_levels` (memory pressure depends on resident bytes, which the
option changes). A swap shows once all its finer tiles are resident and
respawned, so a low `max_respawns_per_frame` spreads a large swap over a few
frames.

**Load order.** The order already prefers the view centre: within one priority
tier (Urgent, Descend, Normal, Preload) requests are sorted by
`distance × (2 − cos θ)`, θ being the angle between the view axis and the
direction to the tile's bounding-sphere centre (no angle penalty while the
camera is inside that sphere). The tier wins over the angle: an off-axis
Urgent load starts before an on-axis Normal one. Across tilesets the shared
pool goes by each set's own ranking (starving sets first, then priority class,
then round robin), not by the distance key. There is no separate "centre
first, hold back the edges" pass and no "low resolution first" pass; the
coarse base of `skip_levels` and the Urgent fill of empty areas are the
nearest thing to the latter.

## Cargo features

| Feature | Default | Pulls | For |
|---|---|---|---|
| *(none)* | ✓ | — | mesh tiles, .3tz, KTX2/meshopt/Draco, ECEF, P3DT |
| `points` | – | `bevy_pointcloud_x` | glTF `POINTS` tile content |
| `splats` | – | `bevy_gaussian_splatting` | `KHR_gaussian_splatting` tile content |

## WASM notes

- Fetching, Cache-Storage CAS, abort plumbing, and executor discipline
  (never block the single-threaded executor) are handled internally.
- **KTX2 tile textures** on wasm transcode through a lazy-loaded JS shim
  (`window.__tt_ktx2_transcode`, backed by KTX-Software's `libktx_read.wasm`);
  **Draco-compressed foreign tilesets** use `window.__tt_draco_decode`
  (Google's decoder, lazy-loaded). Copy the `wasm/` shim snippet + assets
  from this repo into your `index.html`/dist. Without the shims you still
  render — KTX2 tiles fall back to untextured, Draco tiles fail cleanly.
  (Native builds need neither: bevy's `basis-universal` transcodes KTX2.)
- Serve tiles with CORS exposing `Content-Range` (Azure gotcha: an
  `ExposedHeaders: *` wildcard does NOT include it) and HTTP/2 if you can —
  a tile cut is many small ranged GETs.

## Google Photorealistic 3D Tiles — ToS

The loader implements the session protocol, **never caches or persists
Google tiles**, aggregates per-tile copyright into `TilesetCredits`, and
enforces a client-side `daily_request_cap` (counted in billable
root/session-opening requests — sessioned tile traffic is unmetered by
Google and never charged). What remains YOUR job under
Google's Map Tiles API terms: show the Google logo + the aggregated
attribution lines whenever tiles are visible, and bring your own API key
(requests are billed to it). See `examples/google_p3dt.rs`.

## Bevy compatibility

| `bevy_3d_tiles` | Bevy |
|---|---|
| 0.6 – 0.7 | 0.20 |
| 0.3 – 0.5 | 0.19 |
| 0.1 – 0.2 | 0.18 |

## Upgrading

### 0.7.2 → 0.7.3

No API break, and no existing figure changes meaning (`bevy_3d_tiles_prepare`
stays at 0.3.2). One addition:

- `Tiles3dSets::resident_feature_bytes()` reports the resident bytes of the
  feature tables: the per-triangle feature ids and the resolved owner tables
  (with their interned ordinals) that `TileFeaturePick` serves picking from.
  Tables a tile's primitives share count once. Neither
  `resident_content_bytes()` nor `resident_cpu_bytes()` includes them, so a
  host that budgets the full heap adds this figure to the CPU one. Same
  contract as those two: O(1), as of the end of the last `Tiles3dSet::Drive`.
  Tiles without feature metadata, and feature tiles on a set with no
  `TileFeatureResolver`, count 0.

### 0.7.1 → 0.7.2

No API change (`bevy_3d_tiles_prepare` 0.3.2). One fix:

- Tile materials now honour glTF `alphaMode` (`OPAQUE`, `MASK` with
  `alphaCutoff`, `BLEND`), and primitives with `alphaMode: BLEND` and
  `baseColorFactor[3] <= 0.0` are skipped instead of rendering as opaque
  solid surfaces (while `OPAQUE` primitives with `alpha == 0` are still
  drawn per glTF 2.0).

### 0.7.0 → 0.7.1

No API change. Two fixes:

- A tileset JSON with no top-level `geometricError` now loads. The
  specification requires the field, but some exporters omit it on external
  tilesets. The parse then failed, and nothing below that tileset drew.
  The root tile's value is used.
- With `skip_levels` on, while new loads are halted, the Ready tiles that
  wait under a rendered ADD tile are kept. They were evicted after
  `grace_frames` and loaded again when loads resumed. See
  [Load policy](#load-policy-opt-in).

### 0.6.0 → 0.7.0

- **`Tiles3dAttach` has a new field, `request_headers`.** A struct literal
  that lists every field stops compiling: add `..default()` (or
  `request_headers: None`). Literals that already end in `..default()` are
  unaffected. New public items: `TileRequestHeaders`, `TileRequestHeadersFn`.
  `Tiles3dAttach`, `Archive3tz` and `TilesetSource` hold the header function
  and are no longer `UnwindSafe`/`RefUnwindSafe`; wrap them in
  `std::panic::AssertUnwindSafe` where that bound is required.
- An exploded tileset URL with a query or a fragment now loads; before, the
  query or the fragment broke the entry URLs. An exploded tileset with a query
  skips the persistent web content cache (a `.3tz` with a query keeps it).
- On native the crate never sends `Referer`, also on redirects.
- Log lines that name the tileset, the tileset root entity's `Name`,
  `FetchError` messages and the `Debug` output of `Tiles3dAttach`,
  `ByteSource` and `ExplodedBase` show the tileset URL and request URLs
  without their query, fragment or userinfo; `ByteSource::Mem` prints its
  length instead of its bytes. A content URI is still logged as the tileset
  JSON writes it.
- An entry URI with `..`, `%2e`, `\` or a control character is no longer
  stored in the web content cache (the cache would have filed it under
  another entry's key). In a `.3tz` the same holds for `#`, `%`, a space and
  a `.` path segment, and a fragment of the archive URL no longer reaches the
  key.
- The `Debug` output of `P3dtParams` no longer shows the API key.
- On the web a failed fetch's error names the JS error type and the URL
  without its query, instead of the browser's message.
- **New, opt-in: `Tiles3dLoadPolicy`** (a resource the plugin registers) with
  `skip_levels: Option<SkipLevels>` and `min_dwell_s: Option<f32>`, and
  `SkipLevels { min_ratio, base_factor }`; both re-exported at the crate root.
  See [Load policy](#load-policy-opt-in). Build them with `..default()`, so a
  field added later does not break your literal.
- **The load policy breaks nothing.** It changes no existing type, field,
  variant, function signature or default, and with the default policy the load requests and the
  render cut are those of 0.6.0 (a test pins them over 500 generated trees).
  The crate now reads `Time<Real>` when it exists; nothing requires it.

### 0.5.x → 0.6.0

- **Bevy 0.20** (wgpu 30). No `bevy_3d_tiles` API changed — every public type,
  system set, resource, and component is identical to 0.5.1. The bump is the
  whole release. The bevy dependency stays a caret range (`0.20`).
- Optional-feature deps move with it: `points` → `bevy_pointcloud_x` 0.3,
  `splats` → `bevy_gaussian_splatting` 9.
- The minimum Rust version is **1.97.1**, the MSRV of Bevy 0.20.
- bevy_mod_outline 0.14 still reads `morph_targets()` in its pipeline key, so
  the `main_world_meshes: true` advice of 0.5.0 holds for it too.

### 0.5.0 → 0.5.1

- The bevy dependency is a caret range again (`0.19`), so any Bevy 0.19.x
  resolves. The exact `=0.19.0` pin of 0.3.0–0.5.0 blocked Bevy 0.19.1
  downstream. No API change. With `points` on Bevy 0.19.1, cargo picks
  `bevy_pointcloud_x` 0.2.1 or later, which drops the same pin.

### 0.4.x → 0.5.0

A performance release for large multi-tileset scenes (measured on a scene
with ~450 resident tiles). Breaking changes:

- **Tile meshes are `RenderAssetUsages::RENDER_WORLD`-only.** After their first
  upload `Assets<Mesh>` holds no vertex data for them: `Mesh::attribute()`,
  `indices()` and `morph_targets()` panic, the `try_*` variants return `Err`,
  and bevy's `MeshPickingPlugin` skips them. Read tile geometry from the new
  `TilePickMesh` component on every tile mesh entity instead (positions, the
  visible triangles with their stable ordinals, `triangle_count()`,
  `raycast()`). Attach with `Tiles3dAttach { main_world_meshes: true, .. }` for
  a set whose meshes you must read in full (an outline through
  `build_submesh`, a physics proxy, bevy_picking); even then the main-world
  indices stay pristine while hidden features are cut on the GPU only, so pick
  through `TilePickMesh`.
- **bevy_mod_outline ≤ 0.14 panics on a `RENDER_WORLD` tile entity that carries
  an `OutlineVolume`** (its pipeline key calls `morph_targets()`). Use
  `main_world_meshes: true` for those sets, or a bevy_mod_outline that reads
  `try_morph_targets()`.
- **`build_submesh` needs a `main_world_meshes` source**; on an extracted mesh it
  returns an empty mesh instead of panicking.
- **Every tile mesh entity spawns with `Aabb` + `NoAutoAabb`**, computed at
  decode, so `calculate_bounds` never recomputes tile bounds. Don't rely on it
  to (re)compute them.
- **Hide features with `HiddenTileFeatures`, not by editing tile meshes.** Insert
  the resolved owner ids (`TileFeaturePick::owner_of_feature` strings) to hide;
  every feature primitive drops those features' triangles — degenerate in place
  on the GPU (one index-only buffer write per affected primitive, under any
  material and in every pass), skipped by `TilePickMesh` — and triangle ordinals
  never change, so `TileFeaturePick` lookups stay valid. Hiding a whole
  featureless tile is still yours (remove its `Mesh3d`).
- **The `TilePrepareHook` closure receives `&[u8]`, not `Vec<u8>`.**
  `TilePrepareFn` is `for<'a> Fn(&'a [u8], bool) -> Pin<Box<dyn Future<…> + 'a>>`
  (plus `Send`/`Sync` on native): the future may borrow the fetched bytes, which
  the crate keeps for its inline fallback anyway, so handing the hook a copy was
  a full-tile allocation per request. Copy inside the hook if your future must
  own the bytes beyond its own lifetime.
- **`TileFeaturePick` fields are `Arc<[u32]>` and `Arc<[String]>`.** Reads
  (`.get()`, `.iter()`, indexing) compile unchanged; code that builds or
  replaces a table builds an `Arc` (`vec.into()`). Every primitive of a tile now
  shares one owner table, and the `TileFeatureResolver` runs once per tile
  instead of once per primitive.
- **`Tiles3dConfig::max_feature_submeshes` is removed** (it has had no effect
  since 0.1.6).
- **`Tiles3dAttach` implements `Default`** (anchored to `Entity::PLACEHOLDER`).
  Prefer `..default()` so future fields don't break your literals.
- **`Tiles3dDecodeStats`** gains `primitives`, `textured_primitives` and
  `material_keys` (distinct untextured PBR factor sets per decoded tile,
  summed), so a struct literal of it needs the new fields.
- **`TileFeatures::feature_of_vertex` is removed.** The per-vertex feature ids
  have always also been on the decoded mesh as `Mesh::ATTRIBUTE_UV_1`
  (`[fid, 0]`); read them there (on `DecodedPrimitive::mesh`, before spawn).
- **Non-indexed feature primitives are now indexed** (U32 `0..n`). The
  triangles and their ordinals are unchanged; every `EXT_mesh_features`
  primitive is now addressable by index.
- **`DecodedPrimitive` gains `bounds`**: the position AABB `[min, max]` in the
  primitive's own frame, computed off-thread on the extracted route.
- **`bevy_3d_tiles_prepare` 0.3.** `ExtractedPrimitive` gains `feature_uv1`,
  `feature_of_triangle` and `bounds`, so a hook that builds one by struct
  literal must fill them; `None` (or `..Default::default()`) keeps the 0.2
  behaviour, where the crate derives the tables from
  `PreparedFeatures::vertex_ids`. `prepare_tile_extracting` now builds the
  feature tables (and the synthesized indices) on the preparing thread, so the
  main thread only moves them onto the mesh, and `PreparedFeatures::vertex_ids`
  is empty when `meshes` is `Some`. `feature_tables()`, `bounds_of()` and
  `ExtractedPrimitive::set_feature_ids()` are the one implementation every
  route calls.
- **Extraction accepts textured tiles** (prepare 0.3). `ExtractedMeshes` gains
  `textures` and `ExtractedMaterial` gains `base_color_texture`, so a hook
  that builds them by struct literal must fill them (empty / `None` for an
  untextured tile). Base-colour textures ride encoded and decode here exactly
  as inline (PNG/JPEG through `Image::from_buffer`, KTX2 through the transcode
  pass), and missing normals arrive filled (`prepare::compute_normals`, bevy's
  `Mesh::compute_normals` bit for bit). `extract_tile_meshes` takes an
  `ExtractOptions` (both on by default; the `prepare_tile_extracting*`
  functions keep their signatures, `prepare_tile_extracting_with` takes the
  options). `DecodedMaterial` gains `base_color_host`. A document that
  requires only `KHR_materials_unlit` extracts too (photorealistic layers
  require it on every tile). `PreparedTile` gains `extract_declined`, a short
  phrase naming why extraction declined a tile (`None` when it extracted;
  diagnostic text, not a value to match on), so a hook that builds one by struct literal sets it to `None`.
- **Host-decoded textures need a `TileTextureHook`.** A hook may decode a
  texture itself and hand the crate an opaque `TileImage::Host` token; the
  crate builds a data-less destination `Image` and calls the hook once per
  token with `Some(AssetId)`. Return `false` for a token you no longer hold and
  the tile is decoded again. A token whose tile will not spawn (cancelled,
  detached, waiting for the origin, failed, refused) comes back once with
  `None`: free it then. Without a hook such textures render untextured.
  `TileImage` and `ExtractOptions` are `#[non_exhaustive]`: match `TileImage`
  with a catch-all and build `ExtractOptions` from `Default`.
- **`TilePickMesh` has a ray-restricted walk.**
  `for_each_visible_triangle_on_ray(origin, dir, f)` visits only the runs of 64
  triangles whose padded bounds the ray touches, in the same order with the
  same ordinals and hidden mask, and `raycast()` uses it. A picker that runs its
  own triangle test over `for_each_visible_triangle` can switch for the same
  nearest hit (grazing rays aside; the test must reject a triangle with a NaN
  coordinate, as Möller–Trumbore does). The bounds are built on a copy's first
  ray (24 B per 64 triangles) and counted in `resident_cpu_bytes()` from the
  start, so that figure is an upper bound: it includes copies no ray has
  reached yet.
- **Tile `StandardMaterial`s are shared.** Every untextured primitive with the
  same PBR factors (base color, metallic, roughness, unlit, double-sided) uses
  ONE material, across tiles and tilesets, so their draws share a bind group and
  a landing or respawning tile creates no material. Mutating one in place now
  changes every tile that shares it: **clone before mutating**, and cache a
  replacement material per (base material, your key) rather than per entity
  (the `TileGeometry` doc example shows the pattern, with an `AssetEvent`
  prune). Textured primitives still own their material, as before.

Behavioral:

- `Tiles3dSets::resident_content_bytes()` keeps its meaning (decoded geometry
  bytes, so the same scene budgets the same cut) and is now O(1): the figure as
  of the end of the last `Tiles3dSet::Drive`. A reader ordered before Drive sees
  the previous frame's value. The new `resident_cpu_bytes()` reports what tile
  geometry costs in CPU memory now (pick copies, plus full meshes for
  `main_world_meshes` sets).
- The per-cut, per-graft and per-tileset-open log lines moved from `info` to
  `debug` (a moving camera changes the cut most frames, and on wasm every
  `info` line is a console write). Filter `bevy_3d_tiles=debug` to see them.
- With a `TilePrepareHook` that extracts (`prepare_tile_extracting*`), textured
  and normal-less content (photorealistic mesh layers) no longer comes back as
  a prepared GLB: the glTF parse, the attribute collect, the feature tables and
  the missing normals run on the preparing thread. Encoded base-colour
  textures still decode on the main thread unless a `TileTextureHook` takes
  them as host-decoded tokens. `ExtractOptions { textures: false, .. }` keeps
  textured content on the prepared route, as in 0.4.
- `TilePickMesh::raycast()` visits only the runs of 64 triangles whose padded
  bounds the ray touches, for the same nearest hit. A copy's first ray builds
  those bounds (under one full walk); every later ray costs a small fraction
  of one.

### 0.3.0 → 0.4.0

- **Breaking, and the only break:** `PreparedTile` gained a public field
  (`meshes`), so a hook that builds one with a struct literal must add
  `meshes: None` — which keeps today's behaviour exactly. Nothing else changed
  shape. (Minor bump, not patch, precisely because of that one line;
  `bevy_3d_tiles_prepare` goes 0.1 → 0.2 alongside it.)
- **The `TilePrepareHook` can now hand back decoded GEOMETRY, not just prepared
  glTF bytes.** `bevy_3d_tiles_prepare` 0.2 adds `prepare_tile_extracting` /
  `extract_tile_meshes`, which run the glTF parse and the per-primitive
  attribute collect on the hook's thread and return plain typed buffers
  (`ExtractedMeshes`); the crate then only builds `Mesh` objects and uploads
  them, which is the part that cannot leave the main thread. `prepare_tile`
  still fills `meshes` with `None`.
- Extraction **declines** (`meshes: None`) anything it cannot reproduce
  byte-identically to the in-engine decode — textured tiles, non-triangle
  content, quantized/integer vertex attributes, a surviving `extensionsRequired`
  — and those tiles take the prepared route (the 0.3 behaviour) with identical
  output.
- `DecodedTile::stage_ms[1]` (the glTF parse) reads **0** on the extracted
  route, and `[2]` measures the `Mesh` build alone.

### 0.2.4 → 0.3.0

- **Bevy 0.19** (wgpu 29). No `bevy_3d_tiles` API changed — every public type,
  system set, resource, and component is identical to 0.2.4. The bump is the
  whole release.
- Optional-feature deps move with it: `points` → `bevy_pointcloud_x` 0.2,
  `splats` → `bevy_gaussian_splatting` 8.
- The bevy dependency is now **exact-pinned** (`=0.19.0`) where 0.1–0.2 used a
  caret, matching the pin discipline of its consumers. Note this is *not* what
  makes `Assets<PointCloud>` typecheck across the `points` boundary — cargo
  unifies caret ranges too, and that only ever needed ONE source for
  `bevy_pointcloud_x`. It is here so a bevy patch release cannot enter the tree
  without someone deciding to. If you need `0.19.1`, patch or ask.

### 0.2.3 → 0.2.4

- **Hidden tiles no longer keep their entities.** A tile outside the render cut
  (a REPLACE-refined parent, or one waiting out the eviction grace window) is
  **despawned**; its decoded assets stay in `Assets<*>`, held by the slot, and a
  re-entering tile respawns from them — no fetch, no decode. Residency and
  `Tiles3dSets::resident_content_bytes()` are unchanged by design (the memory
  really is still resident); only eviction reclaims. What changes for a host:
  **a tile's `Entity` is no longer stable** — resolve tiles by identity, never by
  a cached `Entity`, and expect `Added<TileOwner>` / `Added<TileGeometry>` /
  `Added<TileFeaturePick>` (and `Added<Mesh3d>`) to fire again on every re-entry,
  which is what keeps host material/clip/section adapters correct.
- **New knob `Tiles3dConfig::max_respawns_per_frame`** (default 64, GLOBAL across
  sets) boxes those re-entries. It is separate from `max_spawns_per_frame` on
  purpose: that one boxes *decode* (wasm hosts lower it to 2–4), while a respawn
  reuses assets that are already decoded and uploaded. A despawn is held only for
  the tiles actually covering a selected tile that has not spawned yet — its
  ancestors and descendants — so a refining parent never leaves before its
  children arrive, and unrelated out-of-cut tiles still leave immediately.
- **Swap sequencing is unchanged from a viewer's seat.** A refinement still shows
  exactly one rung per frame: while a coarse parent is held and painting, its
  arrived children WAIT (spawned, hidden) instead of drawing on top of it, and
  they all flip visible on the same frame the parent is despawned — one command
  flush, so no gap and no coarse-over-fine overlap however long the respawn
  budget makes the children trickle. A tile with no painting ancestor to wait
  behind — cut entry from cache, where the whole chain is despawned — respawns
  VISIBLE on the frame it is selected. Coarsening keeps its one-frame
  coarse-over-fine overlap (the parent paints while the children it replaces are
  still up), which is deliberate: coarse over fine beats a gap.
- **New seam `TileSseMultiplier(f32)`** on the anchor entity — a live, relative
  dial on the set's refine threshold (`>1.0` = coarser cut). The
  "ground tilesets don't need twin-grade density" knob; composes with
  `Tiles3dAttach::sse_threshold_px` and the memory-pressure valve.

### 0.1.8 → 0.1.9

- **`build_submesh(mesh, tris)` is now public** — the on-demand half of the
  removed eager per-feature split: extract just the triangles you want (e.g.
  the clicked feature's, via `TileFeaturePick`) into a compact mesh for
  outline passes, physics proxies, or export. No behavioral change.

### 0.1.7 → 0.1.8

**Fixes a 0.1.7 regression** (0.1.7 is yanked): feature tiles WITHOUT texture
coordinates got `UV1` without `UV0`, a combination bevy 0.18's pbr shader
never handles (`pbr_fragment.wgsl` declares `uv` only under `VERTEX_UVS_A`
but references it under `VERTEX_UVS`) — pipeline creation failed and the
geometry silently vanished, for any `StandardMaterial`-derived material.
Untextured feature tiles now get zero-filled `UV0` alongside the feature-id
`UV1`. No API change.

### 0.1.6 → 0.1.7

**Feature tiles carry their feature ids as `ATTRIBUTE_UV_1`** (`[fid, 0]`,
the raw per-vertex `_FEATURE_ID_0` values), enabling the render-state
per-feature styling 0.1.6 pointed at: an
`ExtendedMaterial<StandardMaterial, _>` fragment extension reads
`in.uv_b.x` through the standard pipeline's `VERTEX_UVS_B` path — no custom
vertex shader — and tints/hides fragments per feature (the CesiumJS
`Cesium3DTileFeature.color` model). Swap materials on entities carrying
[`TileFeaturePick`] (or post-process via [`TileGeometry`]).

- `TileFeatures` gained `feature_of_vertex: Vec<f32>` (affects only code
  constructing it directly, i.e. tests).
- Feature tiles never carried a real `TEXCOORD_1` (the decoder always
  dropped it), so nothing is displaced. Featureless tiles are unchanged.

### 0.1.5 → 0.1.6

**Feature tiles no longer split into per-owner submeshes** — every primitive
spawns as ONE mesh (the Cesium model: batch ids + hit-time resolution, never
geometry splitting). The split cost seconds of main-thread hang per refine
wave on wasm even capped; pure-decode tilesets only micro-stutter.

- New component **`TileFeaturePick`** on feature-tile mesh entities:
  `owner_of_feature[feature_of_triangle[hit_triangle]]` is the same owner
  string the per-feature submeshes used to carry in `TileOwner`. A host
  raycaster that knows the hit triangle's index-buffer ordinal keeps
  per-feature *selection* exactly as before.
- Per-feature *hover/outline visuals* that keyed off per-owner entities need a
  render-state replacement (e.g. a feature-id tint in the material — the
  CesiumJS `Cesium3DTileFeature.color` model). Until then they degrade to
  whole-tile.
- `Tiles3dConfig.max_feature_submeshes` is vestigial (kept for struct-literal
  compatibility).

### 0.1.4 → 0.1.5

- **`Tiles3dConfig.memory_budget_bytes: u64`** (default `0` = off) — the
  memory-pressure valve. When the raw content bytes of all resident tiles
  exceed the budget, the effective SSE threshold inflates by the overshoot
  (clamped ×8): the cut coarsens instead of the client dying with
  "memory access out of bounds". wasm hosts should set a few hundred MB
  (decoded CPU+GPU cost runs ~2-4× raw bytes against a grows-only ~4 GiB
  address space). Config literals using `..Default::default()` need no
  change.

### 0.1.3 → 0.1.4

- Behavioral only: the speculative open head is 512 KiB (was 2 MiB) — sized
  for bandwidth, see `archive.rs`.

### 0.1.2 → 0.1.3

Two structs gained fields — struct-literal construction sites need a one-line
addition each:

- **`Tiles3dAttach.sse_threshold_px: Option<f64>`** — per-tileset
  screen-space-error threshold override; `None` keeps the app-global
  [`Tiles3dConfig`] value. Add `sse_threshold_px: None` to existing literals.
  Set it (e.g. `Some(24.0)`) for dense single-asset previews so they stop
  over-refining past the root while a globe basemap keeps the sharp default.
- **`Tiles3dConfig.max_feature_submeshes: usize`** (default 64) — ceiling on
  the per-feature submesh split at tile spawn. Unbounded splitting froze the
  wasm main thread for seconds on tiles whose "features" were hundreds of
  exporter part names; over the cap a tile spawns as one mesh (per-feature
  hover degrades on that tile, picking correctness is unaffected). Config
  literals built with `..Default::default()` need no change.

Behavioral (no API change): the `.3tz` open now issues its suffix and a 2 MiB
speculative head request in parallel and serves front-packed entries from the
head, taking a cold open from ~5–7 serial round trips to one parallel pair;
per-tile reads collapse to a single range-GET via index-derived spans. Foreign
archives that are not front-packed lose nothing — unused windows fall back to
the previous behavior. Pack archives with `tileset.json` first and the root
tile second (any preorder writer does this) to get the zero-request first
paint.

## Battle-tested

This is not a weekend renderer — it shipped in production first and was
extracted second. The fix history it carries: traversal holes (parent
backfill, empty-tile refine-through), kick-cascade braking, SSE in physical
pixels on high-DPI, no-collapse-while-streaming protection, tree compaction
for long-lived grafted tilesets (and its crash fix), texture wrap/mipmap
correctness on tiling textures, Azure Blob's silent suffix-range rejection,
and a dithered LOD cross-fade that was measured and *removed* (discard
killed early-Z — the simple swap won).

## License

Dual-licensed under either of [MIT](LICENSE-MIT) or
[Apache License 2.0](LICENSE-APACHE), at your option. The demo fixture under
`assets/fixtures/` is generated by `cargo run --example gen_tiles3d_fixture`
and carries no third-party content.

### Third-party code

The companion crate `bevy_3d_tiles_prepare` holds Rust ports of the
meshoptimizer reference decoder (MIT) and of `Mesh::compute_normals` of
`bevy_mesh` with the `glam` math it calls (MIT or Apache-2.0). Their notices
are in [`prepare/THIRD-PARTY-NOTICES.md`](prepare/THIRD-PARTY-NOTICES.md). The
tile selection is an implementation of the algorithm that the cesium-native
documentation describes.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
See [CONTRIBUTING.md](CONTRIBUTING.md).
