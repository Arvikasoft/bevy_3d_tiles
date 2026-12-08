//! Public, backend-agnostic API surface for `bevy_3d_tiles`.
//!
//! These types are the seam that keeps the crate free of any application (or
//! SpacetimeDB) coupling. Most are supplied by the host and read by the crate
//! ([`EcefOrigin`], [`TileFeatureResolver`], [`Tiles3dCamera`],
//! [`PointTileMaterial`]); [`TileOwner`] and [`TileGeometry`] run the other way —
//! the crate puts them on spawned geometry for the host to react to.
//!
//! In the TurboTwin reference app thin adapter systems map these
//! to the twin-specific machinery (`ProjectOrigin`, `TwinMeshGroup`, the section
//! map, the orbit camera) — but a standalone viewer can ignore all of them and
//! still stream local/relative tilesets.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bevy::math::DMat4;
use bevy::prelude::*;

use bevy_3d_tiles_prepare::{DecodeError, PreparedTile};

/// The crate's `Update` system chain, as public [`SystemSet`]s so a host can
/// order its own systems against it (e.g. run a memory ledger after
/// [`Tiles3dSet::Receive`] and before [`Tiles3dSet::Drive`], instead of
/// racing the chain by a frame). `Receive` runs before `Drive`.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tiles3dSet {
    /// Attach/detach intake + draining the async channel: tileset opens, tile
    /// content landing/spawning, decode stats.
    Receive,
    /// Per-frame traversal/selection, request issue (where the
    /// [`TilePrepareHook`] is consulted), eviction, attribution.
    Drive,
}

/// The prepare-hook signature: `(tile GLB bytes, georeferenced)` → future of
/// [`bevy_3d_tiles_prepare::prepare_tile`]'s result. `Ok(None)` = the hook
/// declines (Draco/splat content needing a platform decoder) and the crate
/// decodes inline; `Err` = warn-once, then inline. On wasm the future may hold
/// JS values (a Web Worker round-trip), so it is deliberately non-`Send`
/// there; native hooks run on IO threads and must be `Send`.
///
/// The bytes are BORROWED from the fetch task for as long as the returned
/// future lives (since 0.5): the crate keeps them for its inline fallback
/// anyway, so a hook that only reads them (or copies them once into a worker
/// message) costs no extra allocation. Copy inside the hook if something must
/// own them beyond the future.
#[cfg(target_arch = "wasm32")]
pub type TilePrepareFn = dyn for<'a> Fn(
    &'a [u8],
    bool,
) -> Pin<
    Box<dyn Future<Output = Result<Option<PreparedTile>, DecodeError>> + 'a>,
>;
/// The prepare-hook signature (native: `Send` — hooks run on IO threads).
#[cfg(not(target_arch = "wasm32"))]
pub type TilePrepareFn = dyn for<'a> Fn(
        &'a [u8],
        bool,
    ) -> Pin<
        Box<dyn Future<Output = Result<Option<PreparedTile>, DecodeError>> + Send + 'a>,
    > + Send
    + Sync;

/// Host-supplied off-thread tile-prepare hook.
/// `None` (the default) = today's inline decode, byte-identical. Insert it
/// *before* `add_plugins(Tiles3dPlugin)` — the same `init_resource` override
/// contract as `Tiles3dConfig`. The crate clones the `Arc` out per request
/// and calls it from the fetch task; it never learns what a Worker is.
///
/// A hook returns one of two payload shapes in the same [`PreparedTile`], and
/// picks by how much work it did off-thread. These are the two *routes* a
/// hooked tile takes, named the same way throughout the crate:
/// * **The prepared route** — `meshes: None`
///   ([`bevy_3d_tiles_prepare::prepare_tile`]): the worker returns a rewritten
///   (prepared) GLB in `glb`; the main thread parses it and collects
///   attributes.
/// * **The extracted route** — `meshes: Some(_)`
///   ([`bevy_3d_tiles_prepare::prepare_tile_extracting`]): the worker returns
///   extracted meshes as typed vertex buffers; the crate only builds `Mesh`
///   objects and uploads them, and `glb` is empty. Base-colour textures ride
///   along encoded (decoded here exactly as inline) or as a host token
///   ([`TileTextureHook`]). Extraction declines content it cannot reproduce
///   exactly (non-triangle, quantized attributes, textures the crate cannot
///   decode), which lands back on the prepared route — so a hook can always
///   return the richer call and let the fallbacks sort it out.
#[derive(Resource, Default, Clone)]
pub struct TilePrepareHook(pub Option<Arc<TilePrepareFn>>);

// SAFETY: on wasm32-unknown-unknown this build is single-threaded (no wasm
// threads — both wasm modules declare unshared memory; bevy runs its
// single-threaded executor), so the non-`Send` hook is only ever touched from
// the one thread. `Resource` demands `Send + Sync` unconditionally; these
// impls exist solely to satisfy that bound on the target where it is vacuous.
#[cfg(target_arch = "wasm32")]
unsafe impl Send for TilePrepareHook {}
#[cfg(target_arch = "wasm32")]
unsafe impl Sync for TilePrepareHook {}

/// The texture-hook signature. `(token, Some(texture))` binds: the return says
/// whether the host still holds that token and will fill the texture.
/// `(token, None)` releases: the crate dropped the delivery that carried the
/// token and will never bind it, so the host can free it now; the return is
/// ignored.
pub type TileTextureFn =
    dyn Fn(u64, Option<bevy::asset::AssetId<bevy::image::Image>>) -> bool + Send + Sync;

/// Fills tile textures the host decoded itself
/// ([`bevy_3d_tiles_prepare::TileImage::Host`], e.g. a browser `ImageBitmap`
/// decoded in a Web Worker). Called once per such texture, in the frame its
/// tile lands, with the host's token and the crate-built data-less `Image`
/// (`Rgba8UnormSrgb`, 1 mip, `TEXTURE_BINDING | COPY_DST | RENDER_ATTACHMENT`,
/// the glTF sampler's wrap modes). The host copies its pixels into that
/// texture's GPU texture once it exists; the crate never reads them.
///
/// Return `false` when the token is unknown or has expired: the crate then
/// discards that tile's build and re-queues the tile, so it decodes again and
/// never draws an unfilled texture. Without a hook such a texture renders
/// untextured and the crate warns once. `None` (the default) = no hook. Insert
/// before `add_plugins(Tiles3dPlugin)`, like [`TilePrepareHook`].
///
/// Every token the crate receives ends in a bind of a tile that spawns or in
/// a release, so a host never has to time tokens out. A delivery the crate
/// drops releases all of its tokens, bound ones included: its tile was
/// cancelled or left the cut, its tileset detached, the ECEF origin was not
/// resolved yet, its decode failed, the hook refused one of its tokens, or no
/// primitive draws that texture. Releasing a token the host no longer holds
/// (one it just refused) must be a no-op.
#[derive(Resource, Default, Clone)]
pub struct TileTextureHook(pub Option<Arc<TileTextureFn>>);

/// The request-header hook signature: `(request URL)` → `(name, value)` pairs
/// to add to that request.
pub type TileRequestHeadersFn = dyn Fn(&str) -> Vec<(String, String)> + Send + Sync;

/// Extra HTTP request headers for ONE tileset, for example `Authorization`.
/// Set it on [`crate::Tiles3dAttach::request_headers`]: the headers belong to
/// the URL of that attach and to nothing else, so a rebind of the same anchor
/// to another tileset never carries them along.
///
/// **When and where it runs.** The crate calls the closure once per HTTP
/// request of that tileset (each range read of an archive, each entry of an
/// exploded tileset, each retry), so a short-lived token rotates as soon as
/// the closure returns a new one. Native: on a crate worker thread, often on
/// several at once (each request runs on its own), so it must be safe to call
/// concurrently. Web: on the main thread, inside the fetch task. It must be
/// cheap, must not block, and must not panic: on native a panic ends that
/// request's thread; on the web (`wasm32-unknown-unknown`) it aborts the
/// module. Refresh a
/// token before it expires: a `401` or `403` is a terminal failure for that
/// tile.
///
/// **What it receives.** The URL the crate is about to request. For an
/// exploded tileset that is the entry URL with the tileset's root query and
/// without a fragment: absolute when the tileset URL is absolute; on the web a
/// relative tileset URL gives a relative one (`/tiles/c/1.glb?sig=…`). For a
/// `.3tz` archive it is the archive URL exactly as given in `url`.
///
/// **Where headers go.** Every content URI in the tileset JSON is joined as
/// a path under the tileset URL, and no request that carries the root query
/// or the headers leaves the tileset's host. An absolute content URL
/// (`https://other.example/x`, `//host/x`) is not fetched from its own host
/// but requested under the tileset URL, with the root query and the headers.
/// For an absolute tileset URL every request stays on its host. Two kinds of
/// URI are requested without the root query and the headers, and the closure
/// is not called for them: a URI with a control character other than tab, CR
/// or LF; and, on the web with a relative tileset URL, a URI that the browser
/// reads as another host (`/\host/x`, tab or newline forms). For a tileset at
/// the page's root path such a URI is still requested from that other host,
/// as before, but without any credential. An exploded tileset at a protocol-relative URL
/// (`//cdn.example/tileset.json`) never gets them: use an absolute URL.
/// Every request of a `.3tz` archive goes to the archive URL as given, so
/// each one gets them. The closure is never called for a local file or for a
/// Google Photorealistic 3D Tiles attach (`p3dt: Some`), which has its own
/// key.
///
/// **What it may return.** `(name, value)` pairs; an empty vec adds nothing.
/// A name that is not an HTTP token, a repeated name, a value with a byte
/// outside visible ASCII, space and tab (CR, LF, NUL, non-ASCII), `Range`
/// (the crate owns it) or a name the browser reserves (`Host`, `Cookie`,
/// `Origin`, `Referer`, `Content-Length`, `Proxy-*`, `Sec-*`, …) fails that
/// request at once with a terminal [`crate::fetch::FetchError::Io`]. It is not
/// retried, and the crate never panics on it.
///
/// **Redirects.** Native: a redirect to another scheme, host or port is not
/// followed when headers were sent (the request fails with the `3xx`
/// status); a same-origin redirect is followed with the headers; the crate
/// never sends `Referer`. Web: the browser follows redirects and the crate
/// cannot see them. The browser drops `Authorization` on a cross-origin
/// redirect but sends any other custom header on, so put a secret in
/// `Authorization` on the web.
///
/// **Web preflight.** Any custom header makes every cross-origin tile request
/// a CORS preflighted one: the tile server must answer `OPTIONS` and list the
/// header in `Access-Control-Allow-Headers`.
///
/// **Cache.** A tileset with headers never reads or writes the persistent web
/// content cache, so content fetched with a credential is never served to a
/// later attach without one.
///
/// `Debug` prints `TileRequestHeaders(..)`, never a header value.
#[derive(Clone)]
pub struct TileRequestHeaders(pub Arc<TileRequestHeadersFn>);

impl std::fmt::Debug for TileRequestHeaders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TileRequestHeaders(..)")
    }
}

/// The ECEF→world transform the host supplies so the crate can place
/// planet-georeferenced tilesets (a `region` root, a planetary-scale bounding
/// volume, or Google Photorealistic 3D Tiles) into the app's local world frame.
///
/// `None` until the host resolves an origin: ECEF-framed tilesets wait, and
/// re-place all resident tiles when it changes (the "rebase" path). A purely
/// local/relative tileset never reads this.
///
/// The host computes `world_from_ecef` however it likes (TurboTwin derives it
/// from its ENU project origin via `world_from_ecef(lat0, lon0, elev0)`); the
/// crate only consumes the resulting matrix.
#[derive(Resource, Default, Clone, Copy, PartialEq, Debug)]
pub struct EcefOrigin {
    pub world_from_ecef: Option<DMat4>,
}

/// Generic "which entity owns this tile geometry" tag the crate inserts on every
/// spawned tile mesh / point / splat entity (carrying the `owner_id` from
/// [`crate::Tiles3dAttach`]). The crate never reads it — it exists so the host
/// can wire selection/highlight/picking back to its own domain. The TurboTwin
/// app runs an `Added<TileOwner>` adapter that mirrors it to `TwinMeshGroup`.
#[derive(Component, Clone, Debug)]
pub struct TileOwner {
    pub id: String,
}

/// Marker the crate inserts on **every** entity it spawns for tile content —
/// mesh primitives (and each per-feature submesh), point clouds, splats —
/// carrying the id of the tileset the geometry streamed from.
///
/// The crate never reads it. It exists so a host can post-process tile geometry
/// **per tileset**: swap in a custom material, apply clipping planes or a
/// cross-section, x-ray/ghost a set, tint by classification, move a set to
/// another render layer. Without it a host cannot even tell which entities are
/// tile geometry — the spawned meshes are otherwise indistinguishable from any
/// other child entity, and walking up to [`crate::Tiles3dTile`] to find out is
/// both awkward and O(depth) per primitive.
///
/// Distinct from [`TileOwner`], which answers *"whose is this?"* and exists only
/// for owner-anchored sets ([`crate::Tiles3dAttach::owner_id`]). `TileGeometry`
/// answers *"which tileset is this?"* and is present on every set, including
/// world-layer / basemap tilesets that have no owner.
///
/// Pair it with [`crate::Tiles3dSets::set_id_for_anchor`] to key host-side state
/// off the tileset the host attached. Tile content spawns **hidden** (the render
/// cut reveals it), so a host system reacting to `Added<TileGeometry>` lands its
/// changes before the geometry is ever drawn — no first-frame flicker.
///
/// Tile `StandardMaterial`s are shared (since 0.5): every untextured primitive
/// with the same PBR factors uses one material, across tiles and tilesets, and
/// a respawned tile comes back with the same handles. Never mutate one in
/// place; clone it. A replacement material should be shared the same way, keyed
/// by (base material, your extension's key), or every tile mints its own
/// material and bind group again. Prune on the base's removal, so an evicted
/// textured tile's copy (which holds its texture) goes with it.
///
/// ```ignore
/// // Replace the crate's StandardMaterial with an extended one, per tileset.
/// type MyMat = ExtendedMaterial<StandardMaterial, MyExt>;
/// fn extend_tile_materials(
///     mut commands: Commands,
///     added: Query<(Entity, &MeshMaterial3d<StandardMaterial>, &TileGeometry), Added<TileGeometry>>,
///     standard: Res<Assets<StandardMaterial>>,
///     mut base_events: MessageReader<AssetEvent<StandardMaterial>>,
///     mut extended: ResMut<Assets<MyMat>>,
///     mut cache: Local<HashMap<(AssetId<StandardMaterial>, MyExtKey), Handle<MyMat>>>,
///     my_sets: Res<MyPerTilesetState>,
/// ) {
///     // Read every frame (before any early return), so the prune runs in a
///     // steady state with no new tiles too.
///     let gone = base_events
///         .read()
///         .filter(|e| matches!(e, AssetEvent::Removed { .. } | AssetEvent::Unused { .. }))
///         .count();
///     if gone > 0 {
///         cache.retain(|(base, _), _| standard.contains(*base));
///     }
///     for (entity, mat, content) in &added {
///         let Some(state) = my_sets.get(content.set_id) else { continue };
///         let key = (mat.0.id(), state.key());
///         let handle = match cache.get(&key) {
///             Some(h) => h.clone(),
///             None => {
///                 let Some(base) = standard.get(&mat.0).cloned() else { continue };
///                 let h = extended.add(MyMat { base, extension: state.ext() });
///                 cache.insert(key, h.clone());
///                 h
///             }
///         };
///         commands
///             .entity(entity)
///             .remove::<MeshMaterial3d<StandardMaterial>>()
///             .insert(MeshMaterial3d(handle));
///     }
/// }
/// ```
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileGeometry {
    /// Id of the streaming tileset this geometry belongs to. Stable for the
    /// life of the set; a detached-and-reattached tileset gets a fresh id.
    pub set_id: u64,
}

/// Pick-time feature resolution for a tile mesh entity (`EXT_mesh_features`)
/// — the Cesium model: ONE mesh per primitive, feature identity resolved
/// from the HIT, never by splitting geometry per feature. (Splitting was
/// measured at seconds of main-thread hang per refine wave: a mesh build + GPU
/// upload per feature per tile. Cesium3DTileFeature works the same way — batch
/// ids + per-feature render state, one draw.)
///
/// The crate never reads it. A host raycaster that knows the hit triangle's
/// index-buffer ordinal resolves `owner_of_feature[feature_of_triangle[tri]]`
/// — the same owner string the per-feature submeshes used to carry in their
/// [`TileOwner`] tags.
///
/// Ordinals are PRISTINE and never renumbered: a feature hidden through
/// [`crate::HiddenTileFeatures`] keeps its triangles at their ordinals —
/// degenerate on the GPU, skipped by [`crate::TilePickMesh`]'s walk — so a hit
/// ordinal from the pick copy always indexes `feature_of_triangle` directly.
///
/// Both tables are shared `Arc` slices (since 0.5): every primitive of a tile
/// shares ONE owner table (the [`TileFeatureResolver`] runs once per tile), and
/// a respawned tile shares its cached tables, so cloning this component is two
/// refcount bumps. Reads (`.get()`, `.iter()`, indexing) are unchanged; to
/// replace a table, build a new `Arc` (`vec.into()`).
#[derive(Component, Clone, Debug)]
pub struct TileFeaturePick {
    /// Index-buffer triangle ordinal → LOCAL feature id.
    pub feature_of_triangle: Arc<[u32]>,
    /// LOCAL feature id → resolved owner id (host domain — twin id, node
    /// path under an identity resolver, …).
    pub owner_of_feature: Arc<[String]>,
}

/// Optional per-feature resolver for tiles that carry `EXT_mesh_features`.
///
/// Given the owning tile's id (`anchor`) and **all** of a tile's feature node
/// paths, returns one sub-owner id per path to tag that feature's triangles
/// with. `None` (the default) → no feature splitting: every feature gets the
/// anchor id. Lets the host resolve features to sub-entities (TurboTwin:
/// sub-twins via its section map) without the crate knowing anything about the
/// host's domain.
///
/// Resolving a whole tile's paths in **one** call is deliberate: it lets the
/// host build any per-anchor lookup (e.g. the section map) ONCE per tile and
/// reuse it across the tile's many features, instead of rebuilding it per
/// feature. The crate calls it once per TILE, not once per primitive, and an
/// empty returned id falls back to the anchor id.
#[derive(Resource, Default, Clone)]
pub struct TileFeatureResolver(pub Option<Arc<FeatureResolverFn>>);

/// The resolver signature: `(anchor id, all node paths of one tile)` → one
/// sub-owner id per path.
pub type FeatureResolverFn = dyn Fn(&str, &[&str]) -> Vec<String> + Send + Sync;

impl TileFeatureResolver {
    /// Resolve every feature path of one tile, or fall back to the anchor id
    /// for each path when no resolver is set.
    pub fn resolve(&self, anchor: &str, node_paths: &[&str]) -> Vec<String> {
        match &self.0 {
            Some(f) => f(anchor, node_paths),
            None => node_paths.iter().map(|_| anchor.to_string()).collect(),
        }
    }
}

/// Per-tileset streaming priority class, read live from the tileset's **anchor
/// entity** ([`crate::Tiles3dAttach::anchor`]). `0` = highest; default `1`.
///
/// When the global load pool ([`crate::Tiles3dConfig::max_concurrent_loads`])
/// is contended, class orders requests across ALL sets — but it is **not** the
/// primary key. Any set with nothing Ready yet gets its first (root) request
/// before any set's refinement, class notwithstanding; a class-0 world layer
/// refines without bound, and letting class win would let it starve a class-1
/// twin's root forever. Class then orders *among* starving roots, and
/// separately among refinements, with sets round-robining inside each.
///
/// So the class is for *semantic* precedence (TurboTwin marks ground-context
/// sets — terrain surfaces, background layers — class 0 so the ground appears
/// before twin tilesets fight over the pool), never a starvation lever.
///
/// Host-supplied like [`EcefOrigin`] / [`TileFeatureResolver`]: insert it on
/// the anchor entity, before or after attach. Absent — or on a world-anchored
/// dev set with no anchor — the set streams at the default class 1.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TilePriorityClass(pub u8);

impl Default for TilePriorityClass {
    fn default() -> Self {
        Self(1)
    }
}

/// Per-tileset screen-space-error **multiplier**, read live from the tileset's
/// **anchor entity** — the same entity that carries [`TilePriorityClass`].
///
/// The effective refine threshold of the set becomes `threshold × multiplier`,
/// so `>1.0` coarsens the cut (fewer, coarser tiles selected) and `<1.0`
/// sharpens it. Absent, or ≤0 / non-finite, means `1.0`. Read once per set per
/// frame — this is a per-SET knob, never per-tile.
///
/// This is the **"ground tilesets don't need twin-grade density"** knob. A cut
/// tuned for a twin (texel≈pixel on a machine you are inspecting) is far too
/// fine for ground context: measured 2026-07-30 on a settled close orbit, the
/// ground layers alone put ~4.7 k meshes / 9 Mtri into the main pass, and draw
/// submission — not triangles — was the frame cost. Put `TileSseMultiplier`
/// (with `TilePriorityClass(0)`) on ground/background anchors to buy that back;
/// the twins keep the sharp default.
///
/// Distinct from [`crate::Tiles3dAttach::sse_threshold_px`], which sets a set's
/// absolute threshold once at attach. This is a live, relative dial a host can
/// change per frame (a quality slider, a per-class policy) without re-attaching,
/// and it composes with both that override and the memory-pressure valve.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct TileSseMultiplier(pub f32);

impl Default for TileSseMultiplier {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Marker the host inserts on the camera the streamer uses for screen-space-error
/// tile selection. Add it alongside your `Camera3d` (TurboTwin adds it next to
/// the orbit camera). Replaces the former hard-coded `PanOrbitCamera` filter.
#[derive(Component, Default, Clone, Copy, Debug)]
pub struct Tiles3dCamera;

/// How the streamer spends its loads, for every tileset. Both options are off
/// by default, and with both off the load requests and the render cut are the
/// same as without this resource.
///
/// Read every frame, so a host can change it at runtime. Insert it before
/// `add_plugins(Tiles3dPlugin)` to start with it (the plugin uses
/// `init_resource`), and build it with `..default()` so a field added later
/// does not break the literal.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq)]
pub struct Tiles3dLoadPolicy {
    /// Load fewer levels on the way to the final cut. `None` (the default) =
    /// every level loads. See [`SkipLevels`].
    pub skip_levels: Option<SkipLevels>,
    /// Fly-past filter: no new load starts for a tile that would stay on
    /// screen for less than this many seconds at the camera's present motion.
    /// `None` (the default), zero, negative and non-finite values = off.
    ///
    /// The motion is the camera's in the tileset's own frame (so a camera that
    /// follows a moving tileset is still), measured over at least 0.1 s of
    /// real time (`Time<Real>`), so the decision does not depend on the frame
    /// rate. Without a `Time<Real>` resource, or in a frame whose real time
    /// did not advance, the filter does nothing. It never holds back the
    /// shallowest load of an area that paints nothing (with `skip_levels`,
    /// also the new cut of a zoom-out over such an area; a rendered ADD tile
    /// paints only its own content, not the REPLACE area below it), nor,
    /// under a tile that paints, the load of a sibling of a finer tile that
    /// is already waiting for the swap, and loads in flight go on. Every
    /// other load is judged, Urgent or not: the finer levels under that
    /// fill, and under a tile that already paints every missing level except
    /// those siblings. A tile the camera is inside never leaves the screen,
    /// so it is never held back.
    pub min_dwell_s: Option<f32>,
}

/// Parameters of [`Tiles3dLoadPolicy::skip_levels`] (REPLACE refinement).
///
/// Without it, every level between the root and the final cut loads on the
/// way down. With it, an intermediate tile loads only when its geometric
/// error is at most `1 / min_ratio` of the nearest tile above it that is
/// loaded or on its way, or when it belongs to the coarse base, or to the
/// present cut. ADD tiles, loads in flight and the shallowest content tile of
/// every path always load, and an area that paints nothing still loads its
/// shallowest tile first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkipLevels {
    /// How much finer (in geometric error) an intermediate tile must be than
    /// the nearest loaded or requested tile above it before it loads. Default
    /// 4.0 (two halvings). At or below 1.0, or NaN, nothing is skipped and
    /// the streamer runs exactly as with `skip_levels: None`.
    pub min_ratio: f64,
    /// The coarse base: from the root down, the first content tile on each
    /// path whose screen-space error is within `base_factor` times its refine
    /// threshold loads as it would without skipping, so a coarse picture comes
    /// early. Relative to the threshold, so memory pressure and
    /// `TileSseMultiplier` move it with the cut. Default 64.0. Below 1.0, or
    /// NaN, counts as 1.0 (the base is the cut itself).
    pub base_factor: f64,
}

impl Default for SkipLevels {
    fn default() -> Self {
        Self {
            min_ratio: 4.0,
            base_factor: 64.0,
        }
    }
}

/// Shared material handle for `POINTS`-mode tile content (`points` feature).
///
/// The crate spawns every point-cloud tile entity with this material so the
/// host owns point shading/sizing. The TurboTwin app sets it from its
/// `SharedPointMaterial` (the same material its whole-file `.laz` renditions
/// use); a standalone host inserts its own. Defaults to an empty handle — set
/// it before any `POINTS` tile spawns or those points render with the default
/// material.
#[cfg(feature = "points")]
#[derive(Resource, Default, Clone)]
pub struct PointTileMaterial(
    pub bevy::asset::Handle<bevy_pointcloud::point_cloud_material::PointCloudMaterial>,
);
