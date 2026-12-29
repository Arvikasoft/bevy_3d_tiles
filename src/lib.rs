//! 3D Tiles 1.1 streaming plugin.
//!
//! One traversal engine for tiled meshes, point clouds, and splats — the
//! generalization of the basemap streamer's proven selection/fetch machinery
//! from quadtree arithmetic to tileset-defined trees:
//!
//! * [`schema`] — `tileset.json` serde model.
//! * [`archive`] — `.3tz` ranged reader (tail-scan → `@3dtilesIndex1@` →
//!   two range-GETs per entry; one blob per tileset asset).
//! * [`traversal`] — flattened tile tree + the per-frame selection algorithm
//!   (per-tile geometricError SSE, zoom-out protection, frame-history
//!   kicking, Urgent/Normal/Preload priorities).
//! * [`fetch`] — byte sources (HTTP range / file / memory), Cache-Storage CAS
//!   for tile entries, abort plumbing, and the never-block-the-executor task
//!   spawning discipline.
//! * [`content`] — tile GLB → mesh / point / splat data (one decoder, three
//!   renderers).
//! * [`pick`] — what a host reads and steers instead of tile meshes, which
//!   are `RENDER_WORLD`-only: the CPU pick copy on every tile mesh entity
//!   ([`TilePickMesh`]) and crate-owned feature hiding ([`HiddenTileFeatures`]).
//! * this module — ECS wiring: per-frame selection, the request scheduler
//!   (priorities recomputed each frame, out-of-cut requests aborted),
//!   time-boxed content spawning, visibility cut, eviction, and the
//!   attach/detach surface the host's asset loader drives.
//!
//! **Anchoring**: a tileset attaches to an *anchor entity* — the twin
//! entity (ENU placement + per-frame twin transform) or a preview root. The
//! tileset's root entity is parented under the anchor with the rendition
//! correction as its local transform, so tiles inherit world placement the
//! exact way whole-file scenes do. Selection math runs in the tileset's local
//! frame: the camera is pulled into that frame per set, which keeps SSE exact
//! under rigid/uniform anchor transforms without rebuilding tree volumes.
//! Dev-trigger tilesets (`TT_TILES3D=…` / `?tiles3d=…`) stay world-anchored.
//!
//! ## Error convention (public SDK surface)
//!
//! Public fallible APIs return `thiserror` types, never `String`/`anyhow`:
//! [`fetch::FetchError`] (with cancellation as the distinct
//! [`fetch::FetchError::Aborted`] variant — callers treat an abort differently
//! from a failure), [`archive::ArchiveError`], and
//! [`content::DecodeError`] (staged: permanent content failures vs
//! environmental transcoder-shim failures). Internal helpers may pass plain
//! `String` messages; the typed boundary is the public function signature.

use std::collections::BTreeSet;
use std::sync::Arc;

use bevy::camera::Projection;
use bevy::camera::primitives::{Aabb, Frustum, Sphere};
use bevy::camera::visibility::NoAutoAabb;
use bevy::math::{DMat4, DVec3, Vec3A};
use bevy::prelude::*;
use bevy::window::RequestRedraw;

pub mod api;
pub mod archive;
pub mod content;
pub mod draco;
pub mod fetch;
pub mod geo;
pub mod geodesy;
mod index_writes;
// wasm-only KTX2 transcode shim binding; native uses bevy basis-universal.
#[cfg(target_arch = "wasm32")]
pub mod ktx2;
pub mod pick;
pub mod schema;
pub mod traversal;

// The README's Rust blocks compile as doctests, so the quickstart cannot drift
// from the API (it used `..default()` on `Tiles3dAttach` before 0.5 had one).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

// The bevy-free CPU half of tile decode — split
// into the sibling `bevy_3d_tiles_prepare` crate so a host worker can link it
// without bevy. Re-exported wholesale (and `meshopt` at its old path) so
// nothing downstream breaks.
pub use bevy_3d_tiles_prepare as prepare;
pub use bevy_3d_tiles_prepare::meshopt;

#[cfg(feature = "points")]
pub use api::PointTileMaterial;
pub use api::{
    EcefOrigin, SkipLevels, TileFeaturePick, TileFeatureResolver, TileGeometry, TileOwner,
    TilePrepareFn, TilePrepareHook, TilePriorityClass, TileRequestHeaders, TileRequestHeadersFn,
    TileSseMultiplier, TileTextureFn, TileTextureHook, Tiles3dCamera, Tiles3dLoadPolicy,
    Tiles3dSet,
};
pub use pick::{HiddenTileFeatures, TilePickMesh};

use archive::Archive3tz;
use content::{DecodedItem, DecodedPrimitive, DecodedTile};
#[cfg(test)]
use fetch::ExplodedBase;
use fetch::{BudgetCounter, ByteSource, LiveSession, TilesetSource};
use index_writes::TileIndexQueue;
use pick::FeatureOwners;
use traversal::{History, SelectParams, TileContent, TileTree, TreeFrame, ZUP_TO_BEVY};

use geodesy::WGS84_EQUATORIAL_RADIUS_M;

// Heavy tile-content renderer types — point clouds (`points`) and Gaussian
// splats (`splats`). The host supplies the `Assets` stores (its own render
// plugins register them) and, for points, the shared [`PointTileMaterial`].
#[cfg(feature = "splats")]
use bevy_gaussian_splatting::{CloudSettings, PlanarGaussian3d, PlanarGaussian3dHandle};
#[cfg(feature = "points")]
use bevy_pointcloud::point_cloud::{PointCloud, PointCloud3d};
#[cfg(feature = "points")]
use bevy_pointcloud::point_cloud_material::PointCloudMaterial3d;

/// The Google Photorealistic 3D Tiles root tileset. The org's API key
/// is appended per request, never stored in the row.
pub const GOOGLE_P3DT_ROOT_URL: &str = "https://tile.googleapis.com/v1/3dtiles/root.json";

/// Committed demo tileset (see `examples/gen_tiles3d_fixture.rs`). The path
/// doubles as a relative URL under Trunk (assets are `copy-dir`'d) and a
/// relative file path for native runs from the crate root.
const FIXTURE_SPEC: &str = "assets/fixtures/tiles3d-demo/tileset.json";

/// App-global streamer tuning, read fresh every traversal.
///
/// **Host override contract:** insert a `Tiles3dConfig` resource *before*
/// `add_plugins(Tiles3dPlugin)` to override any field — [`Tiles3dPlugin::build`]
/// uses `init_resource`, which never overwrites an already-present resource, so
/// the host's values win. This is a supported, tested seam
/// (`host_inserted_config_wins`), not an accident; the TurboTwin host relies on
/// it to lower `max_concurrent_loads`/`max_spawns_per_frame` on wasm.
///
/// These knobs are app-global. For a threshold that differs *per tileset* in one
/// app — a dense single-asset preview framed close vs. the globe basemap — use
/// [`Tiles3dAttach::sse_threshold_px`] instead of mutating this at runtime.
#[derive(Resource, Debug, Clone)]
pub struct Tiles3dConfig {
    /// Refine while a tile's screen-space error exceeds this (px). App-global
    /// default; a set attached with [`Tiles3dAttach::sse_threshold_px`] overrides
    /// it for that set only.
    pub sse_threshold_px: f64,
    /// Distance-relaxed detail falloff (metres) — see
    /// [`SelectParams::detail_falloff_m`]. Caps how far the cut refines toward
    /// the horizon so a grazing view doesn't graft+stream the whole visible
    /// hemisphere (the P3DT "tilt → 98 k-tile tree" finding). `0` disables.
    pub detail_falloff_m: f64,
    /// Max tile fetch+decode tasks in flight, **GLOBAL across every tileset**
    /// (0.2.0; ≤0.1.x applied this per set, so a 20-tileset scene streamed
    /// with 20× the intended concurrency and the decode spikes ratcheted a
    /// wasm host's grows-only heap). Sets are served in iteration order each
    /// frame; earlier sets' tiles going in-flight frees slots for later sets
    /// on the following frames, so everyone converges.
    pub max_concurrent_loads: usize,
    /// Main-thread time box: max decoded tiles turned into entities per frame.
    pub max_spawns_per_frame: usize,
    /// Main-thread time box for RE-spawns: max hidden-tile re-entries turned
    /// back into entities per frame, **GLOBAL across every tileset** (like
    /// `max_concurrent_loads`, unlike the per-set counter this replaced).
    ///
    /// Deliberately NOT `max_spawns_per_frame`: that one boxes DECODE (a wasm
    /// host lowers it to 2 because one tile's GLB+meshopt decode is tens of ms
    /// on the single main thread), while a respawn re-uses the already-decoded
    /// assets and costs a `spawn` plus whatever the host's `Added<…>` adapters
    /// do. Sharing the field made a 23-tileset scene refill a re-entered area
    /// at 2 tiles/set/frame — seconds of visible catch-up under an orbit.
    pub max_respawns_per_frame: usize,
    /// Frames an out-of-cut tile stays resident before eviction (zoom/orbit
    /// in-and-back reuse, mirrors basemap). Generous: P3DT content is never
    /// CAS-cached (ToS), so every eviction is a real re-download and the
    /// view rebuilds coarse-to-fine.
    pub grace_frames: u64,
    /// Hard cap on resident (spawned) tiles per tileset.
    pub max_resident_tiles: usize,
    /// Tree-compaction floor: don't reclaim grafted subtrees until the tree has
    /// at least this many nodes (and has grown ≥50% since the last pass). The
    /// P3DT tree grows monotonically as external tilesets graft in while you
    /// fly — without reclamation it crept 16k→43k nodes in ~30 s, slowing every
    /// per-frame O(tree) pass. The compactor drops whole grafted subtrees that
    /// have been out of view past the grace window; revisiting re-grafts them.
    pub tree_compact_min: usize,
    /// Memory-pressure valve: when the **decoded geometry bytes** of all
    /// resident tiles (summed across tilesets — mesh attributes + indices,
    /// see `content::resident_cost_bytes`) exceed this budget, the effective
    /// SSE threshold inflates by the overshoot ratio (clamped ×8) — the cut
    /// coarsens, `want_visible` shrinks, and eviction can actually reclaim.
    /// Past 1.5× the budget, NEW loads stop starting entirely (the hard
    /// stop): with many tilesets even the coarsest cut has a byte floor no
    /// SSE inflation can go below, and bounded degradation must win over a
    /// wasm host dying with "memory access out of bounds". `0` disables both.
    ///
    /// 0.2.0 semantics change: ≤0.1.x compared this against RAW compressed
    /// content bytes (~3-10× smaller than what actually stays in the heap) —
    /// re-tune stored budgets upward accordingly.
    pub memory_budget_bytes: u64,
    /// Extra pressure multiplier supplied by the HOST's global memory ledger
    /// (its own GLB budgets, wasm heap high-water, …), folded into the SSE
    /// inflation product each traversal (result still clamped ×8). 1.0 = no
    /// external pressure. Lets tiles coarsen when memory is eaten by things
    /// this crate can't see.
    pub external_pressure: f32,
    /// Host-controlled emergency brake: while `true` no NEW tile loads start.
    /// Resident tiles keep rendering, eviction keeps running. For a wasm host
    /// to latch near the 4 GiB linear-memory wall, where another decode spike
    /// would trap the module.
    pub halt_new_loads: bool,
}

/// SSE-threshold inflation for the memory-pressure valve: 1.0 under budget,
/// the overshoot ratio above it, clamped so a pathological set degrades to
/// visibly-coarse rather than unbounded thrash.
fn memory_pressure_factor(resident_bytes: u64, budget_bytes: u64) -> f64 {
    if budget_bytes == 0 || resident_bytes <= budget_bytes {
        return 1.0;
    }
    (resident_bytes as f64 / budget_bytes as f64).min(8.0)
}

impl Default for Tiles3dConfig {
    fn default() -> Self {
        Self {
            // 10 px, below the 3D-Tiles standard 16 (`DEFAULT_SSE_THRESHOLD_PX`):
            // a tile selected at 16 can cover ~16 screen px per geometric-error
            // unit, so its baked texture upscales and reads blurry — especially
            // zoomed out, where each tile fills more screen. 10 pulls one finer
            // level so texel≈pixel (crisper), affordable now compaction bounds
            // the tree. Costs more P3DT requests; raise toward 16 to cut quota.
            sse_threshold_px: 10.0,
            // ~2 km: near terrain stays sharp, the horizon coarsens. Tuned
            // against the live autzen P3DT view (cam ~10–20 m up); raise for
            // high-altitude orbits, lower if the tree still grows too far out.
            detail_falloff_m: 2000.0,
            // 16 (the basemap baseline): on wasm every tile decode runs on the
            // single main thread, so a full-LOD wave of large leaves at 32-wide
            // floods it and stutters. 16 halves that burst while still resolving
            // P3DT's ~20-deep tileset.json graft chain with ample breadth. The
            // real fix for the decode hitch is a worker pool (off-main-thread).
            max_concurrent_loads: 16,
            max_spawns_per_frame: 4,
            // Generous next to the decode box: no fetch, no decode, no asset
            // insert and no GPU upload — a re-entering tile is a `spawn` against
            // handles that are already live. Sized so a whole re-entered ground
            // area (hundreds of tiles) refills in a handful of frames instead of
            // trickling in visibly behind the camera.
            max_respawns_per_frame: 64,
            grace_frames: 600,
            max_resident_tiles: 1024,
            // Comfortable working set before reclaiming: the grace window keeps
            // recently-seen grafts, so this is mostly the floor that stops us
            // compacting tiny trees. Re-grafting a reclaimed area is a real
            // re-fetch (P3DT is never CAS-cached), so don't set it too tight.
            tree_compact_min: 16_384,
            // Off by default — native address space is effectively unbounded.
            // wasm hosts should set a budget (see the field docs).
            memory_budget_bytes: 0,
            external_pressure: 1.0,
            halt_new_loads: false,
        }
    }
}

/// Google P3DT per-layer config, denormalized from the project row.
///
/// `Debug` prints `api_key: ".."`, never the key.
#[derive(Clone)]
pub struct P3dtParams {
    /// Org's Map Tiles API key (client-visible by design).
    pub api_key: String,
    /// Hard per-day stop on billable session-opening (root) requests; 0 = no
    /// client-side cap (a cost guardrail). Sessioned tile requests are
    /// unmetered by Google and never charged against this.
    pub daily_request_cap: u32,
}

impl std::fmt::Debug for P3dtParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("P3dtParams")
            .field("api_key", &"..")
            .field("daily_request_cap", &self.daily_request_cap)
            .finish()
    }
}

/// Attach a streaming tileset under an anchor entity (resolver routing — sent
/// by the host's asset loader for `"3dtiles"` renditions, and by the layers
/// resolver for world layers).
///
/// `Debug` prints `url` without its query, fragment or userinfo.
#[derive(Message, Clone)]
pub struct Tiles3dAttach {
    /// Entity the tileset root parents under (twin entity / preview root).
    /// Tile placement = anchor's world transform × `local` × tile transforms.
    /// Georeferenced (ECEF) tilesets ignore the anchor's transform — they
    /// place themselves via the project origin's ENU frame; the anchor only
    /// scopes their lifecycle (detach-by-anchor, GC).
    pub anchor: Entity,
    /// `.3tz` blob URL (SAS-signed) or an exploded `tileset.json` URL. The
    /// query of an exploded URL (a signature, a token, a version) rides only
    /// on requests of the tileset to the same scheme, host and port, external
    /// tilesets included ([`TileRequestHeaders`] lists the entry URIs that
    /// get no credential); an entry URI's own value for a parameter wins. Such a tileset skips the persistent web content cache.
    pub url: String,
    /// Per-rendition correction transform (pivot/facing/unit fix-up).
    pub local: Transform,
    /// Owning entity id, when anchored to one — spawned tile content gets a
    /// [`TileOwner`] tag so the host's selection / highlight / focus keep
    /// working. `None` for world-anchored / standalone tilesets.
    pub owner_id: Option<String>,
    /// Display label for logs/debug (asset id, twin id…).
    pub label: String,
    /// Google P3DT session config: routes the open through a live, keyed,
    /// budget-capped, never-cached source. `None` = a normal tileset.
    pub p3dt: Option<P3dtParams>,
    /// Per-tileset screen-space-error refine threshold (physical px), overriding
    /// [`Tiles3dConfig::sse_threshold_px`] for this set only. `None` = use the
    /// app-global config value.
    ///
    /// Set this when one app streams tilesets with very different framings. The
    /// config default (10 px) is tuned for a globe basemap seen from far off,
    /// where a low threshold buys crisp texels cheaply. A dense *single-asset*
    /// preview framed close to its bounding radius is the opposite case: that
    /// same 10 px over-refines a 500 k-tri root a level or two into millions of
    /// resident triangles for no visible gain. Raise it (e.g. 24) for such sets
    /// while the basemap keeps the sharp global default.
    pub sse_threshold_px: Option<f64>,
    /// Keep this set's tile meshes in the MAIN world too (`MAIN_WORLD |
    /// RENDER_WORLD`, the ≤0.4 behaviour). Default `false`: tile meshes are
    /// `RENDER_WORLD`-only, so after their first upload `Assets<Mesh>` holds no
    /// vertex data for them and `Mesh::attribute()`/`indices()`/
    /// `morph_targets()` panic on them. Every tile mesh entity carries a
    /// [`TilePickMesh`] for CPU raycasts either way.
    ///
    /// Set it for a set whose meshes something must read in full: an outline
    /// extracted with [`build_submesh`] (it needs real normals), a physics proxy,
    /// bevy_picking's mesh backend, or a bevy_mod_outline `OutlineVolume` on a
    /// bevy_mod_outline ≤ 0.14 (its pipeline key reads `morph_targets()`). The
    /// main-world indices stay PRISTINE while [`HiddenTileFeatures`] cuts the GPU
    /// copy, so pick through [`TilePickMesh`] even then.
    pub main_world_meshes: bool,
    /// Flat normals, as glTF asks for, on lit meshes whose tile has no `NORMAL`.
    /// Default `false`: smooth normals. Shared vertices are duplicated, so such
    /// a mesh takes more memory. A [`TilePrepareHook`] that extracts geometry
    /// has to turn [`content::ExtractOptions::normals`] off for this to apply.
    pub flat_normals: bool,
    /// Extra HTTP request headers for this tileset's requests (for example
    /// `Authorization`), asked for per request. The crate sends them only to the
    /// scheme, host and port of `url`; the contract is on [`TileRequestHeaders`].
    /// Ignored, and never called, when `p3dt` is `Some`. Default `None`.
    pub request_headers: Option<TileRequestHeaders>,
}

impl std::fmt::Debug for Tiles3dAttach {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tiles3dAttach")
            .field("anchor", &self.anchor)
            .field("url", &fetch::redact_url(&self.url))
            .field("local", &self.local)
            .field("owner_id", &self.owner_id)
            .field("label", &self.label)
            .field("p3dt", &self.p3dt)
            .field("sse_threshold_px", &self.sse_threshold_px)
            .field("main_world_meshes", &self.main_world_meshes)
            .field("flat_normals", &self.flat_normals)
            .field("request_headers", &self.request_headers)
            .finish()
    }
}

/// Everything empty / `None`, anchored to `Entity::PLACEHOLDER`: set `anchor`
/// and `url`, and fill the rest with `..default()` so a field added later does
/// not break the literal.
impl Default for Tiles3dAttach {
    fn default() -> Self {
        Self {
            anchor: Entity::PLACEHOLDER,
            url: String::new(),
            local: Transform::IDENTITY,
            owner_id: None,
            label: String::new(),
            p3dt: None,
            sse_threshold_px: None,
            main_world_meshes: false,
            flat_normals: false,
            request_headers: None,
        }
    }
}

/// Tear down any tileset anchored to this entity (rebind / mode switch).
/// Despawning the anchor outright works too — sets garbage-collect when
/// their root entity dies with the hierarchy.
#[derive(Message, Debug, Clone, Copy)]
pub struct Tiles3dDetach {
    pub anchor: Entity,
}

/// Marker on each spawned tile root entity.
#[derive(Component, Debug)]
pub struct Tiles3dTile {
    pub set_id: u64,
    /// Spawn-time tile index. **Debug/`Name` only** — never read for logic, and
    /// it goes stale after `compact_grafted_subtrees` renumbers the tree (the
    /// authoritative tile→entity map is the set's `slots`, which IS remapped).
    pub tile: usize,
}

/// Per-tile load slot.
#[derive(Debug, Clone, Copy)]
enum TileSlot {
    NotLoaded,
    /// Fetch+decode task running; results carry the generation so a
    /// cancelled-then-reissued tile drops the stale payload. The generation
    /// also keys the abort registry (`fetch::trigger_abort`).
    InFlight {
        generation: u64,
    },
    /// Content decoded and RESIDENT (its assets are alive in `Assets<*>`,
    /// held by `ActiveTileset::caches[tile]`).
    Ready {
        /// The spawned tile-root entity, or `None` while the tile is out of the
        /// render cut: a hidden tile gives up its ENTITIES but keeps its assets
        /// (0.2.4 hidden-tile despawn — see [`CachedItem`]). Re-entry respawns
        /// from the cache; only eviction drops the assets.
        entity: Option<Entity>,
        /// Decoded geometry bytes (`content::resident_cost_bytes`) — what the
        /// memory-pressure valve sums; see
        /// [`Tiles3dConfig::memory_budget_bytes`].
        bytes: u64,
        /// What the tile costs in CPU memory now (pick copies, plus full meshes
        /// for a `main_world_meshes` set) — [`Tiles3dSets::resident_cpu_bytes`].
        cpu_bytes: u64,
        /// What the tile's feature tables cost in CPU memory (the per-triangle
        /// feature ids and the resolved owner tables kept for picking) —
        /// [`Tiles3dSets::resident_feature_bytes`].
        feature_bytes: u64,
    },
    /// Terminal fetch/decode failure — never re-queued this session.
    Failed,
}

/// One resident tile's spawn recipe, built once at decode time and kept for the
/// life of the [`TileSlot::Ready`] slot (0.2.4 hidden-tile despawn).
///
/// Holding these handles is what keeps a hidden tile's meshes/textures in
/// `Assets<*>` — [`Tiles3dSets::resident_content_bytes`] is deliberately
/// unchanged by a despawn, because the memory really is still resident. A
/// re-entering tile therefore costs a `spawn` (the GPU upload reuses the live
/// `RenderAssets`), never a re-download or re-decode; only eviction drops the
/// cache and reclaims the bytes.
///
/// The tile-root transform is NOT cached: it is recomposed at respawn from the
/// CURRENT [`EcefOrigin`], so a tile that was hidden across an origin rebase
/// comes back in the right place.
#[derive(Clone)]
enum CachedItem {
    Mesh {
        mesh: Handle<Mesh>,
        material: Handle<StandardMaterial>,
        transform: Transform,
        pick: Option<TileFeaturePick>,
        /// Decode-time bounds (`None` only for a mesh with no positions);
        /// spawned with `NoAutoAabb`, so `calculate_bounds` never visits tiles.
        aabb: Option<Aabb>,
        /// The CPU pick copy, shared by every entity spawned from this item.
        pick_mesh: TilePickMesh,
        /// Local feature id → interned owner ordinal (`FeatureOwners`), for
        /// feature primitives; one `Arc` per tile.
        owner_ix: Option<Arc<[u32]>>,
    },
    #[cfg(feature = "points")]
    Points {
        cloud: Handle<PointCloud>,
        transform: Transform,
    },
    #[cfg(feature = "splats")]
    Splat {
        cloud: Handle<PlanarGaussian3d>,
        transform: Transform,
    },
}

/// How a set's tree coordinates reach Bevy world space.
enum SetFrame {
    /// Set-local frame: the root entity's `GlobalTransform` (anchor chain ×
    /// rendition correction) places the set; selection pulls the camera into
    /// set-local coordinates.
    Anchored,
    /// Tree coordinates are ECEF: placement = the ENU frame at the
    /// project origin, recomputed from absolutes in f64 on origin change
    /// (basemap's rebase model — no accumulated drift; one view, true world
    /// positions — a spaceborne anchor puts ground tiles at their real
    /// height far below, exactly like basemap terrain). `built` = the
    /// origin resident tile transforms were composed at.
    Ecef { built: Option<DMat4> },
}

/// One external-tileset graft, recorded so the tree compactor can drop a stale
/// grafted subtree and restore its graft-point's content for re-fetching.
#[derive(Debug, Clone)]
struct GraftRecord {
    /// The host tile the external tileset was grafted under (its `content.uri`
    /// was cleared at graft time).
    at: usize,
    /// Root of the grafted subtree (the external tileset's root node).
    child_root: usize,
    /// The graft-point's original `content.uri` — restored verbatim if the
    /// subtree is reclaimed, so a later visit re-fetches and re-grafts it.
    uri: String,
}

/// One streaming tileset.
pub struct ActiveTileset {
    id: u64,
    label: String,
    tree: TileTree,
    source: TilesetSource,
    slots: Vec<TileSlot>,
    /// Per-tile spawn recipe of every [`TileSlot::Ready`] tile (empty for every
    /// other state) — see [`CachedItem`]. Index-aligned with `slots`, so it
    /// rides `resize`/`gather` with the rest of the per-tile arrays.
    caches: Vec<Vec<CachedItem>>,
    history: History,
    /// Frame each tile was last in the wanted set (eviction clock).
    last_touched: Vec<u64>,
    /// External tilesets grafted into `tree`, for compaction (reclaim + restore).
    grafts: Vec<GraftRecord>,
    /// `tree.len()` at the last compaction pass — the compactor only re-scans
    /// once the tree has grown ≥50% past this (amortizes its O(tree) cost).
    compact_high_water: usize,
    root_entity: Entity,
    /// Anchor entity when attached via [`Tiles3dAttach`] (None = world-anchored
    /// dev set).
    anchor: Option<Entity>,
    /// Owning entity id ([`TileOwner`] tagging + placeholder clearing).
    owner_id: Option<String>,
    /// Per-set SSE threshold override (physical px) from
    /// [`Tiles3dAttach::sse_threshold_px`]; `None` falls back to the app-global
    /// [`Tiles3dConfig::sse_threshold_px`] in the traversal.
    sse_threshold_px: Option<f64>,
    /// [`Tiles3dAttach::main_world_meshes`].
    main_world_meshes: bool,
    /// [`Tiles3dAttach::flat_normals`].
    flat_normals: bool,
    /// [`Tiles3dAttach::request_headers`] (`None` for a P3DT set).
    request_headers: Option<TileRequestHeaders>,
    /// Whether the anchor's placeholder cube has been stripped yet.
    placeholder_cleared: bool,
    /// Last logged render-cut shape `(tiles, min_depth, max_depth)` —
    /// transitions are the observable trace of LOD swaps.
    last_cut: Option<(usize, u32, u32)>,
    /// Placement frame: anchored set-local vs georeferenced ECEF.
    frame: SetFrame,
    /// Per-tile `CESIUM_RTC` centers (ECEF) — composed into the spawn
    /// transform in f64, kept for origin rebases.
    rtc_centers: Vec<Option<DVec3>>,
    /// Aggregated tile `asset.copyright` fragments (P3DT attribution).
    copyrights: BTreeSet<String>,
    /// Budget-exhausted warning emitted (log once, not per frame).
    budget_warned: bool,
    /// The streaming camera's motion in this set's frame (fly-past filter).
    motion: CameraMotion,
}

impl ActiveTileset {
    fn tree_frame(&self) -> TreeFrame {
        match self.frame {
            SetFrame::Anchored => TreeFrame::Local,
            SetFrame::Ecef { .. } => TreeFrame::Ecef,
        }
    }

    fn is_live(&self) -> bool {
        matches!(self.source, TilesetSource::Live(_))
    }
}

/// Attribution side-band of the streaming tilesets, read by the basemap's
/// overlay system: aggregated tile copyrights (P3DT ToS requires showing
/// them) and whether Google content is on screen (logo requirement).
#[derive(Resource, Default, PartialEq, Eq)]
pub struct TilesetCredits {
    pub lines: Vec<String>,
    pub google_visible: bool,
    /// A georeferenced (ECEF) tileset is rendering a cut — it IS the ground,
    /// so the metric ground grid should hide exactly like it does for the
    /// basemap (read by the host's ground-grid toggle).
    pub ground_covering: bool,
}

/// Cumulative tile-decode span stats — the host's F3 instrument. Accumulated
/// per landed tile in `receive_tiles3d` from
/// [`content::DecodedTile::stage_ms`]; see that field's doc for the exact span
/// boundaries (they are load-bearing for deciding where decode work runs).
///
/// **Read spans 0–2, never span 3 alone.** Span 3 (tex) is wall time around an
/// `.await`, so on wasm it absorbs whatever other tiles decode while it is
/// suspended and over-reads by an unbounded amount. The inputs for that
/// decision are spans 0–2 plus `window.__tt_ktx2_stats` (the host's
/// synchronous-transcode counter), which is the CPU truth for what span 3 is
/// trying to measure.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct Tiles3dDecodeStats {
    /// Content tiles decoded (subtree grafts don't decode geometry).
    pub tiles: u64,
    /// Cumulative ms per span: `[prep, parse, geom, tex]`.
    pub stage_ms: [f64; 4],
    /// Worst single-tile total decode ms.
    pub worst_ms: f32,
    /// Mesh primitives decoded (each becomes one tile mesh entity and one draw).
    pub primitives: u64,
    /// The subset of `primitives` with a base-color texture.
    pub textured_primitives: u64,
    /// Distinct untextured PBR factor sets per decoded tile, summed over tiles:
    /// how many untextured materials the decoded tiles actually needed.
    pub material_keys: u64,
}

impl Tiles3dDecodeStats {
    /// Per-span averages in ms (zeros before the first tile).
    pub fn avg_ms(&self) -> [f64; 4] {
        let n = self.tiles.max(1) as f64;
        self.stage_ms.map(|s| s / n)
    }

    pub(crate) fn record(&mut self, tile: &DecodedTile) {
        let stage_ms = tile.stage_ms;
        self.tiles += 1;
        for (acc, s) in self.stage_ms.iter_mut().zip(stage_ms) {
            *acc += f64::from(s);
        }
        self.worst_ms = self.worst_ms.max(stage_ms.iter().sum());
        let mut keys = std::collections::HashSet::new();
        for item in &tile.items {
            // Irrefutable with neither `points` nor `splats` (one variant).
            #[allow(irrefutable_let_patterns)]
            let DecodedItem::Mesh(p) = item else {
                continue;
            };
            self.primitives += 1;
            if p.material.base_color_image.is_some() {
                self.textured_primitives += 1;
            } else {
                keys.insert(MaterialKey::of(&p.material));
            }
        }
        self.material_keys += keys.len() as u64;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum AlphaModeKey {
    Opaque,
    Mask(u32),
    Blend,
}

impl From<content::TileAlphaMode> for AlphaModeKey {
    fn from(m: content::TileAlphaMode) -> Self {
        match m {
            content::TileAlphaMode::Opaque => Self::Opaque,
            content::TileAlphaMode::Mask(cutoff) => Self::Mask(cutoff.to_bits()),
            content::TileAlphaMode::Blend => Self::Blend,
        }
    }
}

/// Every PBR factor the crate sets on an UNTEXTURED tile material, bit-exact.
/// Two untextured primitives with equal keys need the same `StandardMaterial`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MaterialKey {
    base_color: [u32; 4],
    metallic: u32,
    roughness: u32,
    unlit: bool,
    double_sided: bool,
    alpha_mode: AlphaModeKey,
}

impl MaterialKey {
    fn of(m: &content::DecodedMaterial) -> Self {
        Self {
            base_color: m.base_color.map(f32::to_bits),
            metallic: m.metallic.to_bits(),
            roughness: m.roughness.to_bits(),
            unlit: m.unlit,
            double_sided: m.double_sided,
            alpha_mode: m.alpha_mode.into(),
        }
    }
}

/// The ONLY tile-material constructor. An untextured primitive's material is a
/// function of its key alone, so a glTF field the crate starts reading later has
/// to enter the key too, and can never make two different primitives share one.
/// A textured primitive is `StandardMaterial { base_color_texture, ..material_for(key) }`.
///
/// Defaults to `AlphaMode::Opaque` (no discard and no alpha, so the GPU keeps
/// early-Z under the dense overdraw of photogrammetry tiles), while honouring
/// authored glTF `MASK` and `BLEND` modes.
fn material_for(key: MaterialKey) -> StandardMaterial {
    let [r, g, b, a] = key.base_color.map(f32::from_bits);
    StandardMaterial {
        base_color: Color::LinearRgba(LinearRgba::new(r, g, b, a)),
        metallic: f32::from_bits(key.metallic),
        perceptual_roughness: f32::from_bits(key.roughness),
        unlit: key.unlit,
        alpha_mode: match key.alpha_mode {
            AlphaModeKey::Opaque => AlphaMode::Opaque,
            AlphaModeKey::Mask(cutoff) => AlphaMode::Mask(f32::from_bits(cutoff)),
            AlphaModeKey::Blend => AlphaMode::Blend,
        },
        cull_mode: if key.double_sided {
            None
        } else {
            Some(bevy::render::render_resource::Face::Back)
        },
        ..default()
    }
}

/// [`TileMaterialCache`] clears itself past this many entries.
const MATERIAL_CACHE_CAP: usize = 4096;

/// One shared `StandardMaterial` per untextured [`MaterialKey`], across every
/// tile and tileset: equal-factor draws then share a bind group, and a landing
/// or respawning tile creates no material. Strong handles, so an entry outlives
/// the tiles that used it; that is bounded by the distinct factor sets a scene
/// uses (tens on a real site), and past [`MATERIAL_CACHE_CAP`] the map is
/// cleared. Clearing is safe: every live tile holds its own handle.
#[derive(Resource, Default)]
struct TileMaterialCache(std::collections::HashMap<MaterialKey, Handle<StandardMaterial>>);

impl TileMaterialCache {
    fn get_or_add(
        &mut self,
        key: MaterialKey,
        materials: &mut Assets<StandardMaterial>,
    ) -> Handle<StandardMaterial> {
        if self.0.len() >= MATERIAL_CACHE_CAP && !self.0.contains_key(&key) {
            self.0.clear();
        }
        self.0
            .entry(key)
            .or_insert_with(|| materials.add(material_for(key)))
            .clone()
    }
}

/// Live tilesets + scheduler counters.
#[derive(Resource, Default)]
pub struct Tiles3dSets {
    sets: Vec<ActiveTileset>,
    /// Anchors whose tileset open is still in flight — counted by
    /// [`Tiles3dSets::has_anchor`] so the asset loader doesn't double-attach
    /// while `tileset.json` streams, and cleared by a detach so the landing
    /// open is dropped instead of resurrecting a torn-down anchor.
    pending_anchors: std::collections::HashSet<Entity>,
    /// Anchors whose open failed terminally — never retried for the same
    /// entity (no per-frame retry storms; a respawned twin is a new entity
    /// and gets a fresh attempt).
    failed_anchors: std::collections::HashSet<Entity>,
    frame: u64,
    next_set_id: u64,
    next_generation: u64,
    /// [`Tiles3dSets::resident_content_bytes`] as of the end of the last
    /// Drive. Written on EVERY exit path of `drive_tiles3d` and re-summed from
    /// the slots each frame (minus that frame's evictions), never tracked
    /// across frames, so it cannot drift.
    resident_bytes: u64,
    /// [`Tiles3dSets::resident_cpu_bytes`], kept exactly like `resident_bytes`.
    resident_cpu: u64,
    /// [`Tiles3dSets::resident_feature_bytes`], kept exactly like `resident_bytes`.
    resident_feature: u64,
    /// Feature owner ids interned at tile build (`build_tile_cache`).
    owners: FeatureOwners,
    /// Feature primitives decoded since the last `apply_feature_visibility`,
    /// which gives them their hidden mask in their spawn frame.
    fresh: Vec<FreshFeatureItem>,
}

/// A feature primitive that landed this frame. Self-contained (no tile index),
/// so nothing Drive renumbers or evicts in between can make it point elsewhere.
struct FreshFeatureItem {
    mesh: AssetId<Mesh>,
    pick_mesh: TilePickMesh,
    owner_ix: Arc<[u32]>,
    main_world: bool,
}

/// Ready (resident) `(decoded, cpu, feature)` bytes across `sets` — the slow
/// sum the cache replaces, kept for Drive's rare early-return path.
fn ready_bytes(sets: &[ActiveTileset]) -> (u64, u64, u64) {
    sets.iter()
        .flat_map(|s| s.slots.iter())
        .fold((0, 0, 0), |(b, c, f), slot| match slot {
            TileSlot::Ready {
                bytes,
                cpu_bytes,
                feature_bytes,
                ..
            } => (b + bytes, c + cpu_bytes, f + feature_bytes),
            _ => (b, c, f),
        })
}

impl Tiles3dSets {
    /// Whether `anchor` is taken: streaming, opening, or terminally failed.
    /// The asset loader treats `true` as "nothing to do this frame".
    pub fn has_anchor(&self, anchor: Entity) -> bool {
        self.pending_anchors.contains(&anchor)
            || self.failed_anchors.contains(&anchor)
            || self.sets.iter().any(|s| s.anchor == Some(anchor))
    }

    /// Decoded geometry bytes of every resident tile across all sets — the
    /// same sum the memory-pressure valve uses (what sits in CPU memory is
    /// [`Tiles3dSets::resident_cpu_bytes`]). For the host's global memory
    /// ledger (feed the overshoot back as
    /// [`Tiles3dConfig::external_pressure`]).
    ///
    /// **As of the end of the last [`Tiles3dSet::Drive`]**, and O(1) (since
    /// 0.5; it walked every slot of every set before). Tiles that land in a
    /// frame's [`Tiles3dSet::Receive`] count from that frame's Drive on, so a
    /// reader ordered before Drive sees the previous frame's figure.
    pub fn resident_content_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// What resident tile geometry costs in CPU memory NOW, across all sets:
    /// [`TilePickMesh`] copies (positions + pristine indices), plus the full
    /// meshes of sets attached with [`Tiles3dAttach::main_world_meshes`], plus
    /// point/splat buffers. Same "as of the last Drive", O(1) contract as
    /// [`Tiles3dSets::resident_content_bytes`], which keeps its meaning (decoded
    /// geometry bytes, what the memory valve budgets) so the cut is unchanged.
    pub fn resident_cpu_bytes(&self) -> u64 {
        self.resident_cpu
    }

    /// What the resident feature tables cost in CPU memory NOW, across all
    /// sets: the per-triangle feature ids and the resolved owner tables that
    /// [`TileFeaturePick`] serves picking from (tables shared by a tile's
    /// primitives are counted once). Tiles without feature metadata, and
    /// feature tiles on a set with no [`TileFeatureResolver`], count 0.
    ///
    /// Additive: it is in neither [`Tiles3dSets::resident_content_bytes`] nor
    /// [`Tiles3dSets::resident_cpu_bytes`], which keep their meaning. A host
    /// that wants the full heap figure adds it to the CPU figure. Same "as of
    /// the last Drive", O(1) contract as the other two.
    pub fn resident_feature_bytes(&self) -> u64 {
        self.resident_feature
    }

    /// Root-volume bounding sphere of the tileset anchored to `anchor`, in
    /// the tileset's local (root-entity) frame — for camera framing. The
    /// caller composes the root entity's `GlobalTransform`, so ECEF sets
    /// (whose volumes are planetary ECEF, not root-entity-local) return
    /// `None` — world layers aren't camera-framing targets.
    pub fn root_volume_for_anchor(&self, anchor: Entity) -> Option<(Entity, Vec3, f32)> {
        let set = self.sets.iter().find(|s| s.anchor == Some(anchor))?;
        if !matches!(set.frame, SetFrame::Anchored) {
            return None;
        }
        let (center, radius) = set.tree.nodes.first()?.volume.bounding_sphere();
        Some((set.root_entity, center.as_vec3(), radius as f32))
    }

    /// Root entity of the **anchored** tileset on `anchor`, whose local
    /// `Transform` is the rendition correction (the asset loader re-applies a
    /// changed correction to it for live alignment — hot-reload). ECEF
    /// (world-layer / P3DT) sets place themselves via the project origin, so
    /// their root carries no editable correction and is excluded.
    pub fn root_entity_for_anchor(&self, anchor: Entity) -> Option<Entity> {
        let set = self.sets.iter().find(|s| s.anchor == Some(anchor))?;
        matches!(set.frame, SetFrame::Anchored).then_some(set.root_entity)
    }

    /// Id of the tileset attached to `anchor`, in **any** frame (anchored or
    /// ECEF/world-layer). It is the same id the crate puts on every piece of
    /// that set's geometry as [`TileGeometry::set_id`], so a host can key its own
    /// per-tileset state — materials, clip layers, styling, render layers — off
    /// the anchor it attached and then apply it to the spawned content.
    ///
    /// `None` while the tileset's open is still in flight, or after a detach.
    ///
    /// Deliberately does **not** filter on [`SetFrame::Anchored`] the way
    /// `root_entity_for_anchor` above does. That one is about the editable
    /// rendition correction, which only anchored sets carry. This one is about
    /// identifying a tileset at all — and ECEF world-layer sets (basemaps,
    /// terrain, P3DT) are precisely the ones a host most wants to key state off.
    /// Adding a frame filter here would silently blind hosts to them.
    pub fn set_id_for_anchor(&self, anchor: Entity) -> Option<u64> {
        self.sets
            .iter()
            .find(|s| s.anchor == Some(anchor))
            .map(|s| s.id)
    }
}

/// Anchor info carried through the async tileset open.
#[derive(Debug, Clone)]
struct AttachTarget {
    anchor: Entity,
    local: Transform,
    owner_id: Option<String>,
    sse_threshold_px: Option<f64>,
    main_world_meshes: bool,
    flat_normals: bool,
    request_headers: Option<TileRequestHeaders>,
}

/// What one tile's content fetch produced.
enum TileOutput {
    Content(Box<DecodedTile>),
    /// `content.uri` named another tileset.json (external tileset — the
    /// P3DT tree is built of these): graft it under the tile.
    Subtree(Box<schema::Tileset>),
}

/// Async-task → ECS messages.
enum Tiles3dMsg {
    TilesetOpened {
        label: String,
        attach: Option<AttachTarget>,
        /// Boxed: a parsed tileset tree dwarfs the per-tile variant.
        result: Result<(TilesetSource, Box<schema::Tileset>), String>,
    },
    TileContent {
        set_id: u64,
        /// Resolves to the slot at receive time by matching this generation —
        /// NOT by a captured tile index, which `compact_grafted_subtrees` may
        /// renumber while the fetch is in flight.
        generation: u64,
        result: Result<TileOutput, String>,
    },
}

#[derive(Resource)]
struct Tiles3dChannel {
    tx: crossbeam_channel::Sender<Tiles3dMsg>,
    rx: crossbeam_channel::Receiver<Tiles3dMsg>,
}

impl Default for Tiles3dChannel {
    fn default() -> Self {
        let (tx, rx) = crossbeam_channel::unbounded();
        Self { tx, rx }
    }
}

/// The 3D Tiles streaming plugin.
///
/// Every resource it owns is registered with `init_resource`, which does **not**
/// overwrite a resource the host already inserted. That makes pre-insertion the
/// supported override seam: insert a tuned [`Tiles3dConfig`] (or any host-supplied
/// seam resource) *before* `add_plugins(Tiles3dPlugin)` and the host's value wins.
/// Guarded by the `host_inserted_config_wins` test so a future refactor to
/// `insert_resource` can't silently break it.
pub struct Tiles3dPlugin;

impl Plugin for Tiles3dPlugin {
    fn build(&self, app: &mut App) {
        // `init_resource`, NOT `insert_resource`: a host-inserted config survives
        // (the documented override contract — see the struct + `Tiles3dConfig` docs).
        app.init_resource::<Tiles3dConfig>()
            .init_resource::<Tiles3dSets>()
            .init_resource::<Tiles3dChannel>()
            .init_resource::<TilesetCredits>()
            .init_resource::<Tiles3dDecodeStats>()
            .init_resource::<TileMaterialCache>()
            .init_resource::<HiddenTileFeatures>()
            .init_resource::<TileIndexQueue>()
            // Host-supplied seams (defaults are inert: no origin, no resolver,
            // no prepare hook). The host overwrites these via its own adapter
            // systems (or pre-inserts them); a standalone viewer leaves them
            // and streams local/relative sets.
            .init_resource::<EcefOrigin>()
            .init_resource::<TileFeatureResolver>()
            .init_resource::<TilePrepareHook>()
            .init_resource::<TileTextureHook>()
            .init_resource::<Tiles3dLoadPolicy>()
            .add_message::<Tiles3dAttach>()
            .add_message::<Tiles3dDetach>()
            .add_systems(Startup, (latch_compressed_formats, init_dev_tileset))
            .add_systems(First, index_writes::clear_tile_index_queue)
            // The public ordering seam: hosts order against `Tiles3dSet`
            // (Receive → Drive), e.g. a memory ledger between the two.
            .configure_sets(Update, (Tiles3dSet::Receive, Tiles3dSet::Drive).chain())
            .add_systems(
                Update,
                (
                    (apply_attach_detach, receive_tiles3d)
                        .chain()
                        .in_set(Tiles3dSet::Receive),
                    (drive_tiles3d, apply_feature_visibility, update_google_logo)
                        .chain()
                        .in_set(Tiles3dSet::Drive),
                ),
            );
        // The shared point material the host sets before any POINTS tile spawns.
        #[cfg(feature = "points")]
        app.init_resource::<PointTileMaterial>();
    }

    /// The render half of [`HiddenTileFeatures`], in `finish` so it works
    /// whatever order the host adds this plugin and the render plugins in.
    fn finish(&self, app: &mut App) {
        index_writes::register_render(app);
    }
}

/// Latch the adapter's supported GPU-compressed texture formats for KTX2 tile
/// decode. `CompressedImageFormatSupport` is inserted into the main world
/// by `RenderPlugin::finish` from the render device; absent on a headless build,
/// where KTX2/UASTC transcodes to RGBA8 instead. One-shot — the OnceLock ignores
/// later sets (the latch-don't-toggle discipline from the MSAA work).
fn latch_compressed_formats(support: Option<Res<bevy::image::CompressedImageFormatSupport>>) {
    if let Some(support) = support {
        content::set_supported_compressed_formats(support.0);
    }
}

// ── Tileset opening ──────────────────────────────────────────────────────────

/// The dev trigger: `TT_TILES3D` env var (native) or `?tiles3d=` query param
/// (wasm). Value `fixture`, a `.3tz` path/URL, or a `tileset.json` path/URL.
fn dev_source_spec() -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var("TT_TILES3D").ok().filter(|s| !s.is_empty())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let search = web_sys::window()?.location().search().ok()?;
        let params = web_sys::UrlSearchParams::new_with_str(&search).ok()?;
        params.get("tiles3d").filter(|s| !s.is_empty())
    }
}

fn init_dev_tileset(channel: Res<Tiles3dChannel>) {
    let Some(spec) = dev_source_spec() else {
        return;
    };
    let spec = if spec == "fixture" {
        FIXTURE_SPEC.to_string()
    } else {
        spec
    };
    info!(
        "tiles3d: dev trigger — opening {}",
        fetch::redact_url(&spec)
    );
    spawn_tileset_open(spec, None, None, channel.tx.clone());
}

/// Drain attach/detach messages from the host's asset loader.
fn apply_attach_detach(
    mut attaches: MessageReader<Tiles3dAttach>,
    mut detaches: MessageReader<Tiles3dDetach>,
    channel: Res<Tiles3dChannel>,
    mut sets: ResMut<Tiles3dSets>,
    mut commands: Commands,
) {
    for msg in detaches.read() {
        // Cancel a still-opening attach: when its TilesetOpened lands, the
        // missing pending entry drops it. A rebind also forgives an earlier
        // terminal failure — the new asset deserves its own attempt.
        sets.pending_anchors.remove(&msg.anchor);
        sets.failed_anchors.remove(&msg.anchor);
        let Tiles3dSets { sets, .. } = &mut *sets;
        sets.retain(|set| {
            if set.anchor != Some(msg.anchor) {
                return true;
            }
            info!("tiles3d: detaching {} from {:?}", set.label, msg.anchor);
            abort_in_flight(set);
            if let Ok(mut e) = commands.get_entity(set.root_entity) {
                e.despawn();
            }
            false
        });
    }
    for msg in attaches.read() {
        // One set per anchor: duplicate sends (resolver retries while the
        // open is in flight) are absorbed here.
        if sets.has_anchor(msg.anchor) {
            continue;
        }
        info!(
            "tiles3d: attaching {} ({}) to {:?}",
            msg.label,
            fetch::redact_url(&msg.url),
            msg.anchor
        );
        sets.pending_anchors.insert(msg.anchor);
        spawn_tileset_open(
            msg.url.clone(),
            msg.p3dt.clone(),
            Some(AttachTarget {
                anchor: msg.anchor,
                local: msg.local,
                owner_id: msg.owner_id.clone(),
                sse_threshold_px: msg.sse_threshold_px,
                main_world_meshes: msg.main_world_meshes,
                flat_normals: msg.flat_normals,
                // A P3DT source has its own key: the host's headers never
                // reach it.
                request_headers: msg.request_headers.clone().filter(|_| msg.p3dt.is_none()),
            }),
            channel.tx.clone(),
        );
    }
}

/// Abort every in-flight request of a set (detach/GC path).
fn abort_in_flight(set: &ActiveTileset) {
    for slot in &set.slots {
        if let TileSlot::InFlight { generation } = slot {
            fetch::trigger_abort(*generation);
        }
    }
}

/// Open a tileset (async): resolve the source kind, fetch + parse the root
/// `tileset.json`, report back on the channel.
fn spawn_tileset_open(
    spec: String,
    p3dt: Option<P3dtParams>,
    attach: Option<AttachTarget>,
    tx: crossbeam_channel::Sender<Tiles3dMsg>,
) {
    fetch::spawn_io(async move {
        let headers = attach.as_ref().and_then(|a| a.request_headers.clone());
        let result = open_tileset(&spec, p3dt, headers).await;
        let _ = tx.send(Tiles3dMsg::TilesetOpened {
            label: fetch::redact_url(&spec).into_owned(),
            attach,
            result,
        });
    });
}

/// Whether a spec is a URL: `http(s)://` anywhere, and every spec on the web
/// (a relative path is a same-origin URL in the browser). On native anything
/// else is a local path.
fn is_url_spec(spec: &str) -> bool {
    cfg!(target_arch = "wasm32") || spec.starts_with("http://") || spec.starts_with("https://")
}

fn byte_source_for(spec: &str) -> ByteSource {
    if is_url_spec(spec) {
        ByteSource::Http(spec.to_string())
    } else {
        ByteSource::File(spec.into())
    }
}

/// Whether a spec names a packed archive. Checked on the URL *path* — a SAS
/// query string (`…/demo.3tz?se=…&sig=…`) must not hide the extension.
fn is_archive_spec(spec: &str) -> bool {
    spec.split(['?', '#'])
        .next()
        .unwrap_or(spec)
        .ends_with(".3tz")
}

/// Directory prefix (with trailing `/`) of a tileset-relative URI, for
/// rebasing an external tileset's content URIs onto its own location.
/// `None` when the URI has no directory part (root-level subtree).
fn uri_dir_prefix(uri: &str) -> Option<String> {
    let path = uri.split(['?', '#']).next().unwrap_or(uri);
    path.rsplit_once('/').map(|(dir, _)| format!("{dir}/"))
}

/// Whether fetched content bytes are an external `tileset.json` rather than
/// tile geometry. By CONTENT, never by URI: P3DT serves both from
/// extensionless paths. A tileset is JSON with `root` + `geometricError`
/// (no glTF document has the latter); GLBs carry the `glTF` magic.
fn looks_like_external_tileset(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"glTF") {
        return false;
    }
    let first = bytes.iter().find(|b| !b.is_ascii_whitespace());
    first == Some(&b'{')
        && content::memmem(bytes, b"\"geometricError\"")
        && content::memmem(bytes, b"\"root\"")
}

/// Walk a parsed tileset for the first content URI carrying a `session`
/// query param and adopt it into the live session (the P3DT protocol: the
/// root response embeds the token in its child URIs; every subsequent
/// request must echo it).
fn adopt_session(live: &LiveSession, tileset: &schema::Tileset) {
    fn find(tile: &schema::Tile) -> Option<String> {
        if let Some(content) = &tile.content
            && let Some(session) = fetch::extract_session_param(&content.uri)
        {
            return Some(session);
        }
        tile.children.iter().find_map(find)
    }
    if let Some(session) = find(&tileset.root) {
        let fresh = !live.has_session();
        live.set_session(session);
        if fresh {
            info!("tiles3d: P3DT session established");
        }
    }
}

/// `headers` must be `None` for a P3DT attach (the caller drops them).
async fn open_tileset(
    spec: &str,
    p3dt: Option<P3dtParams>,
    headers: Option<TileRequestHeaders>,
) -> Result<(TilesetSource, Box<schema::Tileset>), String> {
    if let Some(p3dt) = p3dt {
        // Live sessioned endpoint (Google P3DT): keyed, budget-capped,
        // never CAS-cached. The root fetch is the billed "root request".
        let budget = BudgetCounter::new(p3dt.daily_request_cap, Some("p3dt"));
        let live = Arc::new(LiveSession::new(spec, p3dt.api_key, budget));
        let source = TilesetSource::Live(live.clone());
        let bytes = source
            .read_entry_cached(spec, None)
            .await
            .map_err(|e| format!("fetch P3DT root: {e}"))?;
        let tileset = schema::parse_tileset(&bytes).map_err(|e| format!("parse P3DT root: {e}"))?;
        adopt_session(&live, &tileset);
        return Ok((source, Box::new(tileset)));
    }
    let source = if is_archive_spec(spec) {
        let archive = Archive3tz::open_with(byte_source_for(spec), headers.clone())
            .await
            .map_err(|e| format!("open 3tz: {e}"))?;
        TilesetSource::Archive(Arc::new(archive))
    } else {
        // `…/tileset.json` (or a bare base): entries resolve against the base.
        TilesetSource::Exploded(fetch::exploded_base(spec, is_url_spec(spec)))
    };
    let bytes = source
        .read_entry_cached_with("tileset.json", None, headers.as_ref())
        .await
        .map_err(|e| format!("fetch tileset.json: {e}"))?;
    let tileset = schema::parse_tileset(&bytes).map_err(|e| format!("parse tileset.json: {e}"))?;
    Ok((source, Box::new(tileset)))
}

// ── ECS drain: tilesets + decoded tile content ───────────────────────────────

/// Drain async results into the ECS, time-boxed: at most
/// `max_spawns_per_frame` content spawns per frame (the main-thread budget);
/// the rest stay queued in the channel for the next frame.
#[allow(clippy::too_many_arguments)]
fn receive_tiles3d(
    channel: Res<Tiles3dChannel>,
    config: Res<Tiles3dConfig>,
    origin: Res<EcefOrigin>,
    // Per-feature owner resolver: at spawn, a feature tile's triangles are
    // tagged with their resolved owner id ([`TileOwner`]) so the host's
    // click/hover/outline machinery treats each feature as its own entity.
    // Inert by default — every feature falls back to the tile's anchor owner.
    resolver: Res<TileFeatureResolver>,
    mut sets: ResMut<Tiles3dSets>,
    mut decode_stats: ResMut<Tiles3dDecodeStats>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut material_cache: ResMut<TileMaterialCache>,
    mut images: ResMut<Assets<Image>>,
    // Read-only: host-decoded textures are bound through it as their tile
    // lands, and released through it when their delivery is dropped.
    texture_hook: Res<TileTextureHook>,
    #[cfg(feature = "points")] mut clouds: ResMut<Assets<PointCloud>>,
    #[cfg(feature = "points")] point_material: Res<PointTileMaterial>,
    #[cfg(feature = "splats")] mut splats: ResMut<Assets<PlanarGaussian3d>>,
    mut commands: Commands,
) {
    let mut spawned = 0usize;
    while spawned < config.max_spawns_per_frame {
        let Ok(msg) = channel.rx.try_recv() else {
            break;
        };
        match msg {
            Tiles3dMsg::TilesetOpened {
                label,
                attach,
                result,
            } => match result {
                Ok((source, tileset)) => {
                    // An anchored open must still be wanted (not detached
                    // while in flight) and its anchor must still exist (the
                    // twin/preview may have despawned during the fetch).
                    if let Some(a) = &attach {
                        let still_pending = sets.pending_anchors.remove(&a.anchor);
                        if !still_pending || commands.get_entity(a.anchor).is_err() {
                            info!("tiles3d: {label}: anchor gone before open finished — dropping");
                            continue;
                        }
                    }
                    let anchor = attach.as_ref().map(|a| a.anchor);
                    // Frame decision: live P3DT and detected
                    // georeferenced tilesets are ECEF trees placed via the
                    // project origin's ENU frame; everything else is a
                    // local-metres Z-up set placed by its anchor entity.
                    let georef = matches!(source, TilesetSource::Live(_))
                        || geo::tileset_is_georeferenced(&tileset);
                    let (frame, world_from_tileset, tree_frame) = if georef {
                        (
                            SetFrame::Ecef { built: None },
                            DMat4::IDENTITY,
                            TreeFrame::Ecef,
                        )
                    } else {
                        (SetFrame::Anchored, ZUP_TO_BEVY, TreeFrame::Local)
                    };
                    match TileTree::build(&tileset, world_from_tileset, tree_frame) {
                        Ok(tree) => {
                            let n = tree.len();
                            let id = sets.next_set_id;
                            sets.next_set_id += 1;
                            // ECEF sets are NOT parented under the anchor:
                            // their placement comes from the ENU frame, and
                            // an anchor transform (twin placement) must not
                            // shift them. The anchor still scopes lifecycle.
                            let mut root = commands.spawn((
                                Name::new(format!("Tiles3d({label})")),
                                Visibility::default(),
                            ));
                            if georef {
                                root.insert(Transform::IDENTITY);
                            } else {
                                root.insert(attach.as_ref().map(|a| a.local).unwrap_or_default());
                                if let Some(a) = &attach {
                                    root.insert(ChildOf(a.anchor));
                                }
                            }
                            let root_entity = root.id();
                            let mut history = History::default();
                            history.resize(n);
                            debug!(
                                "tiles3d: {label}: {n} tiles{}",
                                if georef {
                                    " (georeferenced — ECEF frame)"
                                } else {
                                    ""
                                }
                            );
                            sets.sets.push(ActiveTileset {
                                id,
                                label,
                                tree,
                                source,
                                slots: vec![TileSlot::NotLoaded; n],
                                caches: vec![Vec::new(); n],
                                history,
                                last_touched: vec![0; n],
                                grafts: Vec::new(),
                                compact_high_water: n,
                                root_entity,
                                anchor: attach.as_ref().map(|a| a.anchor),
                                sse_threshold_px: attach.as_ref().and_then(|a| a.sse_threshold_px),
                                main_world_meshes: attach
                                    .as_ref()
                                    .is_some_and(|a| a.main_world_meshes),
                                flat_normals: attach.as_ref().is_some_and(|a| a.flat_normals),
                                request_headers: attach
                                    .as_ref()
                                    .and_then(|a| a.request_headers.clone()),
                                owner_id: attach.and_then(|a| a.owner_id),
                                placeholder_cleared: false,
                                last_cut: None,
                                frame,
                                rtc_centers: vec![None; n],
                                copyrights: BTreeSet::new(),
                                budget_warned: false,
                                motion: CameraMotion::default(),
                            });
                        }
                        Err(e) => {
                            if let Some(anchor) = anchor {
                                sets.failed_anchors.insert(anchor);
                            }
                            error!("tiles3d: {label}: unusable tileset: {e}");
                        }
                    }
                }
                Err(e) => {
                    if let Some(a) = &attach {
                        sets.pending_anchors.remove(&a.anchor);
                        sets.failed_anchors.insert(a.anchor);
                    }
                    error!("tiles3d: {label}: {e}");
                }
            },
            Tiles3dMsg::TileContent {
                set_id,
                generation,
                result,
            } => {
                let Tiles3dSets {
                    sets: active,
                    owners,
                    fresh,
                    ..
                } = &mut *sets;
                let Some(set) = active.iter_mut().find(|s| s.id == set_id) else {
                    release_delivery(&texture_hook, &result);
                    continue;
                };
                // Resolve the slot by GENERATION, never the message's captured
                // tile index: `compact_grafted_subtrees` renumbers the tree, so
                // a result landing after a compaction carries a stale (possibly
                // out-of-range) index — indexing `slots[tile]` with it panicked.
                // The generation is globally unique, so this finds the in-flight
                // slot at its CURRENT index and naturally drops a cancelled,
                // reissued, or compacted-away payload (no matching InFlight gen).
                let Some(tile) = set.slots.iter().position(
                    |s| matches!(s, TileSlot::InFlight { generation: g } if *g == generation),
                ) else {
                    release_delivery(&texture_hook, &result);
                    continue;
                };
                match result {
                    Ok(TileOutput::Subtree(external)) => {
                        spawned += 1;
                        if let TilesetSource::Live(live) = &set.source {
                            adopt_session(live, &external);
                        }
                        let consumed_uri = set.tree.nodes[tile].content_uri.clone();
                        match set.tree.graft(tile, &external, set.tree_frame()) {
                            Ok(new_root) => {
                                // Per spec, an external tileset's relative
                                // content URIs resolve against ITS location,
                                // not the host root — rebase them onto the
                                // subtree's directory. (P3DT URIs are
                                // absolute paths; untouched.)
                                if let Some(prefix) =
                                    consumed_uri.as_deref().and_then(uri_dir_prefix)
                                {
                                    for node in &mut set.tree.nodes[new_root..] {
                                        if let Some(u) = &node.content_uri
                                            && !u.starts_with('/')
                                            && !u.contains("://")
                                        {
                                            node.content_uri = Some(format!("{prefix}{u}"));
                                        }
                                    }
                                }
                                // The graft consumed the content: the tile is
                                // a plain interior node now; its subtree's
                                // slots ride the same per-tile arrays.
                                set.tree.nodes[tile].content_uri = None;
                                let n = set.tree.len();
                                set.slots.resize(n, TileSlot::NotLoaded);
                                set.caches.resize(n, Vec::new());
                                set.last_touched.resize(n, 0);
                                set.rtc_centers.resize(n, None);
                                set.history.resize(n);
                                set.slots[tile] = TileSlot::NotLoaded;
                                // Record the graft so the compactor can later
                                // reclaim this subtree and restore the host's
                                // content for re-fetching (consumed_uri is Some —
                                // the tile had external-tileset content).
                                if let Some(uri) = consumed_uri {
                                    set.grafts.push(GraftRecord {
                                        at: tile,
                                        child_root: new_root,
                                        uri,
                                    });
                                }
                                debug!(
                                    "tiles3d: {}: external tileset grafted at tile {tile} \
                                     (tree now {n} tiles)",
                                    set.label
                                );
                            }
                            Err(e) => {
                                error!(
                                    "tiles3d: {}: unusable external tileset at tile {tile}: {e}",
                                    set.label
                                );
                                set.slots[tile] = TileSlot::Failed;
                            }
                        }
                    }
                    Ok(TileOutput::Content(decoded)) => {
                        spawned += 1;
                        decode_stats.record(&decoded);
                        let DecodedTile {
                            items,
                            content_bytes: _,
                            rtc_center,
                            copyright,
                            stage_ms: _,
                        } = *decoded;
                        set.rtc_centers[tile] = rtc_center;
                        if let Some(c) = copyright {
                            for frag in c.split(';') {
                                let frag = frag.trim();
                                if !frag.is_empty() {
                                    set.copyrights.insert(frag.to_string());
                                }
                            }
                        }
                        // ECEF sets compose placement against the CURRENT
                        // origin in f64; tiles landing before the origin
                        // resolves wait (re-requested once it exists).
                        let Some(transform) =
                            tile_spawn_transform(set, tile, origin.world_from_ecef)
                        else {
                            release_host_tokens(&texture_hook, &items);
                            set.slots[tile] = TileSlot::NotLoaded;
                            continue;
                        };
                        let renderers = ContentRenderers {
                            #[cfg(feature = "points")]
                            clouds: &mut clouds,
                            #[cfg(feature = "splats")]
                            splats: &mut splats,
                            _marker: std::marker::PhantomData,
                        };
                        // Resident cost = decoded geometry bytes, measured from
                        // the actual buffers (not the raw content len — see
                        // `content::resident_cost_bytes`).
                        let Some((cache, resident_cost, cpu_bytes, feature_bytes)) =
                            build_tile_cache(
                                &mut meshes,
                                &mut materials,
                                &mut material_cache,
                                &mut images,
                                &texture_hook,
                                renderers,
                                &resolver,
                                set,
                                items,
                                owners,
                                fresh,
                            )
                        else {
                            // The host no longer holds one of its textures:
                            // nothing was spawned, and the cut re-requests the
                            // tile, which decodes again with fresh ones (the
                            // origin-unresolved path above, same transition).
                            set.slots[tile] = TileSlot::NotLoaded;
                            continue;
                        };
                        // Spawned HIDDEN; `drive_tiles3d` flips it visible in
                        // this same frame if the cut selects it (the documented
                        // `Added<TileGeometry>` window for host adapters).
                        let entity = spawn_tile_entities(
                            &mut commands,
                            #[cfg(feature = "points")]
                            &point_material,
                            set,
                            tile,
                            transform,
                            &cache,
                            Visibility::Hidden,
                        );
                        set.caches[tile] = cache;
                        set.slots[tile] = TileSlot::Ready {
                            entity: Some(entity),
                            bytes: resident_cost,
                            cpu_bytes,
                            feature_bytes,
                        };
                    }
                    Err(e) => {
                        warn!(
                            "tiles3d: {}: tile {tile} ({:?}) failed terminally: {e}",
                            set.label, set.tree.nodes[tile].content_uri
                        );
                        set.slots[tile] = TileSlot::Failed;
                    }
                }
            }
        }
    }
}

/// A tile's spawn transform in its set's frame. Anchored sets: the
/// precomposed `world_from_content` (the root entity's transform chain
/// finishes placement). ECEF sets: `world_from_ecef × ecef_from_content ×
/// rtc` composed **in f64** against the current origin — the planetary
/// magnitudes cancel before the f32 cast (the altitude-anchor jitter
/// lesson). `None` = the origin isn't resolved yet — the caller re-queues
/// the tile.
fn tile_spawn_transform(
    set: &ActiveTileset,
    tile: usize,
    origin: Option<DMat4>,
) -> Option<Transform> {
    let node = &set.tree.nodes[tile];
    match set.frame {
        SetFrame::Anchored => Some(Transform::from_matrix(node.world_from_content.as_mat4())),
        SetFrame::Ecef { .. } => {
            let o = origin?;
            let m = compose_ecef_tile_matrix(o, node.world_from_content, set.rtc_centers[tile]);
            Some(Transform::from_matrix(m.as_mat4()))
        }
    }
}

/// Which out-of-cut tiles must NOT give up their entities this frame, and
/// whether any wanted tile is still waiting for one (0.2.4 hidden-tile despawn).
///
/// A wanted tile with `entity: None` has nothing of itself on screen — it is
/// starved by the respawn budget, or waiting for the origin — so whatever is
/// currently covering its screen area has to stay. Under REPLACE refinement
/// that is exactly its
/// **ancestors** (zooming in: the coarse parent holds until the children land)
/// and its **descendants** (zooming out: the fine children hold until the parent
/// lands). Everything else in the set is unrelated screen area and leaves on the
/// frame it leaves the cut — which is the entire point of despawning.
///
/// A set-wide hold instead of this one was the first cut of the feature and it
/// undid the feature: while ANY tile was starved, every out-of-cut tile of that
/// set stayed spawned AND VISIBLE, so `drawn` climbed toward `resident` for as
/// long as the camera moved and a refining parent drew on top of its own
/// children. Under a host budget of 2 respawns per frame that state was
/// effectively permanent during motion.
fn refinement_hold(
    tree: &TileTree,
    want_visible: &[bool],
    slots: &[TileSlot],
) -> (Vec<bool>, bool) {
    let mut hold = vec![false; tree.len()];
    let mut starved = false;
    let mut down: Vec<usize> = Vec::new();
    for i in 0..tree.len() {
        if !want_visible[i] || !matches!(slots[i], TileSlot::Ready { entity: None, .. }) {
            continue;
        }
        starved = true;
        let mut up = tree.nodes[i].parent;
        while let Some(a) = up {
            hold[a] = true;
            up = tree.nodes[a].parent;
        }
        down.extend(tree.nodes[i].children.iter().copied());
        while let Some(d) = down.pop() {
            if hold[d] {
                continue; // subtree already marked
            }
            hold[d] = true;
            down.extend(tree.nodes[d].children.iter().copied());
        }
    }
    (hold, starved)
}

/// Real time over which the fly-past filter measures camera motion. Long
/// enough that a camera moved at a lower rate than the frames are drawn (a
/// fixed-step or network-driven camera) still reads as a steady speed.
const MOTION_WINDOW: std::time::Duration = std::time::Duration::from_millis(100);

/// The streaming camera's motion in one set's frame, for the fly-past filter
/// ([`Tiles3dLoadPolicy::min_dwell_s`]): the last sample, and the rates
/// measured between the last two samples (held until the next one).
#[derive(Default)]
struct CameraMotion {
    sample: Option<MotionSample>,
    /// `(velocity, spin)` per second, in the set frame.
    rate: Option<(DVec3, DVec3)>,
}

struct MotionSample {
    camera: Entity,
    /// `Time<Real>::elapsed()`: whole nanoseconds, so window edges are exact.
    at: std::time::Duration,
    pos: DVec3,
    forward: DVec3,
}

impl CameraMotion {
    /// Feed this frame's camera pose (set frame) at real time `now`, and
    /// return the rates to judge with, if there are any yet.
    fn update(
        &mut self,
        camera: Entity,
        now: std::time::Duration,
        pos: DVec3,
        forward: DVec3,
    ) -> Option<(DVec3, DVec3)> {
        let sample = MotionSample {
            camera,
            at: now,
            pos,
            forward,
        };
        let Some(last) = self.sample.as_ref().filter(|s| s.camera == camera) else {
            // First sight of this camera: no rate until a window has passed.
            self.sample = Some(sample);
            self.rate = None;
            return None;
        };
        match now.checked_sub(last.at) {
            // Time ran backwards (a replaced clock): start over, quietly.
            None => {
                self.sample = Some(sample);
                self.rate = None;
            }
            Some(window) if window >= MOTION_WINDOW => {
                let dt = window.as_secs_f64();
                let vel = (pos - last.pos) / dt;
                // |f₀ × f₁| = sin of the turn, so this is the spin for the
                // small turns of one window, and exactly zero when the view
                // does not turn.
                let spin = last.forward.cross(forward) / dt;
                self.rate = (vel.is_finite() && spin.is_finite()).then_some((vel, spin));
                self.sample = Some(sample);
            }
            // Inside the window: the last rate holds.
            Some(_) => {}
        }
        self.rate
    }
}

/// The tiles of `tree` in root-first order: every parent before its children.
fn root_first(tree: &TileTree) -> Vec<usize> {
    let mut order = Vec::with_capacity(tree.len());
    let mut stack: Vec<usize> = if tree.is_empty() { vec![] } else { vec![0] };
    while let Some(i) = stack.pop() {
        order.push(i);
        stack.extend(tree.nodes[i].children.iter().copied());
    }
    order
}

/// `out[i]`: `flag` holds for `i` or for a tile below it. `order` is
/// [`root_first`].
fn in_subtree(tree: &TileTree, order: &[usize], flag: impl Fn(usize) -> bool) -> Vec<bool> {
    let mut out: Vec<bool> = (0..tree.len()).map(&flag).collect();
    for &i in order.iter().rev() {
        if let Some(p) = tree.nodes[i].parent {
            out[p] |= out[i];
        }
    }
    out
}

/// `nearest[i]`: the nearest STRICT ancestor of `i` that paints its area: a
/// rendered REPLACE tile. A rendered ADD tile paints its own content, not the
/// REPLACE area below it. `order` is [`root_first`].
fn nearest_painting_above(
    tree: &TileTree,
    order: &[usize],
    rendered: &[bool],
) -> Vec<Option<usize>> {
    let mut nearest = vec![None; tree.len()];
    for &i in order {
        let paints = rendered[i] && tree.nodes[i].refine == schema::Refine::Replace;
        for &c in &tree.nodes[i].children {
            nearest[c] = if paints { Some(i) } else { nearest[i] };
        }
    }
    nearest
}

/// Tiles the halt rule lets go of: with new loads halted, a Ready tile that
/// waits hidden under a rendered REPLACE tile (which paints its area) for a
/// swap that cannot complete. Not one with a rendered tile below it (an
/// ancestor of the cut, kept for zoom-out), and not while any load under the
/// same rendered tile is in flight (it still lands, and may complete the
/// swap).
fn halt_let_go(tree: &TileTree, rendered: &[bool], slots: &[TileSlot]) -> Vec<bool> {
    let order = root_first(tree);
    let nearest = nearest_painting_above(tree, &order, rendered);
    let paints_below = in_subtree(tree, &order, |i| rendered[i]);
    let flight_below = in_subtree(tree, &order, |i| {
        matches!(slots[i], TileSlot::InFlight { .. })
    });
    (0..tree.len())
        .map(|i| {
            matches!(slots[i], TileSlot::Ready { .. })
                && !paints_below[i]
                && nearest[i].is_some_and(|a| !flight_below[a])
        })
        .collect()
}

/// Requests the fly-past filter never holds back. "Rendered above" counts
/// rendered REPLACE tiles only: a rendered ADD tile paints its own content,
/// not the REPLACE area below it.
///
/// * the shallowest request of an area where nothing above it is rendered,
///   when nothing below it is rendered either (the fill of an area that
///   paints nothing: a cold start, new ground, a gap next to tiles on screen,
///   a gap under a rendered ADD tile, a fill the skip rule carried up), or
///   when it is Urgent (with skip levels, the new cut of a zoom-out over a
///   spot that paints nothing). Finer requests of that area, Urgent ones
///   too, are judged;
/// * under a rendered tile, a sibling of a tile that already waits for the
///   swap (Ready, visited this pass, not rendered). Requests deeper than the
///   waiting tile are judged.
///
/// Under a rendered tile every other request is judged, Urgent or not. A
/// tile the camera is inside is never held back anyway: it cannot leave the
/// screen, so its dwell has no end.
fn fly_past_exempt(
    tree: &TileTree,
    rendered: &[bool],
    touched: &[bool],
    slots: &[TileSlot],
    loads: &[traversal::LoadRequest],
) -> Vec<bool> {
    let n = tree.len();
    let order = root_first(tree);
    let nearest = nearest_painting_above(tree, &order, rendered);
    let paints_below = in_subtree(tree, &order, |i| rendered[i]);
    let waits = |i: usize| {
        nearest[i].is_some()
            && touched[i]
            && !rendered[i]
            && matches!(slots[i], TileSlot::Ready { .. })
    };
    // `waiting[p]`: children of `p` that wait for the swap.
    let mut waiting = vec![0usize; n];
    for i in (0..n).filter(|&i| waits(i)) {
        if let Some(p) = tree.nodes[i].parent {
            waiting[p] += 1;
        }
    }
    let (mut requested, mut urgent) = (vec![false; n], vec![false; n]);
    for req in loads {
        requested[req.tile] = true;
        urgent[req.tile] |= req.priority == traversal::Priority::Urgent;
    }
    let paints_nothing = |i: usize| nearest[i].is_none() && !paints_below[i];
    // `claimed[i]`: a tile above `i` in the same empty area is requested.
    let mut claimed = vec![false; n];
    for &i in &order {
        let claims = claimed[i] || (requested[i] && paints_nothing(i));
        for &c in &tree.nodes[i].children {
            claimed[c] = claims;
        }
    }
    (0..n)
        .map(|i| {
            (nearest[i].is_none() && !claimed[i] && (urgent[i] || !paints_below[i]))
                || tree.nodes[i]
                    .parent
                    .is_some_and(|p| waiting[p] > usize::from(waits(i)))
        })
        .collect()
}

/// `world_from_ecef(origin) × ecef_from_content × T(rtc_center)`, in f64.
fn compose_ecef_tile_matrix(
    world_from_ecef: DMat4,
    ecef_from_content: DMat4,
    rtc_center: Option<DVec3>,
) -> DMat4 {
    let mut m = world_from_ecef * ecef_from_content;
    if let Some(rtc) = rtc_center {
        m *= DMat4::from_translation(rtc);
    }
    m
}

/// Heavy-renderer asset stores threaded into [`build_tile_cache`] for
/// point-cloud (`points`) and Gaussian-splat (`splats`) tile content. Each
/// field exists only under its feature; with neither, this is just the
/// lifetime marker. The host's render plugins own the `Assets` stores.
struct ContentRenderers<'a> {
    #[cfg(feature = "points")]
    clouds: &'a mut Assets<PointCloud>,
    #[cfg(feature = "splats")]
    splats: &'a mut Assets<PlanarGaussian3d>,
    _marker: std::marker::PhantomData<&'a ()>,
}

/// One tile's feature owners: ALL of its node paths in one resolver call (so a
/// host builds its per-anchor lookup once per tile), with unresolved (empty)
/// ids falling back to the anchor rather than dropping picks.
fn resolve_owners(
    resolver: &TileFeatureResolver,
    anchor: &str,
    node_of_feature: &[String],
) -> Arc<[String]> {
    let paths: Vec<&str> = node_of_feature.iter().map(String::as_str).collect();
    let mut owners = resolver.resolve(anchor, &paths);
    for owner in &mut owners {
        if owner.is_empty() {
            *owner = anchor.to_string();
        }
    }
    owners.into()
}

/// Decode-side half: insert one tile's decoded items into the asset stores
/// ONCE and return the [`CachedItem`] spawn recipe, with the tile's decoded
/// geometry bytes and its CPU bytes (see [`TileSlot::Ready`]). The returned
/// handles are what keep the tile resident across hidden-tile despawns —
/// dropping them (eviction) is what actually reclaims the memory.
///
/// Each mesh gets its [`TilePickMesh`] copied BEFORE `meshes.add` (one memcpy
/// of positions + indices per decode, none per respawn), and goes
/// `RENDER_WORLD`-only unless the set opted out. Feature primitives are queued
/// on `fresh` so `apply_feature_visibility` cuts them in their spawn frame.
///
/// Host-decoded textures ([`content::DecodedMaterial::base_color_host`]) are
/// bound FIRST, before anything else is added: one `Image` asset and one
/// [`TileTextureHook`] call per token (one host bitmap fills one texture, so
/// primitives sharing a token share the handle). `None` = the hook refused a
/// token; the caller re-queues the tile, and the images added so far drop with
/// their handles. With no hook installed, such a primitive renders untextured.
#[allow(clippy::too_many_arguments)]
// `renderers` is only read by the cfg-gated point/splat arms; with neither
// feature it's unused. Scope the allow to that config so a genuinely unused
// param in the always-on mesh path is still caught.
#[cfg_attr(
    not(any(feature = "points", feature = "splats")),
    allow(unused_variables)
)]
fn build_tile_cache(
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    material_cache: &mut TileMaterialCache,
    images: &mut Assets<Image>,
    texture_hook: &TileTextureHook,
    renderers: ContentRenderers<'_>,
    resolver: &TileFeatureResolver,
    set: &ActiveTileset,
    mut items: Vec<DecodedItem>,
    owners: &mut FeatureOwners,
    fresh: &mut Vec<FreshFeatureItem>,
) -> Option<(Vec<CachedItem>, u64, u64, u64)> {
    let host_textures = bind_host_textures(images, texture_hook, &mut items)?;
    let anchor = set.owner_id.as_deref();
    // Feature highlight: a feature tile under an owner resolves its feature
    // paths to host sub-owners via the host [`TileFeatureResolver`], so the
    // host's click/hover/outline machinery can treat each feature as its own
    // thing. `has_resolver` gates the work: with no resolver every feature
    // resolves to the anchor anyway.
    let has_resolver = anchor.is_some() && resolver.0.is_some();
    let mut cache = Vec::with_capacity(items.len());
    let (mut resident, mut cpu, mut feature) = (0u64, 0u64, 0u64);
    // Resolved owners (and their interned ordinals), memoised by the
    // `node_of_feature` table they came from. Decode builds ONE table per tile
    // and shares it across the tile's primitives, so the resolver runs once per
    // tile and every primitive's pick shares one owner `Arc`. The memo holds
    // the source `Arc` itself, so the pointer it compares can never be a
    // freed-and-reused address.
    type OwnersOf = (Arc<Vec<String>>, Arc<[String]>, Arc<[u32]>);
    let mut tile_owners: Option<OwnersOf> = None;

    for item in items {
        let cost = content::item_cost_bytes(&item);
        resident += cost;
        match item {
            DecodedItem::Mesh(prim) => {
                let DecodedPrimitive {
                    transform: ptf,
                    mut mesh,
                    material,
                    features,
                    bounds,
                    computed_normals: _,
                } = *prim;
                let prim_transform = Transform::from_matrix(ptf);
                // Untextured: the one shared material for these factors.
                // Textured: its own material (the texture is unique to the tile),
                // which the tile cache then reuses on every respawn. A host
                // texture's image was added (and bound) up front.
                let key = MaterialKey::of(&material);
                let texture = match material.base_color_host {
                    Some(token) => host_textures.get(&token).cloned(),
                    None => material.base_color_image.map(|img| images.add(img)),
                };
                let mat_handle = match texture {
                    Some(texture) => materials.add(StandardMaterial {
                        base_color_texture: Some(texture),
                        ..material_for(key)
                    }),
                    None => material_cache.get_or_add(key, materials),
                };

                // ONE mesh per primitive, always — the Cesium model. Features
                // resolve at PICK time from the hit triangle via
                // [`TileFeaturePick`]; the old per-owner submesh split
                // (build_submesh + a mesh asset + a GPU upload PER FEATURE per
                // tile) was measured at seconds of main-thread hang per refine
                // wave even capped, while pure-decode tilesets only
                // micro-stuttered. Per-feature hover highlight moves to
                // render-state (a feature-id tint); selection
                // correctness is carried entirely by the pick table.
                let (pick, owner_ix) = match (features, has_resolver) {
                    (Some(f), true) => {
                        let (owner_of_feature, owner_ix) = match &tile_owners {
                            Some((table, resolved, ix))
                                if Arc::ptr_eq(table, &f.node_of_feature) =>
                            {
                                (Arc::clone(resolved), Arc::clone(ix))
                            }
                            _ => {
                                let resolved = resolve_owners(
                                    resolver,
                                    anchor.unwrap_or(""),
                                    &f.node_of_feature,
                                );
                                let ix: Arc<[u32]> =
                                    resolved.iter().map(|o| owners.intern(o)).collect();
                                feature += owner_table_bytes(&resolved, &ix);
                                tile_owners = Some((
                                    f.node_of_feature,
                                    Arc::clone(&resolved),
                                    Arc::clone(&ix),
                                ));
                                (resolved, ix)
                            }
                        };
                        feature += f.feature_of_triangle.len() as u64 * 4;
                        let pick = TileFeaturePick {
                            feature_of_triangle: f.feature_of_triangle.into(),
                            owner_of_feature,
                        };
                        (Some(pick), Some(owner_ix))
                    }
                    _ => (None, None),
                };
                let (pick_mesh, aabb) = pick_copy(&mut mesh, bounds, pick.as_ref());
                if !set.main_world_meshes {
                    mesh.asset_usage = bevy::asset::RenderAssetUsages::RENDER_WORLD;
                }
                cpu += pick_mesh.cpu_bytes() + if set.main_world_meshes { cost } else { 0 };
                let mesh = meshes.add(mesh);
                if let Some(owner_ix) = &owner_ix {
                    fresh.push(FreshFeatureItem {
                        mesh: mesh.id(),
                        pick_mesh: pick_mesh.clone(),
                        owner_ix: Arc::clone(owner_ix),
                        main_world: set.main_world_meshes,
                    });
                }
                cache.push(CachedItem::Mesh {
                    mesh,
                    material: mat_handle,
                    transform: prim_transform,
                    pick,
                    aabb,
                    pick_mesh,
                    owner_ix,
                });
            }
            #[cfg(feature = "points")]
            DecodedItem::Points { transform, points } => {
                cpu += cost;
                cache.push(CachedItem::Points {
                    cloud: renderers.clouds.add(PointCloud { points }),
                    transform: Transform::from_matrix(transform),
                });
            }
            #[cfg(feature = "splats")]
            DecodedItem::Splat {
                transform,
                gaussians,
            } => {
                cpu += cost;
                cache.push(CachedItem::Splat {
                    cloud: renderers.splats.add(PlanarGaussian3d::from(gaussians)),
                    transform: Transform::from_matrix(transform),
                });
            }
        }
    }
    Some((cache, resident, cpu, feature))
}

/// Heap bytes of one tile's resolved owner table plus its interned ordinals.
fn owner_table_bytes(resolved: &[String], ix: &[u32]) -> u64 {
    let strings: usize = resolved
        .iter()
        .map(|o| std::mem::size_of::<String>() + o.len())
        .sum();
    (strings + std::mem::size_of_val(ix)) as u64
}

/// Add and bind every host-decoded texture of one tile, taking each such
/// primitive's data-less `Image` out of its material: one asset and one hook
/// call per token. Returns token → handle, or `None` if the hook refused one
/// (every token of the tile is released, and the handles added so far drop,
/// and with them the images). Without a hook the textures are dropped, so
/// those primitives render untextured.
fn bind_host_textures(
    images: &mut Assets<Image>,
    hook: &TileTextureHook,
    items: &mut [DecodedItem],
) -> Option<std::collections::HashMap<u64, Handle<Image>>> {
    let mut bound = std::collections::HashMap::new();
    let mut refused = false;
    for item in items.iter_mut() {
        // Irrefutable with neither `points` nor `splats` (one variant).
        #[allow(irrefutable_let_patterns)]
        let DecodedItem::Mesh(p) = item else {
            continue;
        };
        let Some(token) = p.material.base_color_host else {
            continue;
        };
        let image = p.material.base_color_image.take();
        let Some(bind) = &hook.0 else {
            warn_no_texture_hook_once();
            continue;
        };
        if bound.contains_key(&token) {
            continue;
        }
        let Some(image) = image else {
            continue;
        };
        let handle = images.add(image);
        if !bind(token, Some(handle.id())) {
            debug!("tiles3d: host texture {token} is gone; re-queueing its tile");
            refused = true;
            break;
        }
        bound.insert(token, handle);
    }
    if refused {
        release_host_tokens(hook, items);
        return None;
    }
    Some(bound)
}

/// Release every host texture token of a delivery the crate drops, so the
/// host frees what it decoded for it now (see [`TileTextureHook`]).
fn release_host_tokens(hook: &TileTextureHook, items: &[DecodedItem]) {
    if let Some(hook) = &hook.0 {
        for token in content::host_tokens(items) {
            hook(token, None);
        }
    }
}

/// [`release_host_tokens`] for a tile message whose slot is gone.
fn release_delivery(hook: &TileTextureHook, result: &Result<TileOutput, String>) {
    if let Ok(TileOutput::Content(tile)) = result {
        release_host_tokens(hook, &tile.items);
    }
}

/// One-time warning for a host texture token with no [`TileTextureHook`] to
/// bind it: the tile renders untextured.
fn warn_no_texture_hook_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        warn!("tiles3d: a tile carries a host-decoded texture but no TileTextureHook is installed; rendering it untextured");
    });
}

/// A decoded tile mesh's [`TilePickMesh`] and decode-time [`Aabb`] (the
/// decode's `bounds`, or the positions' when a route lacks them — exactly what
/// `calculate_bounds` would compute).
fn pick_copy(
    mesh: &mut Mesh,
    bounds: Option<[[f32; 3]; 2]>,
    pick: Option<&TileFeaturePick>,
) -> (TilePickMesh, Option<Aabb>) {
    use bevy::mesh::{Indices, VertexAttributeValues as Vav};
    let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(Vav::Float32x3(p)) => p.clone(),
        _ => Vec::new(),
    };
    // The GPU index rewrite (`index_writes`) writes 4-byte elements. Every
    // decode route already emits U32 (`content::mesh_from_buffers`); widen
    // anything else so that holds by construction.
    let indices: Option<Arc<[u32]>> = match mesh.indices() {
        Some(Indices::U32(v)) => Some(v.as_slice().into()),
        Some(Indices::U16(v)) => {
            let wide: Vec<u32> = v.iter().map(|&i| u32::from(i)).collect();
            mesh.insert_indices(Indices::U32(wide.clone()));
            Some(wide.into())
        }
        None => None,
    };
    let aabb = bounds
        .or_else(|| prepare::bounds_of(&positions))
        .map(|[lo, hi]| Aabb::from_min_max(lo.into(), hi.into()));
    let features = pick.map(|p| Arc::clone(&p.feature_of_triangle));
    (TilePickMesh::new(positions, indices, features), aabb)
}

/// Spawn one tile's cached content under a tile-root entity, at `visibility`
/// (children inherit it). Used both by the fresh-decode path — `Hidden`, so a
/// host reacting to `Added<TileGeometry>` lands its changes before the geometry
/// is drawn — and by the hidden-tile respawn path, which re-runs it from the
/// cache alone: no fetch, no decode, no `Assets` insert.
///
/// Every re-spawn is a brand-new entity, so every `Added<…>` host adapter
/// (`TileOwner` → domain groups, `TileGeometry` → materials/clipping,
/// `TileFeaturePick` → tint/outline) re-fires exactly as on first spawn. Nothing
/// may cache an `Entity` per tile: the set's `slots` is the only authority.
fn spawn_tile_entities(
    commands: &mut Commands,
    #[cfg(feature = "points")] point_material: &PointTileMaterial,
    set: &ActiveTileset,
    tile: usize,
    transform: Transform,
    cache: &[CachedItem],
    visibility: Visibility,
) -> Entity {
    let tile_root = commands
        .spawn((
            Tiles3dTile {
                set_id: set.id,
                tile,
            },
            transform,
            visibility,
            ChildOf(set.root_entity),
            Name::new(format!("Tiles3dTile({} #{tile})", set.label)),
        ))
        .id();
    let anchor_group = set
        .owner_id
        .as_deref()
        .map(|id| TileOwner { id: id.to_string() });
    // Goes on EVERY content entity, owned or not, so a host can post-process
    // tile geometry per tileset (custom materials, clipping, styling). Unlike
    // `TileOwner` this is unconditional — world-layer sets have no owner but
    // are exactly the ones a host most wants to treat specially.
    let content_tag = TileGeometry { set_id: set.id };
    for item in cache {
        let child = match item {
            CachedItem::Mesh {
                mesh,
                material,
                transform,
                pick,
                aabb,
                pick_mesh,
                owner_ix: _,
            } => {
                // `NoAutoAabb` + the decode-time `Aabb`: `calculate_bounds`
                // skips tile entities at the archetype level, so a respawn or a
                // `RENDER_WORLD` mesh with no CPU positions never needs it.
                let mut e = commands.spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    *transform,
                    ChildOf(tile_root),
                    content_tag,
                    pick_mesh.clone(),
                    NoAutoAabb,
                ));
                if let Some(aabb) = aabb {
                    e.insert(*aabb);
                }
                if let Some(pick) = pick {
                    e.insert(pick.clone());
                }
                e.id()
            }
            #[cfg(feature = "points")]
            CachedItem::Points { cloud, transform } => commands
                .spawn((
                    PointCloud3d(cloud.clone()),
                    PointCloudMaterial3d(point_material.0.clone()),
                    *transform,
                    ChildOf(tile_root),
                    content_tag,
                ))
                .id(),
            #[cfg(feature = "splats")]
            CachedItem::Splat { cloud, transform } => commands
                .spawn((
                    PlanarGaussian3dHandle(cloud.clone()),
                    CloudSettings::default(),
                    *transform,
                    ChildOf(tile_root),
                    content_tag,
                ))
                .id(),
        };
        if let Some(group) = &anchor_group {
            commands.entity(child).insert(group.clone());
        }
    }
    tile_root
}

/// Build a sub-mesh from a subset of `mesh`'s triangles (by triangle ordinal),
/// remapped to a compact vertex range — splits a feature tile into per-section-
/// twin pieces at spawn (feature highlight). Copies POSITION plus whatever of
/// NORMAL/UV0/COLOR the source carries; `MAIN_WORLD | RENDER_WORLD` usage.
/// Public since 0.1.9: the lazy-extraction seam for hosts. Per-feature render
/// styling is a material concern ([`TileFeaturePick`] + the UV1 feature ids),
/// but effects that need REAL per-feature geometry — a selection outline pass,
/// a physics proxy, an export — extract just the wanted triangles on demand
/// (e.g. once per click), which is why the eager per-feature split of ≤0.1.5
/// is gone: this is its surviving, on-demand half.
///
/// It reads the source mesh's MAIN-world data, so the source must come from a
/// set attached with [`Tiles3dAttach::main_world_meshes`] (0.5): a
/// `RENDER_WORLD` tile mesh has none after its first upload, and gets an EMPTY
/// mesh back rather than a panic.
pub fn build_submesh(mesh: &Mesh, tris: &[usize]) -> Mesh {
    use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues as Vav};
    let mut out = Mesh::new(
        PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::default(),
    );
    // `try_*`: an extracted (`RENDER_WORLD`) source errs instead of panicking.
    let attr = |id| mesh.try_attribute_option(id).ok().flatten();
    let Some(positions) = attr(Mesh::ATTRIBUTE_POSITION).and_then(|a| a.as_float3()) else {
        return out;
    };
    let normals = attr(Mesh::ATTRIBUTE_NORMAL).and_then(|a| a.as_float3());
    let uvs = match attr(Mesh::ATTRIBUTE_UV_0) {
        Some(Vav::Float32x2(v)) => Some(v.as_slice()),
        _ => None,
    };
    let colors = match attr(Mesh::ATTRIBUTE_COLOR) {
        Some(Vav::Float32x4(v)) => Some(v.as_slice()),
        _ => None,
    };
    let indices = mesh.try_indices_option().ok().flatten();
    let vertex_of = |t: usize, k: usize| -> Option<usize> {
        match indices {
            Some(Indices::U32(v)) => v.get(t * 3 + k).map(|&i| i as usize),
            Some(Indices::U16(v)) => v.get(t * 3 + k).map(|&i| i as usize),
            None => Some(t * 3 + k),
        }
    };
    let mut remap: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    let mut out_pos: Vec<[f32; 3]> = Vec::new();
    let mut out_nrm: Vec<[f32; 3]> = Vec::new();
    let mut out_uv: Vec<[f32; 2]> = Vec::new();
    let mut out_col: Vec<[f32; 4]> = Vec::new();
    let mut out_idx: Vec<u32> = Vec::new();
    for &t in tris {
        for k in 0..3 {
            let Some(v) = vertex_of(t, k).filter(|&v| v < positions.len()) else {
                continue;
            };
            let local = match remap.get(&v) {
                Some(&l) => l,
                None => {
                    let l = out_pos.len() as u32;
                    remap.insert(v, l);
                    out_pos.push(positions[v]);
                    if let Some(n) = normals {
                        out_nrm.push(n[v]);
                    }
                    if let Some(u) = uvs {
                        out_uv.push(u[v]);
                    }
                    if let Some(c) = colors {
                        out_col.push(c[v]);
                    }
                    l
                }
            };
            out_idx.push(local);
        }
    }
    out.insert_attribute(Mesh::ATTRIBUTE_POSITION, out_pos);
    if !out_nrm.is_empty() {
        out.insert_attribute(Mesh::ATTRIBUTE_NORMAL, out_nrm);
    }
    if !out_uv.is_empty() {
        out.insert_attribute(Mesh::ATTRIBUTE_UV_0, out_uv);
    }
    if !out_col.is_empty() {
        out.insert_attribute(Mesh::ATTRIBUTE_COLOR, out_col);
    }
    out.insert_indices(Indices::U32(out_idx));
    out
}

/// Keep the `true`-flagged entries of `v`, preserving order — the index-aligned
/// twin of [`TileTree::retain`] for the per-tile side arrays.
fn gather<T: Clone>(v: &[T], keep: &[bool]) -> Vec<T> {
    v.iter()
        .zip(keep)
        .filter(|&(_, &k)| k)
        .map(|(x, _)| x.clone())
        .collect()
}

/// Reclaim grafted subtrees that have fallen out of view past the grace window,
/// bounding the otherwise monotonically-growing P3DT tree (external tilesets
/// graft in as you fly and were never removed — the 16k→43k-node session creep
/// that slowed every per-frame O(tree) pass). Keeps the base tileset and
/// everything recently touched / still resident / in flight; drops whole stale
/// grafted subtrees and restores each graft-point's `content_uri` so revisiting
/// re-grafts. Renumbers tiles, so it runs occasionally (amortized), never per
/// frame. Returns the number of tiles reclaimed.
fn compact_grafted_subtrees(set: &mut ActiveTileset, frame: u64, grace: u64) -> usize {
    let n = set.tree.len();
    let stale = |i: usize| frame.saturating_sub(set.last_touched[i]) > grace;

    // `keep[i]` defaults true; a prunable grafted subtree flips its nodes false.
    // Because we only ever drop COMPLETE subtrees rooted at a grafted child,
    // `keep` stays ancestor-closed (a kept node's parent is kept) — the
    // invariant `TileTree::retain` relies on.
    let mut keep = vec![true; n];
    let mut reclaimed = 0usize;
    for g in &set.grafts {
        let r = g.child_root;
        // Already inside an outer pruned subtree, or still wanted near-view.
        if !keep[r] || !stale(r) {
            continue;
        }
        // Scan the subtree: prune only if NOTHING in it is resident or in flight
        // (else we'd leak its entity or abort a live fetch). `r` stale ⇒ every
        // descendant is stale too (a touched tile always touches its parent),
        // so the root's staleness check covers the subtree; here we just guard
        // against lingering content.
        let mut subtree = Vec::new();
        let mut stack = vec![r];
        let mut prunable = true;
        while let Some(x) = stack.pop() {
            if matches!(
                set.slots[x],
                TileSlot::Ready { .. } | TileSlot::InFlight { .. }
            ) {
                prunable = false;
                break;
            }
            subtree.push(x);
            stack.extend(set.tree.nodes[x].children.iter().copied());
        }
        if prunable {
            for x in subtree {
                keep[x] = false;
            }
            reclaimed += 1;
        }
    }
    if reclaimed == 0 {
        return 0;
    }

    // Restore content on surviving graft-points whose child was pruned, so a
    // later visit re-fetches + re-grafts the external tileset (OLD indices).
    for g in &set.grafts {
        if keep[g.at] && !keep[g.child_root] {
            set.tree.nodes[g.at].content_uri = Some(g.uri.clone());
        }
    }

    // Gather the parallel per-tile arrays with the same mask, then remap the
    // tree (parent/children) and the graft records to the new indices. A
    // surviving record's `child_root` is kept ⇒ its `at` is kept too
    // (ancestor-closed), so both remap cleanly.
    set.slots = gather(&set.slots, &keep);
    set.caches = gather(&set.caches, &keep);
    set.last_touched = gather(&set.last_touched, &keep);
    set.rtc_centers = gather(&set.rtc_centers, &keep);
    set.history.rendered = gather(&set.history.rendered, &keep);
    set.history.refined = gather(&set.history.refined, &keep);
    set.grafts.retain(|g| keep[g.child_root]);
    let map = set.tree.retain(&keep);
    for g in &mut set.grafts {
        g.at = map[g.at];
        g.child_root = map[g.child_root];
    }
    n - set.tree.len()
}

// ── Per-frame manager ────────────────────────────────────────────────────────

/// One issuable tile request, gathered across every set each frame so the
/// global load pool is granted with cross-set fairness (many-tileset scenes
/// used to starve later sets — see [`sort_load_candidates`]).
struct LoadCandidate {
    /// Index into `Tiles3dSets::sets` THIS frame (stable within one system
    /// run: the GC `retain` happens before collection).
    set_idx: usize,
    /// The set's stable id — the round-robin cursor is keyed on it so
    /// rotation survives sets detaching/reshuffling.
    set_id: u64,
    /// Tile index within the set's tree.
    tile: usize,
    /// [`api::TilePriorityClass`] of the set (default 1).
    class: u8,
    /// First request of a set with zero Ready content — its entry into
    /// visibility (typically its root tile).
    starving_root: bool,
    /// Rank within the set's own `sel.loads` order this frame.
    within: usize,
}

/// Order candidates for issue:
///
/// * (a) **Starving sets first, across every class.** A set with nothing Ready
///   gets its first (root) request before ANY set's refinement, whatever the
///   classes. Class must not be able to gate this: a class-0 world layer
///   (Google P3DT) refines without bound, so keying on class first lets it
///   starve a class-1 twin's root forever — the original many-tileset
///   starvation incident, one class up.
/// * (b) Class ascending — ordering starving roots among themselves (terrain
///   root before twin roots) and, separately, refinements among themselves.
/// * (c) Breadth-first across sets — every set's k-th request before any set's
///   (k+1)-th — rotated by `cursors`, which holds the set id last granted a
///   slot **per class** (missing ⇒ start at the lowest id), so a saturated
///   pool still rotates across sets over successive frames. Per class, not
///   global: a frame whose slots all go to class 0 would otherwise leave the
///   cursor pointing at a class-0 id, and every leftover slot thereafter would
///   land on the same lowest-id class-1 set.
/// * (d) Within one set, selection order is preserved.
fn sort_load_candidates(cands: &mut [LoadCandidate], cursors: &std::collections::HashMap<u8, u64>) {
    cands.sort_by_key(|c| {
        let cursor = cursors.get(&c.class).copied().unwrap_or(u64::MAX);
        (
            !c.starving_root,
            c.class,
            c.within,
            // Rotation: ids past this class's cursor first (ascending), then wrap.
            c.set_id <= cursor,
            c.set_id,
        )
    });
}

/// `drive_tiles3d`'s tuple of read-only resources (it is at bevy's 16-param
/// cap with `points`).
type DriveHooks<'w> = (
    Res<'w, TilePrepareHook>,
    Res<'w, TileTextureHook>,
    Res<'w, Tiles3dLoadPolicy>,
    Option<Res<'w, Time<Real>>>,
);

/// Run the selection pass per tileset, apply the render cut as visibility,
/// schedule loads by priority (recomputed every frame, out-of-cut requests
/// aborted), and evict stale residents.
#[allow(clippy::too_many_arguments)]
fn drive_tiles3d(
    config: Res<Tiles3dConfig>,
    channel: Res<Tiles3dChannel>,
    origin: Res<EcefOrigin>,
    mut sets: ResMut<Tiles3dSets>,
    mut credits: ResMut<TilesetCredits>,
    camera: Query<(Entity, &Camera, &GlobalTransform, &Projection, &Frustum), With<Tiles3dCamera>>,
    transforms: Query<&GlobalTransform>,
    mut vis_q: Query<&mut Visibility, With<Tiles3dTile>>,
    mut tile_transforms: Query<&mut Transform, With<Tiles3dTile>>,
    mut redraw: MessageWriter<RequestRedraw>,
    mut commands: Commands,
    // Last logged state of the load halt (hard stop / host brake) — log
    // transitions, not every frame.
    mut halt_logged: Local<bool>,
    // Host-supplied per-set tuning, both looked up on the set's ANCHOR entity:
    // streaming priority class and SSE relaxation. One query, not two — bevy
    // caps a system at 16 params and the `points` feature adds one.
    anchor_tuning: Query<(
        Option<&api::TilePriorityClass>,
        Option<&api::TileSseMultiplier>,
    )>,
    // Shared material for respawned POINTS tiles (the fresh-decode path reads
    // the same resource in `receive_tiles3d`).
    #[cfg(feature = "points")] point_material: Res<PointTileMaterial>,
    // Round-robin cursors, one per priority class: id of the set that class
    // last granted a load slot to. Persists across frames so fairness holds
    // under a saturated pool, and is keyed by set id (not position) so it
    // stays sane when sets detach.
    mut rr_cursors: Local<std::collections::HashMap<u8, u64>>,
    // Host off-thread prepare hook, and the texture hook a failed decode
    // releases its host tokens through. Cloned out of the Res BEFORE
    // `fetch::spawn_io` — the task must not capture the Res. With them the
    // load policy and the real clock the fly-past filter measures motion by.
    // One tuple param: this system is at bevy's 16-param cap with `points`.
    hooks: DriveHooks<'_>,
) {
    let (prepare_hook, texture_hook) = (hooks.0.0.clone(), hooks.1.0.clone());
    let policy = *hooks.2;
    // A ratio that cannot skip (at most 1, or NaN) runs exactly as off.
    let skip_levels = policy.skip_levels.filter(|l| l.min_ratio > 1.0);
    // Fly-past filter: on with a positive, finite dwell and a real clock.
    let min_dwell_s = policy
        .min_dwell_s
        .map(f64::from)
        .filter(|d| d.is_finite() && *d > 0.0);
    let clock = hooks.3.as_ref().map(|t| (t.elapsed(), t.delta()));
    let mut withheld_any = false;
    let Tiles3dSets {
        sets,
        frame,
        next_generation,
        resident_bytes: resident_cache,
        resident_cpu: cpu_cache,
        resident_feature: feature_cache,
        ..
    } = &mut *sets;
    *frame += 1;

    // GC: a set whose root entity died — or whose anchor died (ECEF roots
    // are NOT parented under their anchor, so the hierarchy can't cascade
    // for them) — is torn down here; its in-flight requests abort and late
    // results drop harmlessly. (`pending_anchors` / `failed_anchors` keep
    // dead Entity ids — harmless: entity generations never repeat, and the
    // per-id cost is 8 bytes.)
    sets.retain(|set| {
        let root_alive = transforms.contains(set.root_entity);
        let anchor_alive = set.anchor.is_none_or(|a| transforms.contains(a));
        if root_alive && anchor_alive {
            return true;
        }
        info!("tiles3d: {}: anchor gone — dropping tileset", set.label);
        abort_in_flight(set);
        if root_alive && let Ok(mut e) = commands.get_entity(set.root_entity) {
            e.despawn();
        }
        false
    });
    // `resident_cache` (what `resident_content_bytes()` returns) is written on
    // EVERY exit path below: 0 here, a direct re-sum on the camera-less return,
    // and the slot pass minus this frame's evictions on the normal path. So is
    // its CPU twin `cpu_cache`.
    if sets.is_empty() {
        *resident_cache = 0;
        *cpu_cache = 0;
        *feature_cache = 0;
        if *credits != TilesetCredits::default() {
            *credits = TilesetCredits::default();
        }
        return;
    }
    let Ok((cam_entity, cam, cam_gt, proj, frustum)) = camera.single() else {
        // Rare (no streaming camera yet), so the O(slots) sum is fine here.
        (*resident_cache, *cpu_cache, *feature_cache) = ready_bytes(sets);
        return;
    };

    let fov_y = match proj {
        Projection::Perspective(p) => p.fov as f64,
        _ => std::f64::consts::FRAC_PI_4,
    };
    // PHYSICAL pixels, not logical: the tile geometry rasterises at the
    // framebuffer resolution, so SSE must too. On a high-DPI/retina display
    // logical = physical / devicePixelRatio, so a logical-pixel k underestimated
    // the error by ~2× and selected one LOD too coarse — the "blurry zoomed out"
    // finding. `sse_threshold_px` is now in physical pixels (texel ≈ device pixel).
    let viewport_h = cam
        .physical_viewport_size()
        .map(|v| v.y as f64)
        .unwrap_or(1080.0);
    let k_px = viewport_h / (2.0 * (fov_y * 0.5).tan()).max(1e-6);
    let cam_pos_world = cam_gt.translation().as_dvec3();
    let cam_forward_world = Vec3::from(cam_gt.forward()).as_dvec3();

    // Memory-pressure valve: sum resident decoded bytes across ALL sets once
    // per traversal (re-summed, never incrementally tracked — zero drift), and
    // inflate every set's SSE threshold by the overshoot so the wanted cut
    // coarsens and eviction can actually reclaim. The host's external
    // pressure (its global memory ledger) folds into the same product.
    // Quality degradation beats "memory access out of bounds"
    // (see Tiles3dConfig::memory_budget_bytes).
    let (mut resident_bytes, mut cpu_bytes, mut feature_total): (u64, u64, u64) = (0, 0, 0);
    let mut in_flight_total: usize = 0;
    for slot in sets.iter().flat_map(|s| s.slots.iter()) {
        match slot {
            TileSlot::Ready {
                bytes,
                cpu_bytes: c,
                feature_bytes: f,
                ..
            } => {
                resident_bytes += *bytes;
                cpu_bytes += *c;
                feature_total += *f;
            }
            TileSlot::InFlight { .. } => in_flight_total += 1,
            _ => {}
        }
    }
    // The evictions below subtract from it, so it ends the frame exact.
    *resident_cache = resident_bytes;
    *cpu_cache = cpu_bytes;
    *feature_cache = feature_total;
    let pressure = (memory_pressure_factor(resident_bytes, config.memory_budget_bytes)
        * f64::from(config.external_pressure.max(1.0)))
    .min(8.0);
    if pressure > 1.0 {
        debug!(
            "tiles3d: memory pressure {:.2} ({} MB resident / {} MB budget, external {:.2}) — \
             SSE threshold inflated",
            pressure,
            resident_bytes / 1_048_576,
            config.memory_budget_bytes / 1_048_576,
            config.external_pressure,
        );
    }
    // The load-slot pool is GLOBAL (0.2.0): per-set caps multiplied by the
    // set count and let a many-tileset scene spike the decode working set.
    let mut load_slots = config.max_concurrent_loads.saturating_sub(in_flight_total);
    // Hard stop: past 1.5× budget the SSE valve has demonstrably not held the
    // line (a many-tileset coarse cut has a byte floor) — stop STARTING loads
    // until eviction brings residency back down. The host brake latches the
    // same lever.
    let hard_stopped = config.memory_budget_bytes > 0
        && resident_bytes > config.memory_budget_bytes.saturating_mul(3) / 2;
    let halt_loads = hard_stopped || config.halt_new_loads;
    if halt_loads != *halt_logged {
        *halt_logged = halt_loads;
        if halt_loads {
            warn!(
                "tiles3d: NEW TILE LOADS HALTED ({} MB resident / {} MB budget, host brake: {}) \
                 — rendering the resident cut until eviction reclaims",
                resident_bytes / 1_048_576,
                config.memory_budget_bytes / 1_048_576,
                config.halt_new_loads,
            );
        } else {
            info!("tiles3d: tile loads resumed");
        }
    }

    let mut any_in_flight = false;
    // A wanted tile is spawned-but-not-yet-shown (or still awaiting its respawn
    // budget) somewhere, so the next frame has work to do even if nothing streams.
    let mut pending_respawns = false;
    let mut google_visible = false;
    let mut ground_covering = false;
    let mut compacted_this_frame = false;
    // Issuable requests across ALL sets — collected per set below, issued
    // after the loop under the global pool (cross-set fairness).
    let mut candidates: Vec<LoadCandidate> = Vec::new();
    // Hidden-tile respawn budget, GLOBAL across sets like `max_concurrent_loads`
    // — per set it multiplied by tileset count (tens of sets in a large scene).
    // ponytail: earlier sets in iteration order drain it first; that only delays
    // a later set's refill (its hold keeps the coverage), so the round-robin
    // machinery below is not worth spending on it until a scene actually starves.
    let mut respawns_left = config.max_respawns_per_frame;
    for (set_idx, set) in sets.iter_mut().enumerate() {
        // Reclaim stale grafted subtrees once the tree has grown well past the
        // last pass — bounds the monotonic P3DT graft creep so the per-frame
        // O(tree) bookkeeping below stops getting slower the longer you fly.
        // Renumbers tiles, so it's amortized (≥50% growth) and capped to one
        // set per frame to avoid a multi-set spike. Runs BEFORE selection so
        // everything downstream sees the compacted indices.
        if !compacted_this_frame
            && set.tree.len() >= config.tree_compact_min
            && set.tree.len() >= set.compact_high_water.saturating_mul(3) / 2
        {
            let reclaimed = compact_grafted_subtrees(set, *frame, config.grace_frames);
            set.compact_high_water = set.tree.len();
            compacted_this_frame = true;
            if reclaimed > 0 {
                info!(
                    "tiles3d: {}: compacted tree — reclaimed {reclaimed} stale tile(s) \
                     ({} remain)",
                    set.label,
                    set.tree.len()
                );
            }
        }

        // The set's frame. Anchored: world_from_set = anchor chain ×
        // correction (the root entity's GlobalTransform — last frame's
        // propagation, fine for streaming decisions); selection runs in
        // set-local coordinates so SSE is exact under rigid/uniform anchor
        // transforms. ECEF: world_from_set = the ENU frame at the
        // project origin, recomputed from absolutes in f64 — one view, true
        // world positions (the one-view atmosphere model).
        // `planet_radius`: Some(R) for ECEF/globe sets enables horizon culling
        // (the set frame is centred on the planet, so the camera and every
        // tile volume are already in globe coordinates); None for set-local
        // tilesets (no globe to occlude behind).
        let (world_from_set, set_scale, planet_radius) = match &mut set.frame {
            SetFrame::Anchored => {
                let m = transforms
                    .get(set.root_entity)
                    .map(|gt| gt.to_matrix().as_dmat4())
                    .unwrap_or(DMat4::IDENTITY);
                let scale = traversal::max_scale(&m).max(1e-12);
                (m, scale, None)
            }
            SetFrame::Ecef { built } => {
                let Some(o) = origin.world_from_ecef else {
                    // No ENU datum yet — hold the set entirely.
                    continue;
                };
                if *built != Some(o) {
                    // ORIGIN REBASE (basemap's model, exact-recompute form):
                    // re-place every resident tile from absolutes in f64.
                    *built = Some(o);
                    // Despawned-but-cached tiles need nothing here: their
                    // transform is recomposed from the current origin when they
                    // respawn (`tile_spawn_transform`).
                    for (i, slot) in set.slots.iter_mut().enumerate() {
                        let TileSlot::Ready {
                            entity: Some(entity),
                            ..
                        } = *slot
                        else {
                            continue;
                        };
                        if let Ok(mut t) = tile_transforms.get_mut(entity) {
                            let m = compose_ecef_tile_matrix(
                                o,
                                set.tree.nodes[i].world_from_content,
                                set.rtc_centers[i],
                            );
                            *t = Transform::from_matrix(m.as_mat4());
                        }
                    }
                }
                (o, 1.0, Some(WGS84_EQUATORIAL_RADIUS_M))
            }
        };
        let set_from_world = world_from_set.inverse();
        let cam_pos = set_from_world.transform_point3(cam_pos_world);
        let cam_forward = set_from_world
            .transform_vector3(cam_forward_world)
            .normalize_or(DVec3::NEG_Z);
        // Camera height above the origin ground plane (globe sets only). World
        // +Y is ENU up, and the world↔set transform is rigid (distance-
        // preserving), so `cam_pos_world.y` is a valid metres floor for the
        // set-frame tile distances in the traversal. NOTE: use the world Y, NOT
        // `cam_pos.length() - equatorial_radius` — that sphere approximation is
        // off by up to ~21 km away from the equator, which would wreck the floor.
        let cam_height_m = if planet_radius.is_some() {
            cam_pos_world.y.max(0.0)
        } else {
            0.0
        };
        // The distance falloff is a globe/horizon guard: it bounds the P3DT
        // graft+stream storm toward the horizon on an ECEF set. A local-frame
        // tileset is a BOUNDED model with no horizon hemisphere to stream, and
        // `cam_height_m == 0` there makes the falloff measure RAW camera
        // distance — so it coarsens the ENTIRE model the moment you pull back
        // (the "local terrain stays blurry until I'm much closer than I expect"
        // finding). Natural 1/dist SSE already coarsens the far edge on its own;
        // disable the extra relaxation for local sets, keep it for ECEF/globe.
        let detail_falloff_m = if planet_radius.is_some() {
            config.detail_falloff_m
        } else {
            0.0
        };
        // Per-class SSE relaxation (0.2.4): read once per set per frame off the
        // anchor, the same entity that carries `TilePriorityClass`. Absent, or
        // nonsense (≤0 / NaN), means 1.0.
        let sse_mult = set
            .anchor
            .and_then(|a| anchor_tuning.get(a).ok())
            .and_then(|(_, mult)| mult)
            .map(|m| f64::from(m.0))
            .filter(|m| m.is_finite() && *m > 0.0)
            .unwrap_or(1.0);
        let params = SelectParams {
            cam_pos,
            cam_forward,
            k_px,
            // Per-set override (dense single-asset preview) wins; else the
            // app-global config default (globe basemap). The memory-pressure
            // factor and the anchor's `TileSseMultiplier` scale EITHER — over
            // budget, or on a ground-context set, everything coarsens.
            sse_threshold_px: set.sse_threshold_px.unwrap_or(config.sse_threshold_px)
                * pressure
                * sse_mult,
            detail_falloff_m,
            cam_height_m,
        };

        // Content readiness as the traversal sees it.
        let tiles_content: Vec<TileContent> = set
            .slots
            .iter()
            .zip(&set.tree.nodes)
            .map(|(slot, node)| {
                if node.content_uri.is_none() {
                    TileContent::None
                } else {
                    match slot {
                        TileSlot::Ready { .. } => TileContent::Ready,
                        TileSlot::Failed => TileContent::Failed,
                        TileSlot::NotLoaded | TileSlot::InFlight { .. } => TileContent::Pending,
                    }
                }
            })
            .collect();

        let tree = &set.tree;
        let culled = |i: usize| {
            let (center, radius) = tree.nodes[i].volume.bounding_sphere();
            // Frustum test in world space: local volume → world. Inflate the test
            // sphere 25% so tiles whose extent sits just past the edge don't pop
            // out (and stop loading) as the view rotates. `intersect_far = false`
            // like the basemap: distant tiles coarsen via SSE; clipping the rest.
            //
            // NO horizon/limb cull: it removed tiles that were genuinely on
            // screen — you could see ground PAST the limb that it had culled,
            // which broke the whole view — and the distance falloff (bounds far
            // refinement) + compaction (reclaims stale grafts) cover its old job.
            // Removed 2026-06-14; see git history for `beyond_horizon`.
            let world_center = world_from_set.transform_point3(center);
            let sphere = Sphere {
                center: Vec3A::from(world_center.as_vec3()),
                radius: (radius * set_scale * 1.25) as f32,
            };
            !frustum.intersects_sphere(&sphere, false)
        };

        let in_flight: Vec<bool> = match skip_levels {
            Some(_) => set
                .slots
                .iter()
                .map(|s| matches!(s, TileSlot::InFlight { .. }))
                .collect(),
            None => Vec::new(),
        };
        let skip = skip_levels
            .as_ref()
            .map(|levels| traversal::SkipCtx::new(levels, &in_flight));
        let sel = traversal::select_with(tree, &tiles_content, &set.history, &culled, params, skip);

        let mut want_visible = vec![false; tree.len()];
        for &t in &sel.render {
            want_visible[t] = true;
        }
        let fly_rate = match (min_dwell_s, clock) {
            (Some(_), Some((now, delta))) => set
                .motion
                .update(cam_entity, now, cam_pos, cam_forward)
                // A frame whose real time did not advance judges nothing.
                .filter(|_| !delta.is_zero()),
            _ => None,
        };
        // Eviction clock: everything the pass wanted stays fresh. With the
        // skip rule and new loads halted, a tile waiting hidden under a
        // rendered REPLACE tile for a swap that cannot complete is let go of:
        // the tile above keeps painting, and the grace window reclaims the wait.
        let let_go = if halt_loads && skip_levels.is_some() {
            halt_let_go(tree, &want_visible, &set.slots)
        } else {
            Vec::new()
        };
        for (i, &touched) in sel.touched.iter().enumerate() {
            if touched && !let_go.get(i).copied().unwrap_or(false) {
                set.last_touched[i] = *frame;
            }
        }

        // Apply the render cut. A selected tile shows; an unselected one gives
        // up its ENTITIES entirely (0.2.4) while keeping its decoded assets in
        // `caches[i]`, so ~5k hidden mesh entities stop paying per-frame ECS tax
        // and a re-entry costs a spawn instead of a download.
        //
        // Three things make a REPLACE refinement show EXACTLY ONE rung per frame
        // — never a hole, never coarse over fine (the coarsen direction keeps its
        // one-frame coarse-over-fine overlap on purpose; see `covered_by_coarser`):
        //
        // * respawns are issued BEFORE any despawn, in this same system, so both
        //   land at the same command flush — spawn → show → despawn inside one
        //   frame, never across two;
        // * an out-of-cut tile that is currently covering for a wanted tile with
        //   no entity yet is HELD: kept spawned and visible until that tile
        //   confirms. `refinement_hold` is what picks those, and it is
        //   deliberately narrow — ancestors and descendants of the starved tile,
        //   not the whole set;
        // * while such a hold is PAINTING this tile's footprint, the tile waits
        //   (`covered_by_coarser`) instead of drawing on top of it — and when no
        //   hold is painting it, it shows the frame it is wanted instead of
        //   waiting. One predicate decides both.
        // An ECEF set has no placement at all until the host publishes an
        // `EcefOrigin` (`tile_spawn_transform` → `None`). Such a set can't
        // respawn, so it must not despawn either — it keeps what it has, and
        // deliberately does NOT report a pending respawn, which would pin the
        // host's reactive loop at full frame rate on a parked camera for as long
        // as the origin stays missing.
        let respawnable =
            !matches!(set.frame, SetFrame::Ecef { .. }) || origin.world_from_ecef.is_some();
        let (hold, starved) = refinement_hold(tree, &want_visible, &set.slots);
        let starved = starved && respawnable;
        // Which held tiles are actually PAINTING right now. A held tile that was
        // never shown (decoded straight into an out-of-cut slot) covers nothing,
        // and a spawned tile that is not held leaves this frame — neither can be
        // waited behind. A tile that is itself in the cut is excluded: it draws
        // on its own merit, so a `Refine::Add` parent never gates its own
        // children here. Reading `Visibility` per tile is cheap now — after the
        // despawn only ~cut-many tiles have an entity at all.
        let covering: Vec<bool> = (0..tree.len())
            .map(|i| {
                hold[i]
                    && !want_visible[i]
                    && matches!(set.slots[i],
                        TileSlot::Ready { entity: Some(e), .. }
                            if vis_q.get(e).is_ok_and(|v| *v == Visibility::Visible))
            })
            .collect();
        // The atomicity predicate. A painting, held ANCESTOR covers this tile's
        // whole footprint (its bounding volume contains the child's), so a wanted
        // tile that has one waits — hidden — until the last of its starved
        // siblings arrives and the hold lifts. That is what makes a refinement
        // swap flip every sibling at once instead of trickling fine tiles on top
        // of the coarse they replace. With NO painting ancestor, nothing is on
        // screen here at all and waiting a frame IS the hole — that is cut entry
        // from cache, where the footprint's whole ancestor chain is despawned, so
        // the tile draws the frame it is wanted.
        //
        // Ancestors only, deliberately: a held DESCENDANT is the coarsen
        // direction, where the incoming parent overlapping its outgoing children
        // for one frame is the accepted deviation (coarse over fine beats a gap).
        let covered_by_coarser = |i: usize| {
            let mut up = tree.nodes[i].parent;
            while let Some(a) = up {
                if covering[a] {
                    return true;
                }
                up = tree.nodes[a].parent;
            }
            false
        };
        let mut hide: Vec<usize> = Vec::new();
        for (i, &want) in want_visible.iter().enumerate() {
            let TileSlot::Ready { entity, .. } = set.slots[i] else {
                continue;
            };
            match (want, entity) {
                (true, Some(e)) => {
                    // Its coverage is still painting: wait for the siblings
                    // instead of drawing fine on top of the coarse. `starved` is
                    // necessarily true whenever this fires (a hold implies one),
                    // so the reactive loop keeps ticking until the swap lands.
                    if covered_by_coarser(i) {
                        continue;
                    }
                    // Visible from this frame on: the write is immediate, so a
                    // tile flipped here is on screen for the same frame the
                    // despawns below take effect.
                    if let Ok(mut vis) = vis_q.get_mut(e)
                        && *vis != Visibility::Visible
                    {
                        *vis = Visibility::Visible;
                    }
                }
                (true, None) => {
                    // Re-entry: respawn from the cache against the CURRENT
                    // origin (never the one captured at first spawn).
                    if respawns_left == 0 {
                        continue;
                    }
                    let Some(transform) = tile_spawn_transform(set, i, origin.world_from_ecef)
                    else {
                        continue;
                    };
                    respawns_left -= 1;
                    // Same predicate as the show arm, for the same reason: land
                    // hidden behind live coverage (and join the swap when it
                    // lifts), land VISIBLE when there is none — a hidden frame
                    // with nothing covering it is a hole.
                    let visibility = if covered_by_coarser(i) {
                        Visibility::Hidden
                    } else {
                        Visibility::Visible
                    };
                    let e = spawn_tile_entities(
                        &mut commands,
                        #[cfg(feature = "points")]
                        &point_material,
                        set,
                        i,
                        transform,
                        &set.caches[i],
                        visibility,
                    );
                    if let TileSlot::Ready { entity, .. } = &mut set.slots[i] {
                        *entity = Some(e);
                    }
                }
                // Held tiles keep BOTH their entity and their visibility: they
                // are the coverage a starved tile has not provided yet.
                (false, Some(_)) if respawnable && !hold[i] => hide.push(i),
                (false, _) => {}
            }
        }
        for i in hide {
            // Slot stays Ready — the assets (and the ledger bytes) are
            // deliberately still resident; only eviction reclaims them.
            if let TileSlot::Ready { entity, .. } = &mut set.slots[i]
                && let Some(e) = entity.take()
            {
                commands.entity(e).despawn();
            }
        }
        if starved {
            // Keep the reactive loop ticking until the pending respawns have
            // shown, or a settled camera would leave them hidden.
            pending_respawns = true;
        }

        // First painted cut: strip the anchor's placeholder cube geometry
        // (same contract as `bind_spawned_scenes` for whole-file scenes —
        // remove `Mesh3d`, keep the entity as the transform anchor).
        if !set.placeholder_cleared && !sel.render.is_empty() && set.owner_id.is_some() {
            if let Some(anchor) = set.anchor
                && let Ok(mut e) = commands.get_entity(anchor)
            {
                e.remove::<Mesh3d>();
            }
            set.placeholder_cleared = true;
        }

        // Scheduler. Cancel first: an in-flight tile that fell out of this
        // frame's wanted loads aborts its network transfer and frees its
        // slot now; a landed stale payload is dropped by the
        // InFlight/generation guard in `receive_tiles3d`.
        let mut wanted = vec![false; tree.len()];
        for req in &sel.loads {
            wanted[req.tile] = true;
        }
        // The ONE per-set slot pass after selection: abort, and gather what the
        // scheduler and eviction below need (nothing between here and the
        // eviction changes a slot's Ready/InFlight state).
        let mut has_ready = false;
        let mut resident: Vec<(usize, u64)> = Vec::new();
        for (i, slot) in set.slots.iter_mut().enumerate() {
            match slot {
                TileSlot::InFlight { generation } if !wanted[i] => {
                    fetch::trigger_abort(*generation);
                    *slot = TileSlot::NotLoaded;
                }
                TileSlot::InFlight { .. } => any_in_flight = true,
                TileSlot::Ready { .. } => {
                    has_ready = true;
                    resident.push((i, set.last_touched[i]));
                }
                TileSlot::NotLoaded | TileSlot::Failed => {}
            }
        }
        // Budget guardrail: the cap counts billable session-opening
        // (root) requests. A set holding a live session keeps streaming —
        // its tile requests are unmetered by Google — so the hard stop only
        // applies when the cap is spent AND there is no session to ride.
        let budget_exhausted = match &set.source {
            TilesetSource::Live(live) => {
                let exhausted = live.budget().exhausted() && !live.has_session();
                if exhausted && !set.budget_warned {
                    warn!(
                        "tiles3d: {}: daily root-request cap reached ({}) with \
                         no live session — P3DT streaming halted until tomorrow \
                         (org admins set the cap on the layer entry)",
                        set.label,
                        live.budget().cap(),
                    );
                    set.budget_warned = true;
                }
                exhausted
            }
            _ => false,
        };

        // Collect this set's issuable requests for the cross-set scheduler
        // after the loop — nothing is issued per set any more, so the first
        // sets in iteration order can no longer starve the rest of the pool.
        // `load_slots == 0` (pool fully in flight) skips collection outright:
        // nothing above this point depends on it, and the abort pass, budget
        // warn and halt logging all still ran.
        if load_slots > 0 && !budget_exhausted && !halt_loads {
            let class = set
                .anchor
                .and_then(|a| anchor_tuning.get(a).ok())
                .and_then(|(class, _)| class)
                .copied()
                .unwrap_or_default()
                .0;
            // Fly-past filter: what it may hold back this frame.
            let fly = fly_rate.zip(min_dwell_s).map(|((vel, spin), min_s)| {
                let exempt =
                    fly_past_exempt(tree, &want_visible, &sel.touched, &set.slots, &sel.loads);
                (vel, spin, min_s, exempt)
            });
            let mut within = 0usize;
            for req in &sel.loads {
                if !matches!(set.slots[req.tile], TileSlot::NotLoaded) {
                    continue; // already in flight, ready, or failed
                }
                if tree.nodes[req.tile].content_uri.is_none() {
                    continue;
                }
                if let Some((vel, spin, min_s, exempt)) = &fly
                    && !exempt[req.tile]
                {
                    let (center, radius) = tree.nodes[req.tile].volume.bounding_sphere();
                    let dwell =
                        traversal::screen_dwell_s(cam_pos, *vel, *spin, center, radius, fov_y);
                    if dwell < *min_s {
                        withheld_any = true;
                        continue;
                    }
                }
                candidates.push(LoadCandidate {
                    set_idx,
                    set_id: set.id,
                    tile: req.tile,
                    class,
                    starving_root: !has_ready && within == 0,
                    within,
                });
                within += 1;
            }
        }

        // Eviction: out-of-cut residents past the grace window, then the
        // oldest extras over the hard budget (memory wins over reuse).
        //
        // `!hold[i]`: eviction is the one despawn path that would otherwise
        // ignore the refinement hold, and it drops the CACHE too — evicting a
        // held tile opens the hole the hold exists to prevent and pays a
        // re-download to close it. Both arms are gated: the grace arm because a
        // long starved motion can outlast `grace_frames`, the overflow arm
        // because it consults no clock at all.
        let now = *frame;
        let evictable = |i: usize| !want_visible[i] && !hold[i];
        let expired = |seen: u64| now.saturating_sub(seen) > config.grace_frames;
        let mut evict: Vec<usize> = resident
            .iter()
            .filter(|&&(i, seen)| evictable(i) && expired(seen))
            .map(|&(i, _)| i)
            .collect();
        if resident.len() - evict.len() > config.max_resident_tiles {
            // Everything evictable the grace arm did not take: the same
            // predicate with the clock negated (no O(resident × evict) scan).
            let mut extras: Vec<(usize, u64)> = resident
                .iter()
                .filter(|&&(i, seen)| evictable(i) && !expired(seen))
                .copied()
                .collect();
            extras.sort_by_key(|(_, seen)| *seen);
            let over = resident.len() - evict.len() - config.max_resident_tiles;
            evict.extend(extras.iter().take(over).map(|(i, _)| *i));
        }
        for i in evict {
            if let TileSlot::Ready {
                entity,
                bytes,
                cpu_bytes,
                feature_bytes,
            } = set.slots[i]
            {
                if let Some(e) = entity {
                    commands.entity(e).despawn();
                }
                // Dropping the cache drops the asset handles — THIS is what
                // reclaims the memory a hidden tile deliberately kept.
                set.caches[i] = Vec::new();
                set.slots[i] = TileSlot::NotLoaded;
                *resident_cache = resident_cache.saturating_sub(bytes);
                *cpu_cache = cpu_cache.saturating_sub(cpu_bytes);
                *feature_cache = feature_cache.saturating_sub(feature_bytes);
            }
        }

        if !sel.render.is_empty() {
            let (mut dmin, mut dmax) = (u32::MAX, 0);
            for &t in &sel.render {
                dmin = dmin.min(tree.nodes[t].depth);
                dmax = dmax.max(tree.nodes[t].depth);
            }
            let cut = (sel.render.len(), dmin, dmax);
            if set.last_cut != Some(cut) {
                if set.last_cut.is_none() {
                    info!("tiles3d: {}: first cut visible", set.label);
                }
                set.last_cut = Some(cut);
                // DEBUG, not INFO: a moving camera changes the cut most frames,
                // and on wasm every INFO event is a console write plus a
                // performance mark/measure. `bevy_3d_tiles=debug` brings it back.
                debug!(
                    "tiles3d: {}: cut {} tile(s) at depth {dmin}..{dmax} (covered={})",
                    set.label, cut.0, sel.covered,
                );
            }
        }
        set.history.absorb(&sel, tree.len());
        google_visible |= set.is_live() && !sel.render.is_empty();
        ground_covering |= matches!(set.frame, SetFrame::Ecef { .. }) && !sel.render.is_empty();
    }

    // Issue across ALL sets under the GLOBAL concurrency pool (`load_slots`),
    // in cross-set fairness order — see `sort_load_candidates`. Halt/budget
    // gating and the empty-pool skip already happened at collection time
    // (`candidates` is empty in either case, so this is a no-op then).
    sort_load_candidates(&mut candidates, &rr_cursors);
    for c in candidates {
        if load_slots == 0 {
            break;
        }
        let set = &mut sets[c.set_idx];
        if !matches!(set.slots[c.tile], TileSlot::NotLoaded) {
            continue; // defensive: collection guarantees this today
        }
        let Some(uri) = set.tree.nodes[c.tile].content_uri.clone() else {
            continue;
        };
        let generation = *next_generation;
        *next_generation += 1;
        set.slots[c.tile] = TileSlot::InFlight { generation };
        load_slots -= 1;
        // Advance ONLY this class's cursor — see `sort_load_candidates` (c).
        rr_cursors.insert(c.class, c.set_id);
        any_in_flight = true;
        let abort = fetch::register_abort(generation);
        let source = set.source.clone();
        let headers = set.request_headers.clone();
        let tx = channel.tx.clone();
        let set_id = set.id;
        let georeferenced = matches!(set.frame, SetFrame::Ecef { .. });
        let flat_normals = set.flat_normals;
        let hook = prepare_hook.clone();
        let texture_hook = texture_hook.clone();
        fetch::spawn_io(async move {
            // Fetch + decode entirely inside the task (wasm: every IO step
            // awaits a JS future and yields; decode is small-tile CPU).
            // External tilesets are detected by CONTENT, not URI — P3DT
            // serves subtree JSON and GLBs from the same extensionless
            // /files/<id> namespace.
            let result = match source
                .read_entry_cached_with(&uri, Some(&abort), headers.as_ref())
                .await
            {
                Ok(bytes) if looks_like_external_tileset(&bytes) => schema::parse_tileset(&bytes)
                    .map(|ts| TileOutput::Subtree(Box::new(ts)))
                    .map_err(|e| format!("parse external tileset: {e}")),
                Ok(bytes) => content::decode_tile_hooked(
                    &bytes,
                    georeferenced,
                    hook.as_ref(),
                    texture_hook.as_ref(),
                )
                .await
                .map(|mut tile| {
                    if flat_normals {
                        content::flatten_computed_normals(&mut tile.items);
                    }
                    TileOutput::Content(Box::new(tile))
                })
                .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            fetch::unregister_abort(generation);
            // Receiver gone (plugin torn down) is fine — drop silently.
            let _ = tx.send(Tiles3dMsg::TileContent {
                set_id,
                generation,
                result,
            });
        });
    }

    // Attribution side-band (Google ToS): aggregated tile copyrights + the
    // Google-logo flag, consumed by the basemap overlay system. Change-gated
    // to avoid resource churn.
    let mut lines: BTreeSet<&String> = BTreeSet::new();
    for set in sets.iter() {
        lines.extend(&set.copyrights);
    }
    let want = TilesetCredits {
        lines: lines.into_iter().cloned().collect(),
        google_visible,
        ground_covering,
    };
    if *credits != want {
        *credits = want;
    }

    // Keep the reactive loop awake while content streams (or while a respawn
    // still has to be shown) — without this the idle 200 ms tick would crawl
    // through the decode queue (the same lesson as the host asset loader's
    // keep-awake while loading).
    // A load the fly-past filter held back starts on a later frame, once the
    // camera slows down: keep that frame coming (the measured rate falls to
    // zero within one window after the camera stops, so this cannot spin).
    if any_in_flight || pending_respawns || withheld_any {
        redraw.write(RequestRedraw);
    }
}

/// Give feature primitives their [`HiddenTileFeatures`] mask: on a set change,
/// EVERY resident feature primitive (spawned or despawned-but-cached, so a
/// respawn never needs work); otherwise only the ones decoded this frame, in
/// their spawn frame. A primitive whose mask actually changed updates its
/// [`TilePickMesh`] (shared by every entity of it) and queues one index-only
/// GPU write (`index_writes`). No queries, so no B0001 surface.
fn apply_feature_visibility(
    hidden: Res<HiddenTileFeatures>,
    mut sets: ResMut<Tiles3dSets>,
    mut queue: ResMut<TileIndexQueue>,
) {
    let changed = hidden.is_changed();
    if !changed && sets.fresh.is_empty() {
        return;
    }
    let Tiles3dSets {
        sets,
        owners,
        fresh,
        ..
    } = &mut *sets;
    owners.sync(&hidden.0, changed);
    let mut refresh = |mesh: AssetId<Mesh>, pick: &TilePickMesh, owner_ix: &[u32], main_world| {
        let Some(gpu) = pick.set_hidden(owners.mask(owner_ix)) else {
            return;
        };
        // Only a main-world mesh can re-upload pristine data over a cut.
        let cut = !pick
            .pristine_indices()
            .is_some_and(|p| Arc::ptr_eq(p, &gpu));
        queue.0.push((mesh, gpu, main_world && cut));
    };
    if changed {
        // Every resident item is covered here, this frame's fresh ones included.
        fresh.clear();
        for set in sets.iter() {
            for item in set.caches.iter().flatten() {
                if let CachedItem::Mesh {
                    mesh,
                    pick_mesh,
                    owner_ix: Some(owner_ix),
                    ..
                } = item
                {
                    refresh(mesh.id(), pick_mesh, owner_ix, set.main_world_meshes);
                }
            }
        }
    } else {
        for f in fresh.drain(..) {
            refresh(f.mesh, &f.pick_mesh, &f.owner_ix, f.main_world);
        }
    }
}

/// Show/remove the Google logo overlay while Photorealistic 3D Tiles render
/// (Map Tiles API attribution policy: the logo must be visible whenever
/// Google content is; bottom-left, clear of the data attributions at
/// bottom-right). Only touches the DOM on a state change.
fn update_google_logo(credits: Res<TilesetCredits>, mut last: Local<Option<bool>>) {
    let want = credits.google_visible;
    if *last == Some(want) {
        return;
    }
    *last = Some(want);
    set_google_logo_dom(want);
}

/// Create/remove the `#tt-google-logo` overlay div (the official Google
/// wordmark served from gstatic, on a subtle backing chip for contrast per
/// the brand guidance).
#[cfg(target_arch = "wasm32")]
fn set_google_logo_dom(show: bool) {
    const ID: &str = "tt-google-logo";
    const LOGO_URL: &str =
        "https://www.gstatic.com/images/branding/googlelogo/svg/googlelogo_clr_74x24px.svg";
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    if show {
        if doc.get_element_by_id(ID).is_some() {
            return;
        }
        let Some(body) = doc.body() else { return };
        if let Ok(el) = doc.create_element("div") {
            el.set_id(ID);
            let _ = el.set_attribute(
                "style",
                "position:fixed;left:6px;bottom:4px;z-index:30;\
                 background:rgba(255,255,255,0.85);padding:2px 7px;border-radius:4px;\
                 pointer-events:none;user-select:none;line-height:0;",
            );
            el.set_inner_html(&format!(
                "<img src=\"{LOGO_URL}\" alt=\"Google\" style=\"height:19px\">"
            ));
            let _ = body.append_child(&el);
        }
    } else if let Some(el) = doc.get_element_by_id(ID) {
        el.remove();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn set_google_logo_dom(_show: bool) {}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::tasks::block_on;

    /// Pins `tile_rtc_to_content_frame` (prepare crate, bevy-free) to the real
    /// `YUP_TO_ZUP`: rtc composes innermost — `… × YUP_TO_ZUP × T(rtc)` — so a
    /// tile-frame b3dm `RTC_CENTER` must round-trip through the rotation.
    #[test]
    fn b3dm_tile_rtc_rotation_is_yup_to_zup_inverse() {
        let c = DVec3::new(4_350_777.09, 778_467.08, 4_582_990.75); // real swisstopo RTC_CENTER
        let stored = DVec3::from_array(prepare::tile_rtc_to_content_frame(c.to_array()));
        assert_eq!(traversal::YUP_TO_ZUP.transform_point3(stored), c);
    }

    /// The host-override contract (see [`Tiles3dConfig`] + [`Tiles3dPlugin`]
    /// docs): a config inserted before the plugin survives `add_plugins`, because
    /// `build` registers it with `init_resource` (never overwrites). The TurboTwin
    /// wasm host depends on this to lower its load budget; locking it here stops a
    /// refactor to `insert_resource` from silently reverting every host to the
    /// defaults.
    /// The memory-pressure valve's transfer function: identity under budget
    /// (and when disabled), overshoot ratio above it, clamped at ×8.
    #[test]
    fn memory_pressure_factor_curve() {
        assert_eq!(memory_pressure_factor(500, 0), 1.0, "0 budget = disabled");
        assert_eq!(memory_pressure_factor(400, 400), 1.0, "at budget");
        assert_eq!(memory_pressure_factor(100, 400), 1.0, "under budget");
        assert_eq!(memory_pressure_factor(800, 400), 2.0, "2x overshoot");
        assert_eq!(memory_pressure_factor(400_000, 400), 8.0, "clamped at 8x");
    }

    #[test]
    fn host_inserted_config_wins() {
        let mut app = App::new();
        app.insert_resource(Tiles3dConfig {
            sse_threshold_px: 24.0,
            max_concurrent_loads: 4,
            ..Default::default()
        });
        app.add_plugins(Tiles3dPlugin);
        let cfg = app.world().resource::<Tiles3dConfig>();
        assert_eq!(cfg.sse_threshold_px, 24.0, "host sse_threshold_px kept");
        assert_eq!(
            cfg.max_concurrent_loads, 4,
            "host max_concurrent_loads kept"
        );
    }

    /// `build_submesh` (feature highlight) extracts a triangle subset into a
    /// compact mesh, copying the attributes the source has and remapping
    /// indices.
    #[test]
    fn build_submesh_extracts_triangle_subset() {
        use bevy::mesh::{Indices, PrimitiveTopology};
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        // A quad: 4 verts, 2 triangles [0,1,2] and [0,2,3].
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0, 0.0, 0.0, 1.0]; 4]);
        mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));

        // Keep only triangle 1 (verts 0,2,3) → 3 verts, 1 triangle, remapped.
        let sub = build_submesh(&mesh, &[1]);
        let pos = sub
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        assert_eq!(pos, &[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]);
        assert!(
            sub.attribute(Mesh::ATTRIBUTE_COLOR).is_some(),
            "color carried through"
        );
        let Some(Indices::U32(idx)) = sub.indices() else {
            panic!("u32 indices")
        };
        assert_eq!(idx, &[0, 1, 2]);
    }

    #[test]
    fn archive_spec_detection_ignores_query_strings() {
        assert!(is_archive_spec("assets/fixtures/tiles3d-demo.3tz"));
        assert!(is_archive_spec(
            "https://x.blob.core.windows.net/a/demo.3tz?se=2026&sig=abc"
        ));
        assert!(is_archive_spec("https://x/a/demo.3tz#frag"));
        assert!(!is_archive_spec(
            "assets/fixtures/tiles3d-demo/tileset.json"
        ));
        assert!(!is_archive_spec("https://x/a/tileset.json?sas=1"));
    }

    #[test]
    fn external_tileset_detection_is_content_based() {
        let tileset = br#"{"asset":{"version":"1.1"},"geometricError":1e100,
            "root":{"boundingVolume":{"box":[0,0,0,1,0,0,0,1,0,0,0,1]},"geometricError":0}}"#;
        assert!(looks_like_external_tileset(tileset));
        assert!(looks_like_external_tileset(
            b"  \n{\"geometricError\": 1, \"root\": {}}"
        ));
        // GLB magic → content, regardless of any JSON-chunk strings.
        assert!(!looks_like_external_tileset(b"glTF\x02\x00\x00\x00..."));
        // Bare glTF JSON (no geometricError) → content.
        assert!(!looks_like_external_tileset(
            br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"meshes":[]}"#
        ));
    }

    #[test]
    fn uri_dir_prefix_for_subtree_rebasing() {
        assert_eq!(uri_dir_prefix("sub/tileset.json"), Some("sub/".to_string()));
        assert_eq!(
            uri_dir_prefix("a/b/c.json?session=x"),
            Some("a/b/".to_string())
        );
        assert_eq!(uri_dir_prefix("tileset.json"), None);
        // Absolute-path subtrees (P3DT) yield their directory; the rebase
        // loop skips absolute CONTENT uris anyway.
        assert_eq!(
            uri_dir_prefix("/v1/3dtiles/datasets/x/files/a.json"),
            Some("/v1/3dtiles/datasets/x/files/".to_string())
        );
    }

    /// The committed fixture round-trips through the full native stack:
    /// exploded read → schema parse → tree build → GLB decode, and the
    /// packed `.3tz` twin through the ranged reader. Regenerate with
    /// `cargo run --example gen_tiles3d_fixture` if this fails after
    /// intentional fixture changes.
    #[test]
    fn committed_fixture_parses_and_decodes() {
        let source =
            TilesetSource::Exploded(ExplodedBase::Dir("assets/fixtures/tiles3d-demo".into()));
        let bytes = block_on(source.read_entry("tileset.json")).expect("fixture tileset.json");
        let tileset = schema::parse_tileset(&bytes).expect("parse");
        assert!(
            !geo::tileset_is_georeferenced(&tileset),
            "fixture is local-metres"
        );
        let tree = TileTree::build(&tileset, ZUP_TO_BEVY, TreeFrame::Local).expect("build");
        assert_eq!(tree.len(), 21, "1 root + 4 children + 16 leaves");
        // Mixed volume kinds present.
        let spheres = tree
            .nodes
            .iter()
            .filter(|n| matches!(n.volume, traversal::WorldVolume::Sphere { .. }))
            .count();
        assert!(
            spheres > 0 && spheres < tree.len(),
            "mixed box/sphere volumes"
        );
        // Every content GLB decodes.
        for node in &tree.nodes {
            let uri = node
                .content_uri
                .as_ref()
                .expect("all fixture tiles carry content");
            let glb = block_on(source.read_entry(uri)).expect("fixture glb");
            let items = content::decode_glb(&glb).expect("decode");
            assert!(!items.is_empty(), "{uri} has geometry");
        }
    }

    #[test]
    fn committed_fixture_3tz_roundtrips() {
        let ar = block_on(Archive3tz::open(ByteSource::File(
            "assets/fixtures/tiles3d-demo.3tz".into(),
        )))
        .expect("open fixture 3tz");
        assert_eq!(ar.index().len(), 22, "tileset.json + 21 GLBs");
        let bytes = block_on(ar.read_entry("tileset.json")).expect("tileset.json");
        let tileset = schema::parse_tileset(&bytes).expect("parse");
        let tree = TileTree::build(&tileset, ZUP_TO_BEVY, TreeFrame::Local).expect("build");
        let uri = tree.nodes[5].content_uri.clone().unwrap();
        let glb = block_on(ar.read_entry(&uri)).expect("tile glb via ranged read");
        assert!(content::decode_glb(&glb).is_ok());
    }

    fn cand(set_id: u64, class: u8, starving_root: bool, within: usize) -> LoadCandidate {
        LoadCandidate {
            set_idx: set_id as usize,
            set_id,
            tile: within,
            class,
            starving_root,
            within,
        }
    }

    /// No rotation history — every class starts at its lowest set id.
    fn no_cursors() -> std::collections::HashMap<u8, u64> {
        std::collections::HashMap::new()
    }

    /// (a) A set with zero Ready content gets its first (root) request before
    /// an older, already-visible set's refinements at equal class.
    #[test]
    fn starving_set_root_beats_refinement() {
        let mut c = vec![
            cand(1, 1, false, 0), // old set's refinements
            cand(1, 1, false, 1),
            cand(2, 1, true, 0), // new set's root
        ];
        sort_load_candidates(&mut c, &no_cursors());
        assert_eq!((c[0].set_id, c[0].within), (2, 0), "root request first");
    }

    /// (a) Root-first outranks class: an unbounded class-0 refiner (a Google
    /// P3DT world layer) must NOT be able to starve a class-1 twin's root.
    #[test]
    fn class1_starving_root_beats_class0_refinement() {
        let mut c = vec![
            cand(2, 0, false, 3), // class-0 world layer, refining forever
            cand(2, 0, false, 4),
            cand(1, 1, true, 0), // class-1 twin with nothing Ready yet
        ];
        sort_load_candidates(&mut c, &no_cursors());
        assert_eq!(c[0].set_id, 1, "starving root wins across classes");
    }

    /// (b) Class orders like-for-like: refinement vs refinement, class 0 first.
    /// (Same among starving roots — terrain root before twin roots.)
    #[test]
    fn class_zero_beats_class_one() {
        let mut c = vec![
            cand(1, 1, false, 0), // class-1 refinement
            cand(2, 0, false, 3), // class-0 refinement
        ];
        sort_load_candidates(&mut c, &no_cursors());
        assert_eq!(c[0].set_id, 2, "class 0 refinement first");

        let mut c = vec![cand(1, 1, true, 0), cand(2, 0, true, 0)];
        sort_load_candidates(&mut c, &no_cursors());
        assert_eq!(c[0].set_id, 2, "class 0 root first among starving roots");
    }

    /// (c) Round-robin: under a saturated pool (one grant per frame), the
    /// cursor rotates the grant across equal-class sets over successive calls.
    #[test]
    fn round_robin_rotates_across_equal_class_sets() {
        let fresh = || {
            vec![
                cand(1, 1, false, 0),
                cand(1, 1, false, 1),
                cand(2, 1, false, 0),
                cand(2, 1, false, 1),
                cand(3, 1, false, 0),
                cand(3, 1, false, 1),
            ]
        };
        let mut cursors = no_cursors();
        let mut served = Vec::new();
        for _ in 0..4 {
            let mut c = fresh();
            sort_load_candidates(&mut c, &cursors);
            cursors.insert(c[0].class, c[0].set_id); // pool of 1: only the first is granted
            served.push(c[0].set_id);
        }
        assert_eq!(served, vec![1, 2, 3, 1], "rotation wraps across frames");
    }

    /// (c) Rotation is PER CLASS, and this is what a shared cursor breaks:
    /// alternate a frame whose whole pool goes to class 0 with a frame that
    /// leaves one slot over. One cursor would end each saturated frame keyed
    /// to a class-0 id ABOVE every class-1 id, so every leftover slot sorts
    /// class 1 from scratch and lands on set 1 forever (`[1, 1, 1, 1]`);
    /// per-class cursors keep class 1 rotating across the leftover slots.
    #[test]
    fn round_robin_rotates_per_class() {
        // Class-0 ids sit above the class-1 ids, as a late-attached world
        // layer's would. Refinements only — a starving root would jump ahead.
        let frame = |class0_reqs: usize| {
            let mut c: Vec<LoadCandidate> = (0..class0_reqs)
                .map(|i| cand(100 + i as u64, 0, false, 0))
                .collect();
            c.extend([
                cand(1, 1, false, 0),
                cand(2, 1, false, 0),
                cand(3, 1, false, 0),
            ]);
            c
        };
        let mut cursors = no_cursors();
        let mut leftover_served = Vec::new();
        for _ in 0..4 {
            // Saturated frame: pool of 2, both slots taken by class 0.
            let mut c = frame(2);
            sort_load_candidates(&mut c, &cursors);
            assert!(c[..2].iter().all(|g| g.class == 0), "class 0 saturates");
            for g in c.iter().take(2) {
                cursors.insert(g.class, g.set_id);
            }
            // Leftover frame: class 0 wants one slot, class 1 gets the other.
            let mut c = frame(1);
            sort_load_candidates(&mut c, &cursors);
            for g in c.iter().take(2) {
                cursors.insert(g.class, g.set_id);
            }
            assert_eq!(c[1].class, 1, "the leftover slot is class 1's");
            leftover_served.push(c[1].set_id);
        }
        assert_eq!(
            leftover_served,
            vec![1, 2, 3, 1],
            "class-1 rotation survives class-0 saturation frames"
        );
    }

    /// (c)+(d) Within one frame the order is breadth-first across sets
    /// (every set's k-th request before any set's (k+1)-th), and within one
    /// set the `sel.loads` order is preserved.
    #[test]
    fn within_set_selection_order_preserved() {
        let mut c = vec![
            cand(2, 1, false, 1),
            cand(1, 1, false, 2),
            cand(2, 1, false, 0),
            cand(1, 1, false, 0),
            cand(1, 1, false, 1),
        ];
        sort_load_candidates(&mut c, &no_cursors());
        let order: Vec<(u64, usize)> = c.iter().map(|c| (c.set_id, c.within)).collect();
        assert_eq!(order, vec![(1, 0), (2, 0), (1, 1), (2, 1), (1, 2)]);
        let set1: Vec<usize> = c
            .iter()
            .filter(|c| c.set_id == 1)
            .map(|c| c.within)
            .collect();
        assert_eq!(set1, vec![0, 1, 2], "within-set order intact");
    }

    /// The cursor is keyed by set id, so it stays sane when the set it points
    /// at detaches: rotation continues from the next id past it.
    #[test]
    fn rotation_cursor_survives_set_detach() {
        // Cursor points at set 2, which has since detached.
        let mut c = vec![cand(1, 1, false, 0), cand(3, 1, false, 0)];
        sort_load_candidates(&mut c, &std::collections::HashMap::from([(1u8, 2u64)]));
        assert_eq!(c[0].set_id, 3, "next id past the dead cursor goes first");
        // Cursor past every live id wraps to the lowest.
        let mut c = vec![cand(1, 1, false, 0), cand(3, 1, false, 0)];
        sort_load_candidates(&mut c, &std::collections::HashMap::from([(1u8, 99u64)]));
        assert_eq!(c[0].set_id, 1, "wraps to the lowest live id");
    }

    // ── Hidden-tile despawn / respawn (0.2.4) ────────────────────────────────
    //
    // These drive the real `receive_tiles3d`/`drive_tiles3d` chain over a
    // synthetic all-Ready set, which is the only way to test the swap ORDERING
    // (the invariant that actually bites) rather than the selection math alone.

    /// Per-tile ledger cost of the synthetic sets below.
    const TEST_TILE_BYTES: u64 = 100;

    /// Streaming config for the synthetic sets: a spawn budget big enough that a
    /// whole cut lands in one frame (tests that care about the budget lower it),
    /// and no distance falloff so the SSE assertions stay exact.
    fn test_config() -> Tiles3dConfig {
        Tiles3dConfig {
            max_spawns_per_frame: 64,
            detail_falloff_m: 0.0,
            ..Default::default()
        }
    }

    /// Just enough app to run the streamer's two systems: real `Assets<Mesh>` (so
    /// cached handles are real handles), the `RequestRedraw` message, and the
    /// plugin. No render/window/transform plugins — nothing here draws, and
    /// `GlobalTransform`s are set by hand.
    fn despawn_test_app(config: Tiles3dConfig) -> App {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Image>>()
            .add_message::<RequestRedraw>()
            .insert_resource(config)
            .add_plugins(Tiles3dPlugin);
        // The heavy-renderer stores the host's render plugins normally own
        // (`receive_tiles3d` takes them as `ResMut` under these features). Absent,
        // param validation fails the whole system and every test here panics —
        // which is what made `cargo test --all-features` red in 0.2.4.
        #[cfg(feature = "points")]
        app.init_resource::<Assets<PointCloud>>();
        #[cfg(feature = "splats")]
        app.init_resource::<Assets<PlanarGaussian3d>>();
        app
    }

    /// root(depth 0) → 4 children(depth 1) → 4 leaves each(depth 2), REPLACE,
    /// all content-bearing, spheres around the origin. `ge = [root, child, leaf]`
    /// drives the cut: for a 1080p 45° camera at z = 600, `[100, 6, 0]` refines
    /// the root at any sane threshold and the children only below ~13 px.
    fn synth_tree(ge: [f64; 3]) -> TileTree {
        let node = |parent, depth, geometric_error, center, radius| traversal::TileNode {
            parent,
            children: vec![],
            depth,
            geometric_error,
            refine: schema::Refine::Replace,
            content_uri: Some("t.glb".into()),
            volume: traversal::WorldVolume::Sphere { center, radius },
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        };
        let mut tree = TileTree::default();
        tree.nodes.push(node(None, 0, ge[0], DVec3::ZERO, 100.0));
        let quad = [(-30.0, -30.0), (30.0, -30.0), (-30.0, 30.0), (30.0, 30.0)];
        for (cx, cz) in quad {
            let c = tree.nodes.len();
            tree.nodes
                .push(node(Some(0), 1, ge[1], DVec3::new(cx, 0.0, cz), 25.0));
            tree.nodes[0].children.push(c);
            for (lx, lz) in quad {
                let l = tree.nodes.len();
                let center = DVec3::new(cx + lx * 0.25, 0.0, cz + lz * 0.25);
                tree.nodes.push(node(Some(c), 2, ge[2], center, 8.0));
                tree.nodes[c].children.push(l);
            }
        }
        tree
    }

    fn tiles_at_depth(tree: &TileTree, depth: u32) -> Vec<usize> {
        (0..tree.len())
            .filter(|&i| tree.nodes[i].depth == depth)
            .collect()
    }

    /// Install one synthetic set with every tile already `Ready` but
    /// despawned-but-cached (one cached mesh each), plus the streamer camera.
    /// Returns `(anchor, camera, mesh handles)`.
    fn install_set(
        app: &mut App,
        tree: TileTree,
        frame: SetFrame,
        cam: Vec3,
    ) -> (Entity, Entity, Vec<Handle<Mesh>>) {
        let n = tree.len();
        let world = app.world_mut();
        let anchor = world
            .spawn((Transform::IDENTITY, GlobalTransform::IDENTITY))
            .id();
        let root_entity = world
            .spawn((
                Transform::IDENTITY,
                GlobalTransform::IDENTITY,
                Visibility::default(),
            ))
            .id();
        let camera = world
            .spawn((
                Camera::default(),
                Projection::default(),
                Frustum::default(),
                GlobalTransform::from(Transform::from_translation(cam)),
                Tiles3dCamera,
            ))
            .id();
        let mut meshes = world.resource_mut::<Assets<Mesh>>();
        let handles: Vec<Handle<Mesh>> = (0..n)
            .map(|_| {
                meshes.add(Mesh::new(
                    bevy::mesh::PrimitiveTopology::TriangleList,
                    bevy::asset::RenderAssetUsages::default(),
                ))
            })
            .collect();
        let caches: Vec<Vec<CachedItem>> = handles
            .iter()
            .map(|h| {
                vec![CachedItem::Mesh {
                    mesh: h.clone(),
                    material: Handle::default(),
                    transform: Transform::IDENTITY,
                    pick: None,
                    aabb: None,
                    pick_mesh: TilePickMesh::new(Vec::new(), None, None),
                    owner_ix: None,
                }]
            })
            .collect();
        let mut history = History::default();
        history.resize(n);
        let mut sets = world.resource_mut::<Tiles3dSets>();
        sets.sets.push(ActiveTileset {
            id: 1,
            label: "synth".into(),
            tree,
            source: TilesetSource::Exploded(ExplodedBase::Url("http://x".into())),
            slots: vec![
                TileSlot::Ready {
                    entity: None,
                    bytes: TEST_TILE_BYTES,
                    cpu_bytes: TEST_TILE_BYTES,
                    feature_bytes: 0,
                };
                n
            ],
            caches,
            history,
            last_touched: vec![0; n],
            grafts: Vec::new(),
            compact_high_water: n,
            root_entity,
            anchor: Some(anchor),
            owner_id: None,
            sse_threshold_px: None,
            main_world_meshes: false,
            flat_normals: false,
            request_headers: None,
            placeholder_cleared: true,
            last_cut: None,
            frame,
            rtc_centers: vec![None; n],
            copyrights: BTreeSet::new(),
            budget_warned: false,
            motion: CameraMotion::default(),
        });
        (anchor, camera, handles)
    }

    /// Tiles of set 0 that are actually on screen: entity spawned AND visible.
    fn visible_tiles(app: &App) -> Vec<usize> {
        let world = app.world();
        world.resource::<Tiles3dSets>().sets[0]
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| {
                matches!(slot, TileSlot::Ready { entity: Some(e), .. }
                    if world.get::<Visibility>(*e) == Some(&Visibility::Visible))
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn move_camera(app: &mut App, camera: Entity, pos: Vec3) {
        *app.world_mut().get_mut::<GlobalTransform>(camera).unwrap() =
            GlobalTransform::from(Transform::from_translation(pos));
    }

    /// Pan the set out of view (and back). There are no render plugins here, so
    /// the camera's `Frustum` is inert — `default()`'s zero half-spaces intersect
    /// everything — and a pan has to be written by hand: one half-space that
    /// rejects everything near the origin. Slot 0 because `intersects_sphere(_,
    /// false)` only tests the first five.
    fn look_away(app: &mut App, camera: Entity, away: bool) {
        let mut frustum = Frustum::default();
        if away {
            frustum.half_spaces[0] = bevy::shape::HalfSpace::new(Vec4::new(0.0, 0.0, 1.0, -1.0e9));
        }
        *app.world_mut().get_mut::<Frustum>(camera).unwrap() = frustum;
    }

    /// (a) A tile that leaves the cut gives up its ENTITIES but keeps its assets:
    /// the slot stays `Ready`, the cached mesh is still in `Assets<Mesh>`, and the
    /// memory ledger is byte-for-byte unchanged — the memory IS still resident,
    /// deliberately.
    #[test]
    fn hidden_tile_despawns_entities_but_keeps_assets() {
        let mut app = despawn_test_app(test_config());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, handles) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );

        // Close in: the cut is the leaf level (spawn hidden, then show).
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), leaves, "leaf cut on screen");
        // Read once a Drive has run: the ledger is cached by Drive (0.5).
        let resident = ledger(&app);
        assert_eq!(resident, 21 * TEST_TILE_BYTES, "every tile counted");

        // Pull back: the root alone covers the view, so every leaf is hidden.
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 60_000.0));
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), vec![0], "root cut on screen");

        let sets = app.world().resource::<Tiles3dSets>();
        for &l in &leaves {
            assert!(
                matches!(
                    sets.sets[0].slots[l],
                    TileSlot::Ready {
                        entity: None,
                        bytes: TEST_TILE_BYTES,
                        ..
                    }
                ),
                "leaf {l} despawned but still Ready"
            );
            assert_eq!(sets.sets[0].caches[l].len(), 1, "leaf {l} kept its cache");
        }
        assert_eq!(
            sets.resident_content_bytes(),
            resident,
            "ledger unchanged by despawn"
        );
        let meshes = app.world().resource::<Assets<Mesh>>();
        assert!(
            handles.iter().all(|h| meshes.get(h).is_some()),
            "every cached mesh is still in Assets<Mesh>"
        );
    }

    /// (b) A REPLACE **refinement** swap shows EXACTLY ONE rung per frame: either
    /// the coarse parent, or the WHOLE finer cut. Never neither (a hole), and
    /// never both — a parent's geometry sits slightly off the surface its children
    /// draw, so any overlap reads as z-shimmer for as long as it lasts. Driven at
    /// one respawn per frame so the children trickle in over many frames, which is
    /// the fast-orbit case the hold and the deferred show exist for.
    #[test]
    fn replace_swap_shows_exactly_one_rung() {
        let mut app = despawn_test_app(Tiles3dConfig {
            max_respawns_per_frame: 1,
            ..test_config()
        });
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        // Settled far away first: the root alone is the cut.
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 60_000.0),
        );
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), vec![0], "root cut first");

        // Zoom in: the cut becomes the 16 leaves, one respawn per frame.
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 600.0));
        let mut swapped = false;
        for f in 0..40 {
            app.update();
            let vis = visible_tiles(&app);
            let parent_up = vis.contains(&0);
            let children_up = leaves.iter().all(|l| vis.contains(l));
            let any_child_up = leaves.iter().any(|l| vis.contains(l));
            assert!(
                !(parent_up && any_child_up),
                "frame {f}: coarse parent co-rendering with arrived children ({vis:?})"
            );
            assert!(
                parent_up || children_up,
                "frame {f}: neither the parent nor the full child cut is visible ({vis:?})"
            );
            swapped |= children_up;
        }
        assert!(swapped, "the swap completed inside 40 frames");
    }

    /// (b2) The COARSENING direction, which an ancestors-only hold would miss:
    /// zooming out makes the parent the cut and its children the out-of-cut tiles,
    /// so the CHILDREN are what has to hold until the parent's respawn is on
    /// screen. Weaker on purpose — NO HOLE is the invariant here, and the incoming
    /// parent overlapping its outgoing children for one frame is the accepted
    /// deviation: coarse draws over fine, which beats a gap. (b) is the strict
    /// exactly-one-rung direction.
    #[test]
    fn coarsening_swap_never_shows_a_hole() {
        let mut app = despawn_test_app(Tiles3dConfig {
            max_respawns_per_frame: 1,
            ..test_config()
        });
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        // `install_set` starts every tile despawned-but-cached, so the FIRST cut
        // is a respawn burst too — settle it at one per frame before measuring.
        for _ in 0..40 {
            app.update();
        }
        assert_eq!(visible_tiles(&app), leaves, "leaf cut first");

        // Pull back: the root alone becomes the cut, and it has no entity.
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 60_000.0));
        let mut swapped = false;
        for f in 0..10 {
            app.update();
            let vis = visible_tiles(&app);
            let parent_up = vis.contains(&0);
            let children_up = leaves.iter().all(|l| vis.contains(l));
            assert!(
                parent_up || children_up,
                "frame {f}: neither the parent nor the full child cut is visible ({vis:?})"
            );
            swapped |= parent_up && !children_up;
        }
        assert!(swapped, "the coarsening swap completed");
    }

    /// (b2b) Cut ENTRY from cache with NOTHING to hold: a footprint that panned
    /// out of view has its whole ancestor chain despawned, so no coarse rung is on
    /// screen to cover the re-entry and `refinement_hold` has nothing to pick.
    /// The respawn must therefore PAINT on the frame it is wanted — landing hidden
    /// for the next frame's show pass is a hole (~90 ms of nothing at the frame
    /// rates this feature exists for).
    #[test]
    fn cut_entry_from_cache_paints_the_same_frame() {
        let mut app = despawn_test_app(test_config());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), leaves, "leaf cut on screen");

        // Pan away: the cut empties, so the whole set — ancestors included —
        // gives up its entities and keeps only its caches.
        look_away(&mut app, cam, true);
        app.update();
        assert!(visible_tiles(&app).is_empty(), "nothing on screen off-view");
        assert!(
            app.world().resource::<Tiles3dSets>().sets[0]
                .slots
                .iter()
                .all(|s| matches!(s, TileSlot::Ready { entity: None, .. })),
            "the whole set is despawned-but-cached — no rung left to hold"
        );

        // Pan back: ONE frame, and the cut is painting.
        look_away(&mut app, cam, false);
        app.update();
        assert_eq!(
            visible_tiles(&app),
            leaves,
            "re-entry paints the frame it is wanted"
        );
    }

    /// (b3) The hold is NARROW: only the starved tile's own ancestors and
    /// descendants, never the rest of the set. A set-wide hold kept every
    /// out-of-cut tile spawned AND visible for as long as the camera moved,
    /// which is the whole cost this feature exists to remove.
    #[test]
    fn the_hold_covers_only_the_starved_tile_s_line() {
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let starved = *tiles_at_depth(&tree, 2).first().unwrap(); // leaf under child 1
        let parent = tree.nodes[starved].parent.unwrap();
        let mut slots = vec![
            TileSlot::Ready {
                entity: Some(Entity::from_raw_u32(1).unwrap()),
                bytes: TEST_TILE_BYTES,
                cpu_bytes: TEST_TILE_BYTES,
                feature_bytes: 0,
            };
            tree.len()
        ];
        slots[starved] = TileSlot::Ready {
            entity: None,
            bytes: TEST_TILE_BYTES,
            cpu_bytes: TEST_TILE_BYTES,
            feature_bytes: 0,
        };
        let mut want = vec![false; tree.len()];
        want[starved] = true;

        let (hold, is_starved) = refinement_hold(&tree, &want, &slots);
        assert!(is_starved);
        assert!(hold[0], "the root ancestor holds");
        assert!(hold[parent], "the immediate parent holds");
        assert!(!hold[starved], "the starved tile itself is not 'held'");
        // A sibling subtree is unrelated screen area — it must be free to go.
        let other = tiles_at_depth(&tree, 1)
            .into_iter()
            .find(|&c| c != parent)
            .unwrap();
        assert!(!hold[other], "an unrelated child does NOT hold");
        for &l in &tree.nodes[other].children {
            assert!(!hold[l], "an unrelated leaf does NOT hold");
        }

        // Starve the ROOT instead: now every descendant is the coverage.
        let mut slots = vec![
            TileSlot::Ready {
                entity: Some(Entity::from_raw_u32(1).unwrap()),
                bytes: TEST_TILE_BYTES,
                cpu_bytes: TEST_TILE_BYTES,
                feature_bytes: 0,
            };
            tree.len()
        ];
        slots[0] = TileSlot::Ready {
            entity: None,
            bytes: TEST_TILE_BYTES,
            cpu_bytes: TEST_TILE_BYTES,
            feature_bytes: 0,
        };
        let mut want = vec![false; tree.len()];
        want[0] = true;
        let (hold, _) = refinement_hold(&tree, &want, &slots);
        assert!(
            (1..tree.len()).all(|i| hold[i]),
            "a starved root holds its whole subtree"
        );
    }

    /// (c) A tile hidden across an ECEF origin rebase respawns against the
    /// CURRENT origin, not the one it was first spawned at.
    #[test]
    fn respawn_places_against_the_current_ecef_origin() {
        let mut app = despawn_test_app(test_config());
        let o1 = DMat4::from_translation(DVec3::new(1000.0, 0.0, 0.0));
        let o2 = DMat4::from_translation(DVec3::new(0.0, 0.0, -2000.0));
        app.insert_resource(EcefOrigin {
            world_from_ecef: Some(o1),
        });
        // Children carry no geometric error, so the cut stops at depth 1 and the
        // root is the hidden tile under test.
        let tree = synth_tree([100.0, 0.0, 0.0]);
        let children = tiles_at_depth(&tree, 1);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Ecef { built: None },
            Vec3::new(1000.0, 0.0, 600.0),
        );
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), children, "child cut at origin 1");
        assert!(
            matches!(
                app.world().resource::<Tiles3dSets>().sets[0].slots[0],
                TileSlot::Ready { entity: None, .. }
            ),
            "root is despawned-but-cached"
        );

        // Rebase the origin AND pull back so the root becomes the cut.
        app.insert_resource(EcefOrigin {
            world_from_ecef: Some(o2),
        });
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 58_000.0));
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), vec![0], "root cut after the rebase");
        let TileSlot::Ready {
            entity: Some(root), ..
        } = app.world().resource::<Tiles3dSets>().sets[0].slots[0]
        else {
            panic!("root respawned");
        };
        let t = app.world().get::<Transform>(root).unwrap();
        assert!(
            t.translation
                .abs_diff_eq(Vec3::new(0.0, 0.0, -2000.0), 1e-3),
            "respawned at the CURRENT origin, got {:?}",
            t.translation
        );
    }

    /// (d) `TileSseMultiplier` is the "ground tilesets don't need twin-grade
    /// density" knob: the same tree and camera that refine to the leaf level at
    /// 1.0 stop one level coarser at 2.0.
    #[test]
    fn sse_multiplier_coarsens_the_cut() {
        let cut = |mult: Option<f32>| -> Vec<usize> {
            let mut app = despawn_test_app(test_config());
            let (anchor, _, _) = install_set(
                &mut app,
                synth_tree([100.0, 6.0, 0.0]),
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            if let Some(m) = mult {
                app.world_mut()
                    .entity_mut(anchor)
                    .insert(TileSseMultiplier(m));
            }
            app.update();
            app.update();
            visible_tiles(&app)
        };
        let tree = synth_tree([100.0, 6.0, 0.0]);
        assert_eq!(cut(None), tiles_at_depth(&tree, 2), "absent → leaf cut");
        assert_eq!(cut(Some(1.0)), tiles_at_depth(&tree, 2), "1.0 == absent");
        assert_eq!(
            cut(Some(2.0)),
            tiles_at_depth(&tree, 1),
            "2.0 → the coarser child cut"
        );
    }

    /// (e) A tile inside the eviction grace window is despawned-but-CACHED: its
    /// slot stays `Ready`, it is never re-requested, and coming back into view
    /// costs a spawn — the decode counter never moves.
    #[test]
    fn grace_tile_keeps_its_cache_and_never_re_decodes() {
        let mut app = despawn_test_app(test_config());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), leaves, "leaf cut on screen");

        // Out of the cut, well inside `grace_frames`.
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 60_000.0));
        app.update();
        app.update();
        {
            let sets = app.world().resource::<Tiles3dSets>();
            for &l in &leaves {
                assert!(
                    matches!(sets.sets[0].slots[l], TileSlot::Ready { entity: None, .. }),
                    "grace tile {l} kept its Ready slot"
                );
                assert_eq!(sets.sets[0].caches[l].len(), 1, "tile {l} kept its cache");
            }
        }

        // Back in: respawn only — no fetch was issued, nothing decoded.
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 600.0));
        app.update();
        app.update();
        assert_eq!(visible_tiles(&app), leaves, "leaf cut back on screen");
        let sets = app.world().resource::<Tiles3dSets>();
        assert!(
            !sets.sets[0]
                .slots
                .iter()
                .any(|s| matches!(s, TileSlot::InFlight { .. } | TileSlot::NotLoaded)),
            "re-entry re-requested nothing"
        );
        assert_eq!(
            app.world().resource::<Tiles3dDecodeStats>().tiles,
            0,
            "no tile was decoded — re-entry is a spawn, not a decode"
        );
    }

    /// Land a decoded tile on `tile` of set 0 the way a finished fetch+decode
    /// task does: the slot goes in flight under a fresh generation and the
    /// payload rides the real channel into `receive_tiles3d`.
    fn land_tile(app: &mut App, tile: usize, items: Vec<DecodedItem>) {
        let world = app.world_mut();
        let generation = 1_000_000 + tile as u64;
        world.resource_mut::<Tiles3dSets>().sets[0].slots[tile] = TileSlot::InFlight { generation };
        let tx = world.resource::<Tiles3dChannel>().tx.clone();
        tx.send(Tiles3dMsg::TileContent {
            set_id: 1,
            generation,
            result: Ok(TileOutput::Content(Box::new(decoded(items)))),
        })
        .unwrap();
    }

    fn decoded(items: Vec<DecodedItem>) -> DecodedTile {
        DecodedTile {
            items,
            content_bytes: 0,
            rtc_center: None,
            copyright: None,
            stage_ms: [0.0; 4],
        }
    }

    /// One untextured-or-textured triangle primitive with `material`.
    fn plain_prim(material: content::DecodedMaterial) -> DecodedItem {
        // Irrefutable with neither `points` nor `splats` (one variant).
        #[allow(irrefutable_let_patterns)]
        let DecodedItem::Mesh(mut p) = feature_prim(&Arc::default()) else {
            unreachable!()
        };
        p.features = None;
        p.material = material;
        DecodedItem::Mesh(p)
    }

    /// Ready bytes summed over every slot — what the ledger must equal.
    fn slot_sum(app: &App) -> u64 {
        app.world()
            .resource::<Tiles3dSets>()
            .sets
            .iter()
            .flat_map(|s| s.slots.iter())
            .map(|slot| match slot {
                TileSlot::Ready { bytes, .. } => *bytes,
                _ => 0,
            })
            .sum()
    }

    fn ledger(app: &App) -> u64 {
        app.world()
            .resource::<Tiles3dSets>()
            .resident_content_bytes()
    }

    /// The decode counters behind the host's material-sharing decision: mesh
    /// primitives, the textured share, and the distinct untextured factor sets
    /// each tile needed (summed per tile — two tiles with the same factors are
    /// two keys, one per tile).
    #[test]
    fn decode_stats_count_primitives_and_material_keys() {
        use content::DecodedMaterial;
        let rough = || DecodedMaterial {
            roughness: 0.5,
            ..Default::default()
        };
        let textured = || DecodedMaterial {
            base_color_image: Some(Image::default()),
            ..Default::default()
        };
        let mut stats = Tiles3dDecodeStats::default();
        stats.record(&decoded(vec![
            plain_prim(DecodedMaterial::default()),
            plain_prim(DecodedMaterial::default()),
            plain_prim(rough()),
            plain_prim(textured()),
        ]));
        stats.record(&decoded(vec![plain_prim(DecodedMaterial::default())]));
        assert_eq!(stats.tiles, 2);
        assert_eq!(stats.primitives, 5);
        assert_eq!(stats.textured_primitives, 1);
        assert_eq!(
            stats.material_keys, 3,
            "{{default, rough}} in the first tile + {{default}} in the second"
        );
    }

    /// The material handle of every mesh item cached for `tile` of set 0.
    fn cached_materials(app: &App, tile: usize) -> Vec<Handle<StandardMaterial>> {
        app.world().resource::<Tiles3dSets>().sets[0].caches[tile]
            .iter()
            .filter_map(|c| match c {
                CachedItem::Mesh { material, .. } => Some(material.clone()),
                #[allow(unreachable_patterns)]
                _ => None,
            })
            .collect()
    }

    /// Untextured primitives with equal PBR factors share ONE material, within a
    /// tile and across tiles: their draws share a bind group, and a landing tile
    /// mints no material. A different factor is a different material; a
    /// textured primitive keeps its own (its texture is unique to the tile).
    #[test]
    fn untextured_primitives_share_one_material() {
        use content::DecodedMaterial;
        let mut app = despawn_test_app(test_config());
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        let rough = || DecodedMaterial {
            roughness: 0.5,
            ..Default::default()
        };
        let textured = || DecodedMaterial {
            base_color_image: Some(Image::default()),
            ..Default::default()
        };
        let before = app.world().resource::<Assets<StandardMaterial>>().len();
        land_tile(
            &mut app,
            0,
            vec![
                plain_prim(DecodedMaterial::default()),
                plain_prim(DecodedMaterial::default()),
                plain_prim(rough()),
                plain_prim(textured()),
                plain_prim(textured()),
            ],
        );
        land_tile(&mut app, 1, vec![plain_prim(DecodedMaterial::default())]);
        app.update();

        let (a, b) = (cached_materials(&app, 0), cached_materials(&app, 1));
        assert_eq!(a[0], a[1], "equal factors in one tile share a material");
        assert_eq!(a[0], b[0], "equal factors across tiles share a material");
        assert_ne!(a[0], a[2], "a different roughness is a different material");
        assert_ne!(a[3], a[4], "textured primitives keep one material each");
        assert!(a[3] != a[0] && a[4] != a[0]);
        assert_eq!(
            app.world().resource::<Assets<StandardMaterial>>().len() - before,
            4,
            "default + rough + two textured, for six primitives"
        );
    }

    /// Materials that differ in exactly one factor never share, and the
    /// material a primitive gets is exactly `material_for` of its key (plus its
    /// texture), so the key and the material cannot drift apart.
    #[test]
    fn distinct_factor_sets_get_distinct_materials() {
        use content::DecodedMaterial;
        let table = || {
            vec![
                DecodedMaterial::default(),
                DecodedMaterial {
                    base_color: [0.5, 1.0, 1.0, 1.0],
                    ..Default::default()
                },
                DecodedMaterial {
                    base_color: [1.0, 1.0, 1.0, 0.5],
                    ..Default::default()
                },
                DecodedMaterial {
                    metallic: 1.0,
                    ..Default::default()
                },
                DecodedMaterial {
                    roughness: 0.25,
                    ..Default::default()
                },
                DecodedMaterial {
                    unlit: true,
                    ..Default::default()
                },
                DecodedMaterial {
                    double_sided: true,
                    ..Default::default()
                },
                DecodedMaterial {
                    alpha_mode: content::TileAlphaMode::Mask(0.5),
                    ..Default::default()
                },
                DecodedMaterial {
                    alpha_mode: content::TileAlphaMode::Mask(0.25),
                    ..Default::default()
                },
                DecodedMaterial {
                    alpha_mode: content::TileAlphaMode::Blend,
                    base_color: [1.0, 1.0, 1.0, 0.5],
                    ..Default::default()
                },
                DecodedMaterial {
                    base_color_image: Some(Image::default()),
                    roughness: 0.25,
                    ..Default::default()
                },
            ]
        };
        let mut app = despawn_test_app(test_config());
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        land_tile(&mut app, 0, table().into_iter().map(plain_prim).collect());
        app.update();

        let handles = cached_materials(&app, 0);
        let materials = app.world().resource::<Assets<StandardMaterial>>();
        for (i, (h, decoded)) in handles.iter().zip(table()).enumerate() {
            assert!(
                handles[..i].iter().all(|other| other != h),
                "factor set {i} shares a material with an earlier, different one"
            );
            let got = materials.get(h).expect("material inserted");
            let want = StandardMaterial {
                base_color_texture: got.base_color_texture.clone(),
                ..material_for(MaterialKey::of(&decoded))
            };
            assert_eq!(got.base_color_texture.is_some(), i == 10);
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "factor set {i}");
        }
    }

    /// Two primitives drawing ONE host-decoded texture (`TileImage::Host`),
    /// decoded through the real extracted route.
    fn host_textured_items(token: u64, width: u32, height: u32) -> Vec<DecodedItem> {
        use prepare::{
            ExtractedMaterial, ExtractedMeshes, ExtractedPrimitive, ExtractedTexture, PreparedTile,
            TextureWrap, TileImage,
        };
        let prim = || ExtractedPrimitive {
            transform: Mat4::IDENTITY.to_cols_array(),
            positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            material: Some(0),
            ..Default::default()
        };
        let prepared = PreparedTile {
            glb: Vec::new(),
            meshes: Some(ExtractedMeshes {
                primitives: vec![prim(), prim()],
                materials: vec![ExtractedMaterial {
                    base_color_texture: Some(0),
                    ..Default::default()
                }],
                textures: vec![ExtractedTexture {
                    image: TileImage::Host {
                        token,
                        width,
                        height,
                    },
                    wrap_s: TextureWrap::ClampToEdge,
                    wrap_t: TextureWrap::MirroredRepeat,
                }],
            }),
            rtc_center: None,
            copyright: None,
            features: None,
            extract_declined: None,
        };
        block_on(content::decode_prepared(prepared, 0, None))
            .expect("decode")
            .items
    }

    /// A host texture is ONE `Image` and ONE hook call per token, however many
    /// primitives draw it (one host bitmap fills one texture), and the image is
    /// the data-less, copy-destination texture `copyExternalImageToTexture`
    /// needs: `RENDER_ATTACHMENT` included, sRGB RGBA8, one mip, the glTF wrap.
    #[test]
    fn host_texture_binds_once_per_token_with_render_attachment() {
        use bevy::image::{ImageAddressMode, ImageSampler};
        use bevy::render::render_resource::{TextureFormat, TextureUsages};

        let mut app = despawn_test_app(test_config());
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&calls);
        app.insert_resource(TileTextureHook(Some(Arc::new(move |token, id| {
            seen.lock()
                .unwrap()
                .push((token, id.expect("a landed tile binds, never releases")));
            true
        }))));
        land_tile(&mut app, 0, host_textured_items(7, 4, 2));
        app.update();

        let calls = calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 1, "one hook call per token: {calls:?}");
        let (token, id) = calls[0];
        assert_eq!(token, 7);
        let mats = cached_materials(&app, 0);
        assert_eq!(mats.len(), 2);
        let materials = app.world().resource::<Assets<StandardMaterial>>();
        for h in &mats {
            let tex = materials.get(h).unwrap().base_color_texture.as_ref();
            assert_eq!(tex.map(Handle::id), Some(id), "both draw the bound image");
        }
        let img = app
            .world()
            .resource::<Assets<Image>>()
            .get(id)
            .expect("added");
        assert!(img.data.is_none(), "the host fills it");
        let d = &img.texture_descriptor;
        assert_eq!(d.format, TextureFormat::Rgba8UnormSrgb);
        assert_eq!(d.mip_level_count, 1);
        assert_eq!(
            d.usage,
            TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::RENDER_ATTACHMENT
        );
        assert_eq!((img.width(), img.height()), (4, 2));
        let ImageSampler::Descriptor(s) = &img.sampler else {
            panic!("glTF sampler expected");
        };
        assert_eq!(
            (s.address_mode_u, s.address_mode_v),
            (
                ImageAddressMode::ClampToEdge,
                ImageAddressMode::MirrorRepeat
            )
        );
    }

    /// A hook that no longer holds the token refuses the bind: nothing of the
    /// tile is kept (the image the crate added is freed), the slot goes back to
    /// `NotLoaded` so the cut re-requests it, and the next delivery lands.
    #[test]
    fn rejected_host_texture_requeues_the_tile() {
        // No new loads, so the re-queued slot stays `NotLoaded` to be seen.
        let mut app = despawn_test_app(Tiles3dConfig {
            halt_new_loads: true,
            ..test_config()
        });
        // `Assets::track_assets` (which frees dropped handles) needs a server.
        app.add_plugins((
            bevy::app::TaskPoolPlugin::default(),
            bevy::asset::AssetPlugin::default(),
        ));
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        let tile = 0;
        app.world_mut().resource_mut::<Tiles3dSets>().sets[0].caches[tile].clear();
        app.insert_resource(TileTextureHook(Some(Arc::new(|_, _| false))));
        land_tile(&mut app, tile, host_textured_items(9, 2, 2));
        app.update();
        app.world_mut()
            .run_system_cached(Assets::<Image>::track_assets)
            .unwrap();
        {
            let world = app.world();
            let set = &world.resource::<Tiles3dSets>().sets[0];
            assert!(
                matches!(set.slots[tile], TileSlot::NotLoaded),
                "re-queued, not spawned"
            );
            assert!(set.caches[tile].is_empty(), "nothing cached");
            assert_eq!(world.resource::<Assets<Image>>().len(), 0, "image freed");
        }

        app.insert_resource(TileTextureHook(Some(Arc::new(|_, _| true))));
        land_tile(&mut app, tile, host_textured_items(10, 2, 2));
        app.update();
        let set = &app.world().resource::<Tiles3dSets>().sets[0];
        assert!(
            matches!(set.slots[tile], TileSlot::Ready { .. }),
            "the second delivery lands"
        );
        assert_eq!(set.caches[tile].len(), 2);
    }

    /// Every delivery the crate drops before its tile spawns releases its host
    /// tokens, bound ones included, so the host frees the decoded pixels now
    /// instead of timing them out: a cancelled or reissued tile, a detached
    /// set, a refused sibling token, an unresolved ECEF origin. A tile that
    /// spawns releases nothing.
    #[test]
    fn dropped_deliveries_release_their_host_tokens() {
        type Calls = Arc<std::sync::Mutex<Vec<(u64, bool)>>>;
        // Records (token, bind?) and refuses token 22.
        let app_with = |frame: SetFrame| -> (App, Calls) {
            let mut app = despawn_test_app(Tiles3dConfig {
                halt_new_loads: true,
                ..test_config()
            });
            install_set(
                &mut app,
                synth_tree([100.0, 6.0, 0.0]),
                frame,
                Vec3::new(0.0, 0.0, 600.0),
            );
            let calls = Calls::default();
            let seen = Arc::clone(&calls);
            app.insert_resource(TileTextureHook(Some(Arc::new(move |token, id| {
                seen.lock().unwrap().push((token, id.is_some()));
                token != 22
            }))));
            (app, calls)
        };
        let released = |calls: &Calls| -> Vec<u64> {
            let mut r: Vec<u64> = calls
                .lock()
                .unwrap()
                .drain(..)
                .filter(|&(_, bind)| !bind)
                .map(|(token, _)| token)
                .collect();
            r.sort_unstable();
            r
        };
        let send = |app: &mut App, set_id: u64, generation: u64, items| {
            let tx = app.world().resource::<Tiles3dChannel>().tx.clone();
            tx.send(Tiles3dMsg::TileContent {
                set_id,
                generation,
                result: Ok(TileOutput::Content(Box::new(decoded(items)))),
            })
            .unwrap();
        };

        let (mut app, calls) = app_with(SetFrame::Anchored);
        // No slot is in flight under generation 77 (cancelled or reissued),
        // and there is no set 99 (detached).
        send(&mut app, 1, 77, host_textured_items(11, 2, 2));
        send(&mut app, 99, 78, host_textured_items(12, 2, 2));
        app.update();
        assert_eq!(released(&calls), [11, 12]);

        // The hook binds 21, then refuses 22: both are released.
        let mut items = host_textured_items(21, 2, 2);
        items.extend(host_textured_items(22, 2, 2));
        land_tile(&mut app, 0, items);
        app.update();
        assert_eq!(released(&calls), [21, 22]);

        land_tile(&mut app, 1, host_textured_items(31, 2, 2));
        app.update();
        assert!(matches!(
            app.world().resource::<Tiles3dSets>().sets[0].slots[1],
            TileSlot::Ready { .. }
        ));
        assert_eq!(*calls.lock().unwrap(), [(31, true)], "spawned: bound only");

        let (mut app, calls) = app_with(SetFrame::Ecef { built: None });
        land_tile(&mut app, 0, host_textured_items(41, 2, 2));
        app.update();
        assert_eq!(*calls.lock().unwrap(), [(41, false)], "origin unresolved");
    }

    /// A decode that cannot deliver a host token releases it: a failed decode
    /// releases every token, a successful one those no primitive draws.
    #[test]
    fn decode_releases_host_tokens_it_cannot_deliver() {
        use prepare::{
            ExtractedMaterial, ExtractedMeshes, ExtractedPrimitive, ExtractedTexture, PreparedTile,
            TextureWrap, TileImage,
        };
        let released = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = Arc::clone(&released);
        let hook: Arc<TileTextureFn> = Arc::new(move |token, id| {
            assert!(id.is_none(), "decode only releases");
            seen.lock().unwrap().push(token);
            true
        });
        // Material 0 draws texture 0 (token 1), or names a texture that does
        // not exist; material 1, which no primitive uses, has texture 1 (token 2).
        let prepared = |texture_of_material_0| PreparedTile {
            glb: Vec::new(),
            meshes: Some(ExtractedMeshes {
                primitives: vec![ExtractedPrimitive {
                    transform: Mat4::IDENTITY.to_cols_array(),
                    positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    material: Some(0),
                    ..Default::default()
                }],
                materials: [texture_of_material_0, 1]
                    .map(|t| ExtractedMaterial {
                        base_color_texture: Some(t),
                        ..Default::default()
                    })
                    .to_vec(),
                textures: [1, 2]
                    .map(|token| ExtractedTexture {
                        image: TileImage::Host {
                            token,
                            width: 2,
                            height: 2,
                        },
                        wrap_s: TextureWrap::Repeat,
                        wrap_t: TextureWrap::Repeat,
                    })
                    .to_vec(),
            }),
            rtc_center: None,
            copyright: None,
            features: None,
            extract_declined: None,
        };
        let tile = block_on(content::decode_prepared(prepared(0), 0, Some(&hook))).expect("decode");
        assert_eq!(content::host_tokens(&tile.items), [1]);
        assert_eq!(std::mem::take(&mut *released.lock().unwrap()), [2]);

        assert!(block_on(content::decode_prepared(prepared(5), 0, Some(&hook))).is_err());
        assert_eq!(*released.lock().unwrap(), [1, 2]);
    }

    /// A host token with no hook installed renders untextured (the shared
    /// material for its factors) instead of drawing an unfilled texture.
    #[test]
    fn host_texture_without_hook_renders_untextured() {
        let mut app = despawn_test_app(test_config());
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        land_tile(&mut app, 0, host_textured_items(5, 2, 2));
        app.update();
        let mats = cached_materials(&app, 0);
        assert_eq!(mats.len(), 2);
        assert_eq!(mats[0], mats[1], "the one shared untextured material");
        let materials = app.world().resource::<Assets<StandardMaterial>>();
        assert!(
            materials
                .get(&mats[0])
                .unwrap()
                .base_color_texture
                .is_none()
        );
        assert_eq!(app.world().resource::<Assets<Image>>().len(), 0);
    }

    /// A primitive with a host texture counts as textured in the decode stats.
    #[test]
    fn decode_stats_count_host_textures_as_textured() {
        let mut stats = Tiles3dDecodeStats::default();
        stats.record(&decoded(host_textured_items(1, 2, 2)));
        assert_eq!(stats.primitives, 2);
        assert_eq!(stats.textured_primitives, 2);
        assert_eq!(stats.material_keys, 0);
    }

    /// Past the cap the cache forgets everything, but a live tile's material
    /// survives: tiles hold their own strong handles, the cache only shortcuts
    /// creation.
    #[test]
    fn material_cache_cap_clears_without_dropping_live_materials() {
        let mut materials = Assets::<StandardMaterial>::default();
        let mut cache = TileMaterialCache::default();
        let key = |i: u32| MaterialKey {
            base_color: [i, 0, 0, 0],
            ..MaterialKey::of(&Default::default())
        };
        let live = cache.get_or_add(key(0), &mut materials);
        for i in 1..MATERIAL_CACHE_CAP as u32 {
            cache.get_or_add(key(i), &mut materials);
        }
        assert_eq!(cache.0.len(), MATERIAL_CACHE_CAP);
        assert_eq!(
            cache.get_or_add(key(0), &mut materials),
            live,
            "a hit at the cap neither clears nor re-mints"
        );
        assert_eq!(cache.0.len(), MATERIAL_CACHE_CAP);

        cache.get_or_add(key(MATERIAL_CACHE_CAP as u32), &mut materials);
        assert_eq!(cache.0.len(), 1, "a miss at the cap clears the map");
        assert!(
            materials.get(&live).is_some(),
            "clearing never removes a material a tile still holds"
        );
    }

    /// `resident_content_bytes` is O(1) for the host's per-frame ledger: Drive
    /// caches the slot sum, and the cache reflects an eviction as soon as the
    /// Drive that evicted has run.
    #[test]
    fn resident_bytes_cached_by_drive_matches_slot_sum() {
        let mut app = despawn_test_app(Tiles3dConfig {
            grace_frames: 0,
            ..test_config()
        });
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let n = tree.len() as u64;
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.update();
        assert_eq!(ledger(&app), slot_sum(&app));
        assert_eq!(ledger(&app), n * TEST_TILE_BYTES, "nothing evicted yet");

        // Pull back with no grace window: once the root has shown, the leaves
        // and children are out of the cut, unheld, and evicted.
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 60_000.0));
        app.update();
        app.update();
        assert!(slot_sum(&app) < n * TEST_TILE_BYTES, "tiles were evicted");
        assert_eq!(ledger(&app), slot_sum(&app), "the cache saw the eviction");
    }

    /// The `sets.is_empty()` early return must still write the cache, or the
    /// last detached set's bytes stay on the host's ledger forever.
    #[test]
    fn resident_bytes_zero_after_last_set_detaches() {
        let mut app = despawn_test_app(test_config());
        let (anchor, _, _) = install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.update();
        assert!(ledger(&app) > 0);
        app.world_mut().write_message(Tiles3dDetach { anchor });
        app.update();
        assert!(app.world().resource::<Tiles3dSets>().sets.is_empty());
        assert_eq!(ledger(&app), 0, "no set, no resident bytes");
    }

    /// Without a `Tiles3dCamera` Drive returns before its slot pass, but tiles
    /// keep landing in Receive: the cache is re-summed on that path too.
    #[test]
    fn resident_bytes_refreshed_without_a_tiles_camera() {
        let mut app = despawn_test_app(test_config());
        let (_, cam, _) = install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.update();
        app.world_mut().despawn(cam);
        land_tile(&mut app, 0, vec![plain_prim(Default::default())]);
        app.update();
        assert_ne!(
            slot_sum(&app),
            21 * TEST_TILE_BYTES,
            "the landed tile changed the sum"
        );
        assert_eq!(ledger(&app), slot_sum(&app));
    }

    /// One indexed triangle carrying feature 0, sharing `node_of_feature` with
    /// its tile's other primitives (one `FeatSource` per tile, as decode does).
    fn feature_prim(node_of_feature: &Arc<Vec<String>>) -> DecodedItem {
        features_prim(node_of_feature, &[0])
    }

    /// One indexed triangle per entry of `feature_of_triangle` (triangle `t` is
    /// vertices `3t..3t+3`, at x = t), as decode builds them.
    fn features_prim(
        node_of_feature: &Arc<Vec<String>>,
        feature_of_triangle: &[u32],
    ) -> DecodedItem {
        use bevy::mesh::{Indices, PrimitiveTopology};
        let n = feature_of_triangle.len() * 3;
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::default(),
        );
        let corner = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|v| [(v / 3) as f32 + corner[v % 3][0], corner[v % 3][1], 0.0])
            .collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_indices(Indices::U32((0..n as u32).collect()));
        DecodedItem::Mesh(Box::new(DecodedPrimitive {
            transform: Mat4::IDENTITY,
            mesh,
            material: content::DecodedMaterial::default(),
            features: Some(content::TileFeatures {
                feature_of_triangle: feature_of_triangle.to_vec(),
                node_of_feature: node_of_feature.clone(),
            }),
            bounds: None,
            computed_normals: false,
        }))
    }

    /// The host resolver runs once per TILE: every primitive of a tile shares
    /// one `node_of_feature` table, so resolving it per primitive repeated the
    /// host's whole lookup (and its allocations) N times for the same answer.
    #[test]
    fn resolver_runs_once_per_tile() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut app = despawn_test_app(test_config());
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.world_mut().resource_mut::<Tiles3dSets>().sets[0].owner_id = Some("anchor".into());
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = calls.clone();
        app.insert_resource(TileFeatureResolver(Some(Arc::new(
            move |_anchor: &str, paths: &[&str]| {
                counted.fetch_add(1, Ordering::SeqCst);
                // "b" stays unresolved: it must fall back to the anchor.
                paths
                    .iter()
                    .map(|p| match *p {
                        "a" => "owner:a".to_string(),
                        _ => String::new(),
                    })
                    .collect()
            },
        ))));
        let shared = Arc::new(vec!["a".to_string(), "b".to_string()]);
        land_tile(&mut app, 0, (0..3).map(|_| feature_prim(&shared)).collect());
        app.update();

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "one resolve per tile, not per primitive"
        );
        let sets = app.world().resource::<Tiles3dSets>();
        let picks: Vec<&TileFeaturePick> = sets.sets[0].caches[0]
            .iter()
            .filter_map(|c| match c {
                CachedItem::Mesh { pick, .. } => pick.as_ref(),
                #[allow(unreachable_patterns)]
                _ => None,
            })
            .collect();
        assert_eq!(picks.len(), 3, "every primitive keeps its pick table");
        assert_eq!(&*picks[0].owner_of_feature, ["owner:a", "anchor"]);
        assert!(
            picks
                .iter()
                .all(|p| Arc::ptr_eq(&p.owner_of_feature, &picks[0].owner_of_feature)),
            "the tile's primitives share ONE owner table"
        );
        // The spawned entity carries the cached tables, not copies of them.
        let entity_pick = app
            .world_mut()
            .query::<&TileFeaturePick>()
            .iter(app.world())
            .next()
            .expect("a feature entity spawned")
            .clone();
        let sets = app.world().resource::<Tiles3dSets>();
        assert!(sets.sets[0].caches[0].iter().any(|c| matches!(
            c,
            CachedItem::Mesh { pick: Some(cached), .. }
                if Arc::ptr_eq(&entity_pick.owner_of_feature, &cached.owner_of_feature)
                    && Arc::ptr_eq(&entity_pick.feature_of_triangle, &cached.feature_of_triangle)
        )));
    }

    /// Per-cut logging is DEBUG: on wasm every INFO event goes through
    /// tracing_wasm (mark + measure + console.log), and a moving camera changes
    /// the cut almost every frame. The once-per-set "first cut visible" stays
    /// at INFO and lands before the counted window.
    #[test]
    fn cut_changes_do_not_log_at_info() {
        use bevy::ecs::schedule::SingleThreadedExecutor;
        use bevy::log::tracing;
        use bevy::log::tracing_subscriber::{self, Layer, layer::Context, prelude::*};
        use std::cell::Cell;

        thread_local! {
            /// `[info, debug]` counts of this crate's events, `None` = not armed.
            static COUNTS: Cell<Option<[usize; 2]>> = const { Cell::new(None) };
        }
        struct Count;
        impl<S: tracing::Subscriber> Layer<S> for Count {
            fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
                let m = event.metadata();
                if !m.target().starts_with("bevy_3d_tiles") {
                    return;
                }
                COUNTS.with(|c| {
                    if let Some(mut n) = c.get() {
                        match *m.level() {
                            tracing::Level::INFO => n[0] += 1,
                            tracing::Level::DEBUG => n[1] += 1,
                            _ => {}
                        }
                        c.set(Some(n));
                    }
                });
            }
        }
        // A GLOBAL subscriber that counts only on the armed thread. Not a
        // scoped `with_default`: tracing caches each callsite's interest
        // process-wide, and while only one dispatcher exists a callsite first
        // reached on ANOTHER test thread (no subscriber there) is cached as
        // "never", which zeroed the DEBUG count in ~40% of parallel runs.
        static INSTALL: std::sync::Once = std::sync::Once::new();
        INSTALL.call_once(|| {
            let _ =
                tracing::subscriber::set_global_default(tracing_subscriber::registry().with(Count));
        });

        let mut app = despawn_test_app(test_config());
        // On the calling thread, so the thread-local counter sees drive's events.
        app.edit_schedule(Update, |s| {
            s.set_executor(SingleThreadedExecutor::new());
        });
        let (_, cam, _) = install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.update();
        app.update();

        // A callsite whose registration raced the install gets its interest
        // recomputed against the global subscriber.
        tracing::callsite::rebuild_interest_cache();
        COUNTS.with(|c| c.set(Some([0, 0])));
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 60_000.0));
        app.update();
        app.update();
        let [info, debug] = COUNTS.with(Cell::take).expect("armed");
        assert_eq!(visible_tiles(&app), vec![0], "the cut really changed");
        assert_eq!(info, 0, "a cut change logs nothing at INFO");
        assert!(
            debug > 0,
            "the cut change is still logged, at DEBUG (and the counter is wired)"
        );
    }

    // ── RENDER_WORLD meshes, the pick copy, feature hiding (0.5) ─────────────

    /// A leaf of `synth_tree`, in the cut of a camera at z = 600.
    const LEAF: usize = 2;

    /// `install_set` at the leaf cut, settled, owned by `"anchor"`, with a
    /// resolver that maps node path `p` to owner `"owner:p"`.
    fn feature_app() -> App {
        let mut app = despawn_test_app(test_config());
        install_set(
            &mut app,
            synth_tree([100.0, 6.0, 0.0]),
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        app.world_mut().resource_mut::<Tiles3dSets>().sets[0].owner_id = Some("anchor".into());
        app.insert_resource(TileFeatureResolver(Some(Arc::new(
            |_: &str, paths: &[&str]| paths.iter().map(|p| format!("owner:{p}")).collect(),
        ))));
        app.update();
        app.update();
        app
    }

    fn ab() -> Arc<Vec<String>> {
        Arc::new(vec!["a".to_string(), "b".to_string()])
    }

    fn hide(app: &mut App, owners: &[&str]) {
        app.world_mut().resource_mut::<HiddenTileFeatures>().0 =
            owners.iter().map(|o| o.to_string()).collect();
    }

    /// This frame's queued GPU index writes.
    fn queued(app: &App) -> Vec<(AssetId<Mesh>, Vec<u32>, bool)> {
        app.world()
            .resource::<TileIndexQueue>()
            .0
            .iter()
            .map(|(id, ix, reapply)| (*id, ix.to_vec(), *reapply))
            .collect()
    }

    /// Mesh handle + pick copy of item `k` cached for `tile` of set 0.
    fn mesh_item(app: &App, tile: usize, k: usize) -> (Handle<Mesh>, TilePickMesh) {
        match &app.world().resource::<Tiles3dSets>().sets[0].caches[tile][k] {
            CachedItem::Mesh {
                mesh, pick_mesh, ..
            } => (mesh.clone(), pick_mesh.clone()),
            #[allow(unreachable_patterns)]
            _ => panic!("not a mesh item"),
        }
    }

    #[test]
    fn hiding_a_feature_queues_one_index_write_and_updates_the_pick_mask() {
        let mut app = feature_app();
        land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[0, 1, 0])]);
        app.update();
        assert!(queued(&app).is_empty(), "nothing hidden, nothing to write");
        let (mesh, pick) = mesh_item(&app, LEAF, 0);
        assert_eq!(pick.triangle_count(), 3);

        hide(&mut app, &["owner:b"]);
        app.update();
        assert_eq!(
            queued(&app),
            vec![(mesh.id(), vec![0, 1, 2, 3, 3, 3, 6, 7, 8], false)],
            "one index-only write: feature b's triangle degenerates in place"
        );
        assert_eq!(pick.triangle_count(), 2, "the pick mask follows");
        let spawned = app
            .world_mut()
            .query_filtered::<&TilePickMesh, With<TileFeaturePick>>()
            .iter(app.world())
            .map(TilePickMesh::triangle_count)
            .collect::<Vec<_>>();
        assert_eq!(spawned, vec![2], "every entity shares the cached pick copy");
        assert!(
            app.world().resource::<Assets<Mesh>>().get(&mesh).is_some(),
            "the mesh asset itself is untouched"
        );

        hide(&mut app, &[]);
        app.update();
        assert_eq!(
            queued(&app),
            vec![(mesh.id(), (0..9).collect(), false)],
            "un-hide writes the pristine buffer back"
        );
        assert_eq!(pick.triangle_count(), 3);
    }

    #[test]
    fn unchanged_mask_queues_nothing() {
        let mut app = feature_app();
        land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[0, 1])]);
        app.update();
        hide(&mut app, &["owner:nobody"]);
        app.update();
        assert!(
            queued(&app).is_empty(),
            "an owner no tile has changes no mask"
        );
        hide(&mut app, &["owner:a"]);
        app.update();
        assert_eq!(queued(&app).len(), 1);
        hide(&mut app, &["owner:a", "owner:nobody"]);
        app.update();
        assert!(queued(&app).is_empty(), "same mask, no write");
        app.update();
        assert!(queued(&app).is_empty(), "the queue is per frame");
    }

    #[test]
    fn respawn_after_a_change_while_despawned_needs_no_write() {
        let mut app = feature_app();
        // The root is out of the leaf cut: it lands, then gives up its entity.
        land_tile(&mut app, 0, vec![features_prim(&ab(), &[0, 1])]);
        app.update();
        assert!(matches!(
            app.world().resource::<Tiles3dSets>().sets[0].slots[0],
            TileSlot::Ready { entity: None, .. }
        ));
        let (mesh, pick) = mesh_item(&app, 0, 0);
        hide(&mut app, &["owner:a"]);
        app.update();
        assert_eq!(
            queued(&app),
            vec![(mesh.id(), vec![0, 0, 0, 3, 4, 5], false)],
            "despawned-but-cached tiles are cut eagerly"
        );

        // Pull back: the root becomes the cut and respawns from its cache.
        let cam = app
            .world_mut()
            .query_filtered::<Entity, With<Tiles3dCamera>>()
            .single(app.world())
            .unwrap();
        move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 60_000.0));
        app.update();
        assert!(matches!(
            app.world().resource::<Tiles3dSets>().sets[0].slots[0],
            TileSlot::Ready {
                entity: Some(_),
                ..
            }
        ));
        assert!(queued(&app).is_empty(), "a respawn writes nothing");
        assert_eq!(pick.triangle_count(), 1);
    }

    #[test]
    fn fresh_tile_under_a_hidden_set_is_cut_in_its_spawn_frame() {
        let mut app = feature_app();
        // `owner:b` is already interned before the set change.
        land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[1])]);
        app.update();
        hide(&mut app, &["owner:b"]);
        app.update();
        land_tile(&mut app, LEAF + 1, vec![features_prim(&ab(), &[0, 1])]);
        app.update();
        let (mesh, pick) = mesh_item(&app, LEAF + 1, 0);
        assert_eq!(
            queued(&app),
            vec![(mesh.id(), vec![0, 1, 2, 3, 3, 3], false)],
            "cut in the frame it lands, the same submit as its first upload"
        );
        assert_eq!(pick.triangle_count(), 1);
    }

    #[test]
    fn owner_interned_after_the_set_change_is_still_hidden() {
        let mut app = feature_app();
        // No tile has carried `owner:b` yet when the set changes.
        hide(&mut app, &["owner:b"]);
        app.update();
        land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[1, 0])]);
        app.update();
        let (mesh, _) = mesh_item(&app, LEAF, 0);
        assert_eq!(
            queued(&app),
            vec![(mesh.id(), vec![0, 0, 0, 3, 4, 5], false)]
        );
    }

    #[test]
    fn non_indexed_feature_primitive_is_hidden_after_a_set_change() {
        let mut app = feature_app();
        let glb = content::tests::non_indexed_feature_fixture(true);
        let tile = block_on(content::decode_tile(&glb, false)).expect("decode");
        land_tile(&mut app, LEAF, tile.items);
        app.update();
        hide(&mut app, &["owner:BetaModule/sub"]);
        app.update();
        let (mesh, pick) = mesh_item(&app, LEAF, 0);
        assert_eq!(
            queued(&app),
            vec![(mesh.id(), vec![0, 1, 2, 3, 3, 3], false)],
            "the synthesized 0..n indices make a non-indexed feature hideable"
        );
        assert_eq!(
            (pick.triangle_count(), pick.pristine_triangle_count()),
            (1, 2)
        );
    }

    #[test]
    fn reapply_flag_set_only_for_main_world_mesh_sets() {
        for main_world in [false, true] {
            let mut app = feature_app();
            app.world_mut().resource_mut::<Tiles3dSets>().sets[0].main_world_meshes = main_world;
            land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[0, 1])]);
            app.update();
            hide(&mut app, &["owner:a"]);
            app.update();
            let reapply: Vec<bool> = queued(&app).iter().map(|q| q.2).collect();
            assert_eq!(reapply, vec![main_world], "a cut, main_world={main_world}");
            hide(&mut app, &[]);
            app.update();
            let reapply: Vec<bool> = queued(&app).iter().map(|q| q.2).collect();
            assert_eq!(reapply, vec![false], "pristine never reapplies");
        }
    }

    #[test]
    fn tile_mesh_is_render_world_only_by_default() {
        let mut app = feature_app();
        land_tile(&mut app, LEAF, vec![plain_prim(Default::default())]);
        app.update();
        let (mesh, _) = mesh_item(&app, LEAF, 0);
        let meshes = app.world().resource::<Assets<Mesh>>();
        assert_eq!(
            meshes.get(&mesh).unwrap().asset_usage,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
            "no second, main-world copy of every tile"
        );
    }

    #[test]
    fn main_world_meshes_opt_out_keeps_full_mesh() {
        let mut app = feature_app();
        app.world_mut().resource_mut::<Tiles3dSets>().sets[0].main_world_meshes = true;
        land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[0, 1])]);
        app.update();
        let (mesh, pick) = mesh_item(&app, LEAF, 0);
        let meshes = app.world().resource::<Assets<Mesh>>();
        let m = meshes.get(&mesh).unwrap();
        assert_eq!(m.asset_usage, bevy::asset::RenderAssetUsages::default());
        assert_eq!(m.count_vertices(), 6);
        assert_eq!(pick.pristine_triangle_count(), 2, "and the pick copy too");
    }

    /// `Option<&Aabb>` would let `calculate_bounds` recompute it on respawn;
    /// the decode-time box plus `NoAutoAabb` keeps tiles out of it entirely.
    #[test]
    fn spawned_tile_has_decode_time_aabb_and_no_auto_aabb() {
        use bevy::camera::primitives::MeshAabb;
        let mut app = feature_app();
        let items = || {
            // Irrefutable with neither `points` nor `splats` (one variant).
            #[allow(irrefutable_let_patterns)]
            let DecodedItem::Mesh(mut with_bounds) = features_prim(&ab(), &[0, 1, 0]) else {
                unreachable!()
            };
            with_bounds.bounds = Some([[0.0, 0.0, 0.0], [3.0, 1.0, 0.0]]);
            vec![DecodedItem::Mesh(with_bounds), features_prim(&ab(), &[1])]
        };
        let want: Vec<Aabb> = items()
            .iter()
            .map(|i| match i {
                DecodedItem::Mesh(p) => p.mesh.get_aabb().unwrap(),
                #[allow(unreachable_patterns)]
                _ => unreachable!(),
            })
            .collect();
        land_tile(&mut app, LEAF, items());
        app.update();
        let mut got: Vec<(Aabb, bool)> = app
            .world_mut()
            .query::<(&Aabb, Has<NoAutoAabb>, &TilePickMesh)>()
            .iter(app.world())
            .map(|(a, no_auto, _)| (*a, no_auto))
            .collect();
        got.sort_by(|a, b| a.0.half_extents.x.total_cmp(&b.0.half_extents.x));
        let mut want: Vec<(Aabb, bool)> = want.into_iter().map(|a| (a, true)).collect();
        want.sort_by(|a, b| a.0.half_extents.x.total_cmp(&b.0.half_extents.x));
        assert_eq!(got, want);
    }

    #[test]
    fn resident_content_bytes_unchanged_by_render_world_flip() {
        let items = || {
            vec![
                features_prim(&ab(), &[0, 1]),
                plain_prim(Default::default()),
            ]
        };
        let decoded = content::resident_cost_bytes(&items());
        for main_world in [false, true] {
            let mut app = feature_app();
            app.world_mut().resource_mut::<Tiles3dSets>().sets[0].main_world_meshes = main_world;
            land_tile(&mut app, LEAF, items());
            app.update();
            let TileSlot::Ready { bytes, .. } =
                app.world().resource::<Tiles3dSets>().sets[0].slots[LEAF]
            else {
                panic!("landed");
            };
            assert_eq!(
                bytes, decoded,
                "the valve budgets the same bytes either way"
            );
            assert_eq!(ledger(&app), slot_sum(&app));
        }
    }

    #[test]
    fn resident_cpu_bytes_counts_pick_copies() {
        // 2 triangles = 6 vertices: positions 72 B + indices 24 B + one
        // 24 B pick-run box.
        let pick_bytes = 6 * 12 + 6 * 4 + 24;
        for main_world in [false, true] {
            let mut app = feature_app();
            app.world_mut().resource_mut::<Tiles3dSets>().sets[0].main_world_meshes = main_world;
            land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[0, 1])]);
            app.update();
            let sets = app.world().resource::<Tiles3dSets>();
            let TileSlot::Ready {
                bytes, cpu_bytes, ..
            } = sets.sets[0].slots[LEAF]
            else {
                panic!("landed");
            };
            let want = pick_bytes + if main_world { bytes } else { 0 };
            assert_eq!(cpu_bytes, want, "main_world={main_world}");
            let cpu_sum: u64 = sets.sets[0]
                .slots
                .iter()
                .map(|s| match s {
                    TileSlot::Ready { cpu_bytes, .. } => *cpu_bytes,
                    _ => 0,
                })
                .sum();
            assert_eq!(sets.resident_cpu_bytes(), cpu_sum, "Drive's O(1) figure");
        }
    }

    #[test]
    fn resident_feature_bytes_counts_feature_tables() {
        let mut app = feature_app();
        assert_eq!(
            app.world()
                .resource::<Tiles3dSets>()
                .resident_feature_bytes(),
            0
        );
        land_tile(&mut app, LEAF, vec![features_prim(&ab(), &[0, 1])]);
        app.update();
        // 2 triangles: 8 B of feature ids. Two owners ("owner:a", "owner:b",
        // 7 bytes each) cost a String header each, plus 2 interned ordinals.
        let owner = std::mem::size_of::<String>() + "owner:a".len();
        let want = (2 * 4 + 2 * owner + 2 * 4) as u64;
        let sets = app.world().resource::<Tiles3dSets>();
        let TileSlot::Ready {
            feature_bytes,
            cpu_bytes,
            ..
        } = sets.sets[0].slots[LEAF]
        else {
            panic!("landed");
        };
        assert_eq!(feature_bytes, want);
        assert_eq!(sets.resident_feature_bytes(), want, "Drive's O(1) figure");
        // Additive: the tile's CPU figure is still the pick copy alone.
        assert_eq!(cpu_bytes, 6 * 12 + 6 * 4 + 24);
    }

    #[test]
    fn plain_tile_has_no_feature_bytes() {
        let mut app = feature_app();
        land_tile(&mut app, LEAF, vec![plain_prim(Default::default())]);
        app.update();
        let sets = app.world().resource::<Tiles3dSets>();
        assert_eq!(sets.resident_feature_bytes(), 0);
    }

    #[test]
    fn build_submesh_on_extracted_mesh_does_not_panic() {
        use bevy::mesh::{Indices, PrimitiveTopology};
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0f32; 3]; 3]);
        mesh.insert_indices(Indices::U32(vec![0, 1, 2]));
        // What render extraction does to a RENDER_WORLD mesh.
        let _ = mesh.take_gpu_data().unwrap();
        let sub = build_submesh(&mesh, &[0]);
        assert!(
            sub.attribute(Mesh::ATTRIBUTE_POSITION).is_none(),
            "empty, no panic"
        );
    }

    /// Aborting a registered generation flips its handle; a triggered source
    /// read returns `Aborted` instead of bytes.
    #[test]
    fn abort_registry_cancels_reads() {
        let abort = fetch::register_abort(987_654);
        assert!(!abort.is_triggered());
        fetch::trigger_abort(987_654);
        assert!(abort.is_triggered());
        let src = ByteSource::Mem(Arc::new(vec![0u8; 64]));
        let res = block_on(src.read_abortable(0, 8, Some(&abort)));
        assert!(matches!(res, Err(fetch::FetchError::Aborted)));
        fetch::unregister_abort(987_654);
        // Unregistered generations are no-ops.
        fetch::trigger_abort(987_654);
    }

    /// Request headers travel with the attach that names them. A rebind
    /// of the same anchor to another tileset without headers sends none, and
    /// a P3DT attach never calls them.
    #[test]
    fn request_headers_belong_to_their_attach() {
        use bevy::ecs::message::Messages;
        use fetch::test_http::{bearer, ok, serve};
        let (base, seen) = serve(|_| ok(b"{}"));
        let mut world = World::new();
        world.init_resource::<Tiles3dChannel>();
        world.init_resource::<Tiles3dSets>();
        world.init_resource::<Messages<Tiles3dAttach>>();
        world.init_resource::<Messages<Tiles3dDetach>>();
        let system = world.register_system(apply_attach_detach);
        // Run the intake, then wait for the open it started; returns whether
        // the open kept headers for the set's later requests.
        let run = |world: &mut World| {
            world.run_system(system).unwrap();
            let msg = world.resource::<Tiles3dChannel>().rx.recv().unwrap();
            let Tiles3dMsg::TilesetOpened { attach, .. } = msg else {
                panic!("not an open");
            };
            attach.unwrap().request_headers.is_some()
        };
        let anchor = world.spawn_empty().id();
        let (hook, calls) = bearer("PRIVATE");
        world.write_message(Tiles3dAttach {
            anchor,
            url: format!("{base}/a/tileset.json"),
            request_headers: Some(hook.clone()),
            ..default()
        });
        assert!(run(&mut world));
        world.write_message(Tiles3dDetach { anchor });
        world.write_message(Tiles3dAttach {
            anchor,
            url: format!("{base}/b/tileset.json"),
            ..default()
        });
        assert!(!run(&mut world));
        let live = world.spawn_empty().id();
        world.write_message(Tiles3dAttach {
            anchor: live,
            url: format!("{base}/root.json"),
            p3dt: Some(P3dtParams {
                api_key: "KEY".into(),
                daily_request_cap: 0,
            }),
            request_headers: Some(hook),
            ..default()
        });
        assert!(!run(&mut world), "a P3DT set keeps no headers");
        let seen: Vec<_> = seen.try_iter().collect();
        let targets: Vec<_> = seen.iter().map(|s| s.target.as_str()).collect();
        assert_eq!(
            targets,
            ["/a/tileset.json", "/b/tileset.json", "/root.json?key=KEY"]
        );
        let auth: Vec<_> = seen.iter().map(|s| s.header("authorization")).collect();
        assert_eq!(auth, [Some("Bearer PRIVATE"), None, None]);
        assert_eq!(calls.lock().unwrap().len(), 1);
    }

    /// The attach message's `Debug` shows its URL without the query.
    #[test]
    fn attach_debug_hides_the_query() {
        let attach = Tiles3dAttach {
            url: "https://user:pw@h/t/tileset.json?sig=SECRET".into(),
            request_headers: Some(TileRequestHeaders(Arc::new(|_| {
                vec![("Authorization".into(), "Bearer SECRET".into())]
            }))),
            ..default()
        };
        let text = format!("{attach:?}");
        assert!(text.contains("https://h/t/tileset.json"), "{text}");
        assert!(!text.contains("SECRET") && !text.contains("pw"), "{text}");
        let live = Tiles3dAttach {
            p3dt: Some(P3dtParams {
                api_key: "SECRET".into(),
                daily_request_cap: 7,
            }),
            ..default()
        };
        let text = format!("{live:?}");
        assert!(text.contains("daily_request_cap: 7"), "{text}");
        assert!(!text.contains("SECRET"), "{text}");
    }

    /// The headers of an attach reach the set's content requests, not just
    /// the open of its tileset.json.
    #[test]
    fn content_requests_carry_the_attach_headers() {
        use bevy::ecs::system::RunSystemOnce;
        use fetch::test_http::{bearer, ok, serve};
        let tileset = br#"{"asset":{"version":"1.1"},"geometricError":100,
            "root":{"boundingVolume":{"sphere":[0,0,0,10]},"geometricError":100,
            "refine":"REPLACE","content":{"uri":"c/1.glb"}}}"#;
        let (base, seen) = serve(move |s| {
            if s.target.contains("tileset.json") {
                ok(tileset)
            } else {
                ("404 Not Found".into(), Vec::new(), Vec::new())
            }
        });
        let mut app = despawn_test_app(test_config());
        let world = app.world_mut();
        world.spawn((
            Camera::default(),
            Projection::default(),
            Frustum::default(),
            GlobalTransform::from(Transform::from_xyz(0.0, 0.0, 100.0)),
            Tiles3dCamera,
        ));
        let anchor = world
            .spawn((Transform::IDENTITY, GlobalTransform::IDENTITY))
            .id();
        let (hook, _) = bearer("TILE");
        world.write_message(Tiles3dAttach {
            anchor,
            url: format!("{base}/t/tileset.json?sig=S"),
            request_headers: Some(hook),
            ..default()
        });
        // Start the open, wait for it, and queue its result again, so the
        // next frame receives it whatever the thread timing.
        world.run_system_once(apply_attach_detach).unwrap();
        let opened = world.resource::<Tiles3dChannel>().rx.recv().unwrap();
        world.resource::<Tiles3dChannel>().tx.send(opened).unwrap();
        app.update();
        let requests = [seen.recv().unwrap(), seen.recv().unwrap()];
        assert_eq!(requests[0].target, "/t/tileset.json?sig=S");
        assert_eq!(requests[1].target, "/t/c/1.glb?sig=S");
        for r in &requests {
            assert_eq!(r.header("authorization"), Some("Bearer TILE"));
        }
    }

    // ── Load policy: skip levels and the fly-past filter ─────────────────────

    use std::time::Duration;

    /// The synthetic tree's root, its four children (each followed by its four
    /// leaves) — see `synth_tree`.
    const CHILDREN: [usize; 4] = [1, 6, 11, 16];

    /// A directory that does not exist: a load issued against it fails
    /// locally, with no network.
    fn missing_dir() -> std::path::PathBuf {
        std::env::temp_dir().join("bevy_3d_tiles-test-missing-dir")
    }

    /// Unload `tiles` of set 0 (slot `NotLoaded`, no cache) and point the set
    /// at a source that does not exist, so issued loads fail locally (and
    /// `park_in_flight` drops even that result).
    fn unload(app: &mut App, tiles: impl IntoIterator<Item = usize>) {
        let mut sets = app.world_mut().resource_mut::<Tiles3dSets>();
        let set = &mut sets.sets[0];
        set.source = TilesetSource::Exploded(ExplodedBase::Dir(missing_dir()));
        for t in tiles {
            set.slots[t] = TileSlot::NotLoaded;
            set.caches[t].clear();
        }
    }

    /// Re-key every in-flight slot of set 0 to a generation no fetch task
    /// holds, so the task's late result matches no slot and is dropped.
    /// Nothing runs between the end of Drive and the next Receive, so calling
    /// it right after `app.update()` makes a test independent of thread timing.
    fn park_in_flight(app: &mut App) {
        const PARKED: u64 = 1 << 40;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(PARKED);
        for slot in &mut app.world_mut().resource_mut::<Tiles3dSets>().sets[0].slots {
            if let TileSlot::InFlight { generation } = slot
                && *generation < PARKED
            {
                *generation = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    fn step(app: &mut App) {
        app.update();
        park_in_flight(app);
    }

    fn in_flight(app: &App) -> Vec<usize> {
        app.world().resource::<Tiles3dSets>().sets[0]
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s, TileSlot::InFlight { .. }))
            .map(|(i, _)| i)
            .collect()
    }

    fn land_all_in_flight(app: &mut App) {
        for t in in_flight(app) {
            land_tile(app, t, vec![plain_prim(Default::default())]);
        }
    }

    fn redraw_requested(app: &App) -> bool {
        app.world()
            .resource::<Messages<RequestRedraw>>()
            .iter_current_update_messages()
            .count()
            > 0
    }

    fn set_halt(app: &mut App, halt: bool) {
        app.world_mut()
            .resource_mut::<Tiles3dConfig>()
            .halt_new_loads = halt;
    }

    fn skip_policy(min_ratio: f64, base_factor: f64) -> Tiles3dLoadPolicy {
        Tiles3dLoadPolicy {
            skip_levels: Some(SkipLevels {
                min_ratio,
                base_factor,
            }),
            ..default()
        }
    }

    /// With a rule that can never skip (ratio 1), a cold start issues the
    /// same loads, frame by frame, and shows the same tiles as the default
    /// policy (both options off).
    #[test]
    fn a_never_skipping_rule_issues_the_same_loads_as_the_default() {
        let run = |policy: Tiles3dLoadPolicy| {
            let mut app = despawn_test_app(test_config());
            app.insert_resource(policy);
            let tree = synth_tree([100.0, 6.0, 0.0]);
            let n = tree.len();
            install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            unload(&mut app, 0..n);
            let mut trace = Vec::new();
            for _ in 0..6 {
                step(&mut app);
                trace.push((in_flight(&app), visible_tiles(&app)));
                land_all_in_flight(&mut app);
            }
            trace
        };
        let default = run(Tiles3dLoadPolicy::default());
        assert!(!default[0].0.is_empty(), "loads were issued");
        assert_eq!(run(skip_policy(1.0, 64.0)), default);
        assert_eq!(run(skip_policy(f64::NAN, f64::NAN)), default);
    }

    /// A level the rule skips is never requested, and the swap from the
    /// root to the leaves under it is still one rung per frame: root alone,
    /// then all sixteen leaves, never both and never neither.
    #[test]
    fn skipped_level_swaps_one_rung_at_a_time() {
        let mut app = despawn_test_app(test_config());
        // Children (ge 6) under the root (ge 100): 100 < 20 × 6, so skipped.
        app.insert_resource(skip_policy(20.0, 1.0));
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let n = tree.len();
        let leaves = tiles_at_depth(&tree, 2);
        install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        unload(&mut app, 0..n);
        step(&mut app);
        assert!(in_flight(&app).contains(&0), "the root loads first");
        land_tile(&mut app, 0, vec![plain_prim(Default::default())]);
        let mut painted = false;
        let mut swapped = false;
        for f in 0..60 {
            step(&mut app);
            let flying = in_flight(&app);
            assert!(
                CHILDREN.iter().all(|c| !flying.contains(c)),
                "frame {f}: a skipped level was requested ({flying:?})"
            );
            let vis = visible_tiles(&app);
            let root_up = vis.contains(&0);
            let all_leaves = leaves.iter().all(|l| vis.contains(l));
            let any_leaf = leaves.iter().any(|l| vis.contains(l));
            assert!(!(root_up && any_leaf), "frame {f}: overlap {vis:?}");
            painted |= root_up;
            if painted {
                assert!(root_up || all_leaves, "frame {f}: hole {vis:?}");
            }
            swapped |= all_leaves;
            // One leaf lands per frame.
            if let Some(&t) = flying.iter().find(|t| leaves.contains(t)) {
                land_tile(&mut app, t, vec![plain_prim(Default::default())]);
            }
        }
        assert!(swapped, "the leaves took over");
    }

    /// Finer tiles that landed and wait hidden for a swap count
    /// in the memory ledger. While new loads are halted the swap cannot
    /// complete, so with the skip rule on the waiting tiles stop refreshing
    /// their eviction clock and the grace window reclaims them; the tile above
    /// keeps painting. Without the halt they are kept for the swap.
    #[test]
    fn waiting_tiles_count_and_are_let_go_while_loads_are_halted() {
        let run = |halt: bool| {
            let mut app = despawn_test_app(Tiles3dConfig {
                grace_frames: 3,
                halt_new_loads: halt,
                ..test_config()
            });
            app.insert_resource(skip_policy(20.0, 1.0));
            let tree = synth_tree([100.0, 6.0, 0.0]);
            let missing_leaf = tiles_at_depth(&tree, 2)[0];
            install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            // Root and 15 leaves resident; the skipped children and one leaf not.
            unload(&mut app, CHILDREN.into_iter().chain([missing_leaf]));
            step(&mut app);
            step(&mut app);
            assert_eq!(visible_tiles(&app), vec![0], "the root paints");
            assert_eq!(ledger(&app), 16 * TEST_TILE_BYTES, "waiting tiles count");
            for _ in 0..10 {
                step(&mut app);
            }
            assert_eq!(visible_tiles(&app), vec![0], "still painting, no hole");
            ledger(&app)
        };
        assert_eq!(run(true), TEST_TILE_BYTES, "halted: only the root stays");
        assert_eq!(
            run(false),
            16 * TEST_TILE_BYTES,
            "loading: the wait is kept"
        );
    }

    /// Which clock the dolly test runs on.
    #[derive(Clone, Copy, PartialEq)]
    enum Clock {
        /// `Time<Real>` advanced by this step every frame.
        Real(Duration),
        /// `Time<Real>` present but never advancing.
        Stopped,
        /// No `Time<Real>` at all.
        Absent,
    }

    /// The fly-past scene: the synthetic set with root and children resident
    /// (the children paint) and the leaves not loaded, and a camera dollying
    /// toward it at 100 m/s for 0.3 s of real time with new loads halted,
    /// then one frame with loads allowed. Returns the leaves that went in
    /// flight in that frame. Off the view axis a leaf crosses the screen
    /// faster, so at 100 s minimum dwell the inner leaves load and the outer
    /// ones wait.
    ///
    /// `scale` builds the same world geometry two ways: a tree `scale` times
    /// larger, or the unit tree under an anchor scaled by `scale`
    /// (`scaled_anchor`). `every_other` moves the camera on every second frame
    /// only (twice as far); `move_set` moves the set with the camera.
    struct Dolly {
        clock: Clock,
        min_dwell_s: Option<f32>,
        every_other: bool,
        move_set: bool,
        scale: f64,
        scaled_anchor: bool,
        /// The last frame (the one with loads allowed) advances no real time.
        stall_last: bool,
    }

    impl Default for Dolly {
        fn default() -> Self {
            Dolly {
                clock: Clock::Real(Duration::from_millis(10)),
                min_dwell_s: Some(100.0),
                every_other: false,
                move_set: false,
                scale: 1.0,
                scaled_anchor: false,
                stall_last: false,
            }
        }
    }

    fn scaled_tree(mut tree: TileTree, s: f64) -> TileTree {
        for node in &mut tree.nodes {
            node.geometric_error *= s;
            if let traversal::WorldVolume::Sphere { center, radius } = &mut node.volume {
                *center *= s;
                *radius *= s;
            }
        }
        tree
    }

    fn dolly(o: Dolly) -> Vec<usize> {
        let mut app = despawn_test_app(Tiles3dConfig {
            halt_new_loads: true,
            ..test_config()
        });
        app.insert_resource(Tiles3dLoadPolicy {
            min_dwell_s: o.min_dwell_s,
            ..default()
        });
        if o.clock != Clock::Absent {
            app.insert_resource(Time::<Real>::default());
        }
        let tree_scale = if o.scaled_anchor { 1.0 } else { o.scale };
        let tree = scaled_tree(synth_tree([100.0, 6.0, 0.0]), tree_scale);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, _) = install_set(&mut app, tree, SetFrame::Anchored, Vec3::ZERO);
        unload(&mut app, leaves.iter().copied());
        let root = app.world().resource::<Tiles3dSets>().sets[0].root_entity;
        let anchor_scale = if o.scaled_anchor { o.scale } else { 1.0 };
        let step_s = match o.clock {
            Clock::Real(d) => d,
            _ => Duration::from_millis(10),
        };
        let frames = (Duration::from_millis(300).as_nanos() / step_s.as_nanos()) as u32;
        let speed = 100.0 * o.scale;
        for f in 0..=frames {
            let moved_frames = if o.every_other { f - f % 2 } else { f };
            let travelled = speed * (moved_frames as f64 * step_s.as_secs_f64());
            // Ends 600 (× scale) out, where the dolly started 30 m further.
            let z = (o.scale * 630.0 - travelled) as f32;
            move_camera(&mut app, cam, Vec3::new(0.0, 0.0, z));
            let set_z = if o.move_set { -(travelled as f32) } else { 0.0 };
            *app.world_mut().get_mut::<GlobalTransform>(root).unwrap() =
                GlobalTransform::from(Transform {
                    translation: Vec3::new(0.0, 0.0, set_z),
                    scale: Vec3::splat(anchor_scale as f32),
                    ..default()
                });
            if f == frames {
                set_halt(&mut app, false);
            }
            match o.clock {
                Clock::Real(d) => app
                    .world_mut()
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(if o.stall_last && f == frames {
                        Duration::ZERO
                    } else {
                        d
                    }),
                Clock::Stopped => app
                    .world_mut()
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(Duration::ZERO),
                Clock::Absent => {}
            }
            step(&mut app);
        }
        in_flight(&app)
    }

    /// The leaves of the synthetic tree that sit nearest the view axis of the
    /// dolly (|x| = 22.5), the ones that stay on screen longest.
    fn inner_leaves() -> Vec<usize> {
        let tree = synth_tree([100.0, 6.0, 0.0]);
        tiles_at_depth(&tree, 2)
            .into_iter()
            .filter(|&l| tree.nodes[l].volume.bounding_sphere().0.x.abs() < 30.0)
            .collect()
    }

    /// The camera speed is measured per second of real time over a
    /// window, so the same motion gives the same decision at 100 and 50
    /// frames per second, and with a camera that moves only every second
    /// frame (twice as far). The decision holds back the outer leaves only.
    #[test]
    fn fly_past_same_motion_same_decision_at_any_frame_rate() {
        let base = dolly(Dolly::default());
        assert_eq!(base, inner_leaves(), "inner leaves load, outer ones wait");
        let half_rate = dolly(Dolly {
            clock: Clock::Real(Duration::from_millis(20)),
            ..Dolly::default()
        });
        assert_eq!(half_rate, base);
        let every_other = dolly(Dolly {
            every_other: true,
            ..Dolly::default()
        });
        assert_eq!(every_other, base);
    }

    /// The filter works in the tileset's frame. The same world geometry
    /// built as a ten times larger tree or as the unit tree under an anchor
    /// scaled ten times gives the same decision, and a camera that moves with
    /// the tileset (following it) holds nothing back.
    #[test]
    fn fly_past_uses_the_tileset_frame() {
        let big_tree = dolly(Dolly {
            scale: 10.0,
            ..Dolly::default()
        });
        let big_anchor = dolly(Dolly {
            scale: 10.0,
            scaled_anchor: true,
            ..Dolly::default()
        });
        assert_eq!(big_tree, inner_leaves());
        assert_eq!(big_anchor, big_tree);
        let all = tiles_at_depth(&synth_tree([100.0, 6.0, 0.0]), 2);
        let following = dolly(Dolly {
            move_set: true,
            ..Dolly::default()
        });
        assert_eq!(following, all);
    }

    /// No `Time<Real>`, a clock that does not advance, and a minimum
    /// dwell that is zero, negative or not finite each leave the filter off:
    /// every leaf loads, as with no filter at all.
    #[test]
    fn fly_past_is_off_without_a_clock_or_with_nonsense_values() {
        let all = tiles_at_depth(&synth_tree([100.0, 6.0, 0.0]), 2);
        assert_eq!(
            dolly(Dolly {
                min_dwell_s: None,
                ..Dolly::default()
            }),
            all
        );
        for clock in [Clock::Absent, Clock::Stopped] {
            assert_eq!(
                dolly(Dolly {
                    clock,
                    ..Dolly::default()
                }),
                all
            );
        }
        for v in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                dolly(Dolly {
                    min_dwell_s: Some(v),
                    ..Dolly::default()
                }),
                all,
                "min_dwell_s {v}"
            );
        }
    }

    /// A one-frame jump of the camera holds loads back for
    /// one window at most, and a frame that holds a load back asks for the
    /// next frame (a reactive host would otherwise sleep with nothing in
    /// flight).
    #[test]
    fn a_camera_jump_holds_loads_back_for_one_window_and_keeps_frames_coming() {
        let mut app = despawn_test_app(test_config());
        app.insert_resource(Tiles3dLoadPolicy {
            min_dwell_s: Some(1000.0),
            ..default()
        });
        app.insert_resource(Time::<Real>::default());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        unload(&mut app, leaves.iter().copied());
        set_halt(&mut app, true);
        let tick = |app: &mut App| {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_millis(10));
            step(app);
        };
        // A still camera for 0.29 s; motion samples at 0, 0.1 and 0.2 s.
        for _ in 0..30 {
            tick(&mut app);
        }
        assert!(!redraw_requested(&app), "a settled frame asks for nothing");
        // At 0.3 s (a sample) the camera jumps 50 m sideways and stays.
        move_camera(&mut app, cam, Vec3::new(50.0, 0.0, 600.0));
        set_halt(&mut app, false);
        for f in 30..40 {
            tick(&mut app);
            assert!(in_flight(&app).is_empty(), "frame {f}: held back");
            assert!(redraw_requested(&app), "frame {f}: next frame asked for");
        }
        // At 0.4 s the next sample sees a still camera: everything starts.
        tick(&mut app);
        assert_eq!(in_flight(&app), leaves);
    }

    /// The filter never holds back the fill of an area that paints
    /// nothing, nor a tile that completes a swap a finer tile already waits
    /// for, and never aborts a load in flight. A plain refinement waits, also
    /// one under the fill of an empty area.
    #[test]
    fn fly_past_spares_empty_areas_and_waiting_swaps() {
        let mut app = despawn_test_app(Tiles3dConfig {
            halt_new_loads: true,
            ..test_config()
        });
        app.insert_resource(Tiles3dLoadPolicy {
            min_dwell_s: Some(1000.0),
            ..default()
        });
        app.insert_resource(Time::<Real>::default());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 630.0),
        );
        // No root. Quadrant 1: leaves not loaded (a plain refinement under a
        // painting child). Quadrant 6: three leaves loaded, one not (a waiting
        // swap). Quadrant 11: its child paints until the last frame, when it
        // is gone too, so the quadrant is a gap that paints nothing next to
        // children that stay on screen. Quadrant 16: one leaf already in
        // flight, three not.
        unload(
            &mut app,
            [0, 2, 3, 4, 5, 10, 12, 13, 14, 15, 17, 18, 19, 20],
        );
        app.world_mut().resource_mut::<Tiles3dSets>().sets[0].slots[17] = TileSlot::InFlight {
            generation: 1 << 41,
        };
        for f in 0..=30u32 {
            move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 630.0 - f as f32));
            if f == 30 {
                set_halt(&mut app, false);
                unload(&mut app, [11]);
            }
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_millis(10));
            step(&mut app);
        }
        assert_eq!(
            visible_tiles(&app),
            vec![1, 6, 16],
            "the other quadrants paint"
        );
        // 10 completes a swap, 11 is the Urgent fill of the gap, 17 was in
        // flight. The root is centred on the dolly's axis, so it never moves
        // on screen and loads too. The other leaves, 12-15 under the gap's
        // fill among them, are plain refinements: held back.
        assert_eq!(in_flight(&app), vec![0, 10, 11, 17]);
    }

    /// A slow constant orbit with both options on never starves an area,
    /// although the filter holds loads back on the way. Root and children are
    /// resident and the leaves are not when loads start (the motion was
    /// measured while they were halted). At 0.5 rad/s around a 600 m orbit a
    /// leaf drifts slowly across the view, and a 60 s minimum dwell holds it
    /// back at most phases of the orbit. Asserted on what is RENDERED, every
    /// frame: every quadrant shows the root, its child or all four of its
    /// leaves, and the final cut (the sixteen leaves) comes on screen and
    /// stays, later than without the filter (so loads were held back).
    #[test]
    fn slow_orbit_never_starves_an_area() {
        let run = |min_dwell_s: Option<f32>| -> u32 {
            let mut app = despawn_test_app(Tiles3dConfig {
                halt_new_loads: true,
                ..test_config()
            });
            app.insert_resource(Tiles3dLoadPolicy {
                skip_levels: Some(SkipLevels::default()),
                min_dwell_s,
            });
            app.insert_resource(Time::<Real>::default());
            let tree = synth_tree([100.0, 6.0, 0.0]);
            let leaves = tiles_at_depth(&tree, 2);
            let kids: Vec<Vec<usize>> = CHILDREN
                .iter()
                .map(|&c| tree.nodes[c].children.clone())
                .collect();
            let (_, cam, _) = install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            unload(&mut app, leaves.iter().copied());
            let mut full_at = None;
            for f in 0..1000u32 {
                if f == 30 {
                    set_halt(&mut app, false);
                }
                let a = 0.5 * f as f32 * 0.01; // 0.5 rad/s
                let pos = Vec3::new(600.0 * a.sin(), 0.0, 600.0 * a.cos());
                *app.world_mut().get_mut::<GlobalTransform>(cam).unwrap() = GlobalTransform::from(
                    Transform::from_translation(pos).looking_at(Vec3::ZERO, Vec3::Y),
                );
                app.world_mut()
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(Duration::from_millis(10));
                step(&mut app);
                let vis = visible_tiles(&app);
                for (q, &c) in CHILDREN.iter().enumerate() {
                    let covered = vis.contains(&0)
                        || vis.contains(&c)
                        || kids[q].iter().all(|l| vis.contains(l));
                    assert!(covered, "frame {f}: quadrant {c} paints nothing ({vis:?})");
                }
                if full_at.is_none() && vis == leaves {
                    full_at = Some(f);
                }
                land_all_in_flight(&mut app);
            }
            assert_eq!(visible_tiles(&app), leaves, "the final cut is on screen");
            full_at.expect("the final cut came on screen")
        };
        let free = run(None);
        let filtered = run(Some(60.0));
        assert!(
            filtered > free,
            "the filter held loads back: final cut at frame {filtered} vs {free}"
        );
    }

    /// New ground under a fast pan: the area paints nothing, so its Urgent
    /// fill (the root) starts at once, but the small tiles under it would
    /// leave the view before they land, so the filter holds them back.
    /// Without the filter they start in the same frame.
    #[test]
    fn fly_past_holds_back_the_fine_tiles_of_new_ground() {
        let run = |min_dwell_s: Option<f32>| {
            let mut app = despawn_test_app(Tiles3dConfig {
                halt_new_loads: true,
                ..test_config()
            });
            app.insert_resource(Tiles3dLoadPolicy {
                min_dwell_s,
                ..default()
            });
            app.insert_resource(Time::<Real>::default());
            let tree = synth_tree([100.0, 6.0, 0.0]);
            let n = tree.len();
            let (_, cam, _) = install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(-45.0, 0.0, 600.0),
            );
            unload(&mut app, 0..n);
            // 300 m/s sideways, 600 m out: a leaf crosses the view in ~1.6 s.
            for f in 0..=30u32 {
                move_camera(&mut app, cam, Vec3::new(-45.0 + 3.0 * f as f32, 0.0, 600.0));
                if f == 30 {
                    set_halt(&mut app, false);
                }
                app.world_mut()
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(Duration::from_millis(10));
                step(&mut app);
            }
            in_flight(&app)
        };
        let leaves = tiles_at_depth(&synth_tree([100.0, 6.0, 0.0]), 2);
        let held = run(Some(5.0));
        assert!(held.contains(&0), "the fill starts: {held:?}");
        assert!(
            held.iter().all(|t| !leaves.contains(t)),
            "the fine tiles wait: {held:?}"
        );
        let free = run(None);
        assert!(
            free.iter().any(|t| leaves.contains(t)),
            "without the filter they start: {free:?}"
        );
    }

    /// A gap next to tiles on screen (a leaf that is gone while its siblings
    /// show, and nothing above that could paint it) has no Urgent tile: the
    /// gap's own leaf is its fill, and the filter does not hold it back. The
    /// tile above it, a backstop for an area that still paints, waits.
    #[test]
    fn fly_past_spares_a_gap_next_to_tiles_on_screen() {
        let mut app = despawn_test_app(Tiles3dConfig {
            halt_new_loads: true,
            ..test_config()
        });
        app.insert_resource(Tiles3dLoadPolicy {
            min_dwell_s: Some(1000.0),
            ..default()
        });
        app.insert_resource(Time::<Real>::default());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let gap = tree.nodes[1].children[0];
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 630.0),
        );
        unload(&mut app, [0, 1]);
        for f in 0..=30u32 {
            move_camera(&mut app, cam, Vec3::new(0.0, 0.0, 630.0 - f as f32));
            if f == 30 {
                set_halt(&mut app, false);
                unload(&mut app, [gap]);
            }
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_millis(10));
            step(&mut app);
        }
        let flying = in_flight(&app);
        assert!(flying.contains(&gap), "the gap fills: {flying:?}");
        assert!(!flying.contains(&1), "the backstop waits: {flying:?}");
    }

    /// Zooming out with skip levels on, a spot below the new cut that paints
    /// nothing makes the protected tile (the new cut) its Urgent fill, since
    /// the skipped spot does not load for itself. The fly-past filter spares
    /// that fill, as it spares the spot's own load without skip levels.
    #[test]
    fn fly_past_spares_the_fill_of_a_spot_below_a_zoom_out() {
        let node = |parent, geometric_error, x| traversal::TileNode {
            parent,
            children: vec![],
            depth: u32::from(parent.is_some()),
            geometric_error,
            refine: schema::Refine::Replace,
            content_uri: Some("t.glb".into()),
            volume: traversal::WorldVolume::Sphere {
                center: DVec3::new(x, 0.0, 0.0),
                radius: if parent.is_some() { 5.0 } else { 10.0 },
            },
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        };
        let mut tree = TileTree::default();
        tree.nodes.push(node(None, 10.0, 0.0));
        tree.nodes.push(node(Some(0), 0.0, -5.0));
        tree.nodes.push(node(Some(0), 5.0, 5.0));
        tree.nodes[0].children = vec![1, 2];
        // 2 km out the root (SSE ~6.5 px) is the cut again; it refined last
        // frame and is not loaded. Tile 1 shows, tile 2 never loaded.
        let content = [
            TileContent::Pending,
            TileContent::Ready,
            TileContent::Pending,
        ];
        let history = History {
            rendered: vec![false, true, false],
            refined: vec![true, false, false],
        };
        let ready = TileSlot::Ready {
            entity: None,
            bytes: TEST_TILE_BYTES,
            cpu_bytes: TEST_TILE_BYTES,
            feature_bytes: 0,
        };
        let slots = [TileSlot::NotLoaded, ready, TileSlot::NotLoaded];
        let params = SelectParams {
            cam_pos: DVec3::new(0.0, 0.0, 2000.0),
            cam_forward: DVec3::NEG_Z,
            k_px: 1304.0,
            sse_threshold_px: traversal::DEFAULT_SSE_THRESHOLD_PX,
            detail_falloff_m: 0.0,
            cam_height_m: 0.0,
        };
        let in_flight = [false; 3];
        let levels = SkipLevels::default();
        let judged = |skip| {
            let sel = traversal::select_with(&tree, &content, &history, &|_| false, params, skip);
            let mut rendered = vec![false; 3];
            for &t in &sel.render {
                rendered[t] = true;
            }
            let exempt = fly_past_exempt(&tree, &rendered, &sel.touched, &slots, &sel.loads);
            sel.loads
                .iter()
                .map(|r| (r.tile, r.priority, exempt[r.tile]))
                .collect::<Vec<_>>()
        };
        let off = judged(None);
        assert!(
            off.iter().any(|&(t, _, exempt)| t == 2 && exempt),
            "without skip levels the spot loads, spared: {off:?}"
        );
        let on = judged(Some(traversal::SkipCtx::new(&levels, &in_flight)));
        assert!(
            on.iter().all(|&(t, _, _)| t == 0),
            "only the new cut loads: {on:?}"
        );
        assert!(
            on.iter()
                .any(|&(_, p, exempt)| p == traversal::Priority::Urgent && exempt),
            "the fill is Urgent and spared: {on:?}"
        );
    }

    /// With new loads halted for longer than the grace window while tiles
    /// wait hidden for a swap, then resumed, a rule that can never skip keeps
    /// and loads exactly what the default policy does.
    #[test]
    fn a_never_skipping_rule_keeps_what_the_default_keeps_while_halted() {
        let run = |policy: Tiles3dLoadPolicy| {
            let mut app = despawn_test_app(Tiles3dConfig {
                grace_frames: 3,
                halt_new_loads: true,
                ..test_config()
            });
            app.insert_resource(policy);
            let tree = synth_tree([100.0, 6.0, 0.0]);
            let missing_leaf = tiles_at_depth(&tree, 2)[0];
            install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            unload(&mut app, CHILDREN.into_iter().chain([missing_leaf]));
            let mut trace = Vec::new();
            for f in 0..10 {
                if f == 7 {
                    set_halt(&mut app, false);
                }
                step(&mut app);
                trace.push((in_flight(&app), visible_tiles(&app), ledger(&app)));
                land_all_in_flight(&mut app);
            }
            trace
        };
        let default = run(Tiles3dLoadPolicy::default());
        assert_eq!(default[6].2, 16 * TEST_TILE_BYTES, "the wait is kept");
        assert_eq!(run(skip_policy(1.0, 64.0)), default);
        assert_eq!(run(skip_policy(f64::NAN, 64.0)), default);
    }

    /// While new loads are halted, a load already in flight still lands, so
    /// the tiles that wait for the swap it completes are kept, and the swap
    /// shows when it lands.
    #[test]
    fn a_swap_with_a_load_in_flight_is_kept_while_loads_are_halted() {
        let mut app = despawn_test_app(Tiles3dConfig {
            grace_frames: 3,
            halt_new_loads: true,
            ..test_config()
        });
        app.insert_resource(skip_policy(20.0, 1.0));
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let last = leaves[0];
        install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        unload(&mut app, CHILDREN.into_iter().chain([last]));
        app.world_mut().resource_mut::<Tiles3dSets>().sets[0].slots[last] = TileSlot::InFlight {
            generation: 1 << 41,
        };
        for _ in 0..10 {
            step(&mut app);
        }
        assert_eq!(visible_tiles(&app), vec![0], "the root paints");
        assert_eq!(ledger(&app), 16 * TEST_TILE_BYTES, "the wait is kept");
        land_tile(&mut app, last, vec![plain_prim(Default::default())]);
        for _ in 0..3 {
            step(&mut app);
        }
        assert_eq!(visible_tiles(&app), leaves, "the swap completes");
    }

    /// The halt rule lets go only of tiles that wait under a rendered REPLACE
    /// tile.
    /// It keeps a Ready REPLACE tile between a rendered ADD tile and the
    /// rendered cut below it (an ancestor of the cut, kept for zoom-out), the
    /// ancestors of the cut where nothing above renders, and the finer tiles
    /// of an area that nothing paints.
    #[test]
    fn the_halt_rule_keeps_ancestors_of_the_cut_and_tiles_of_an_empty_area() {
        let app_for = |tree: TileTree| {
            let mut app = despawn_test_app(Tiles3dConfig {
                grace_frames: 3,
                halt_new_loads: true,
                ..test_config()
            });
            app.insert_resource(skip_policy(20.0, 1.0));
            install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            app
        };
        // An ADD root over REPLACE children, everything resident.
        let mut tree = synth_tree([100.0, 6.0, 0.0]);
        tree.nodes[0].refine = schema::Refine::Add;
        let mut app = app_for(tree);
        for _ in 0..10 {
            step(&mut app);
        }
        assert!(visible_tiles(&app).contains(&0), "the ADD root paints");
        assert_eq!(ledger(&app), 21 * TEST_TILE_BYTES, "nothing let go");

        // REPLACE with no root, and quadrant 1 a hole: child 1 and one of its
        // leaves not resident.
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let missing = tree.nodes[1].children[0];
        let mut app = app_for(tree);
        unload(&mut app, [0, 1, missing]);
        for _ in 0..10 {
            step(&mut app);
        }
        assert_eq!(ledger(&app), 18 * TEST_TILE_BYTES, "nothing let go");
    }

    /// A rendered ADD tile paints its own content, not the REPLACE area below
    /// it. Under an ADD root, a REPLACE child that does not paint (content
    /// free, or not loaded) with one leaf missing hides its three Ready
    /// leaves, and nothing paints their area. The halt rule keeps them, as it
    /// does where nothing above renders, so after the halt only what was
    /// missing loads, and the leaves show when it lands.
    #[test]
    fn the_halt_rule_keeps_waiting_tiles_under_a_rendered_add_tile() {
        let run = |content_free: bool| {
            let mut app = despawn_test_app(Tiles3dConfig {
                grace_frames: 3,
                halt_new_loads: true,
                ..test_config()
            });
            app.insert_resource(skip_policy(20.0, 1.0));
            let mut tree = synth_tree([100.0, 6.0, 0.0]);
            tree.nodes[0].refine = schema::Refine::Add;
            if content_free {
                tree.nodes[1].content_uri = None;
            }
            let leaves = tree.nodes[1].children.clone();
            install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(0.0, 0.0, 600.0),
            );
            unload(&mut app, [1, leaves[0]]);
            for _ in 0..10 {
                step(&mut app);
            }
            let vis = visible_tiles(&app);
            assert!(vis.contains(&0), "the ADD root paints");
            assert!(!leaves.iter().any(|l| vis.contains(l)), "the leaves wait");
            let halted = ledger(&app);
            set_halt(&mut app, false);
            let mut requested = Vec::new();
            for _ in 0..6 {
                step(&mut app);
                requested.extend(in_flight(&app));
                land_all_in_flight(&mut app);
            }
            requested.sort_unstable();
            requested.dedup();
            let vis = visible_tiles(&app);
            assert!(leaves.iter().all(|l| vis.contains(l)), "the leaves show");
            (halted, requested)
        };
        // Resident while halted: all but the child and the missing leaf.
        let kept = 19 * TEST_TILE_BYTES;
        let missing = synth_tree([100.0, 6.0, 0.0]).nodes[1].children[0];
        assert_eq!(run(true), (kept, vec![missing]), "content-free child");
        assert_eq!(run(false), (kept, vec![1, missing]), "child not loaded");
    }

    /// The halt rule lets go of a hidden tile only under a tile that paints
    /// its area: a rendered REPLACE tile, not a rendered ADD tile.
    #[test]
    fn the_halt_rule_lets_go_only_under_a_rendered_replace_tile() {
        let mut tree = synth_tree([100.0, 6.0, 0.0]);
        let n = tree.len();
        let slots = vec![
            TileSlot::Ready {
                entity: None,
                bytes: TEST_TILE_BYTES,
                cpu_bytes: TEST_TILE_BYTES,
                feature_bytes: 0,
            };
            n
        ];
        let let_go = |tree: &TileTree, rendered: &[usize]| {
            let mut r = vec![false; n];
            for &t in rendered {
                r[t] = true;
            }
            let go = halt_let_go(tree, &r, &slots);
            (0..n).filter(|&i| go[i]).collect::<Vec<_>>()
        };
        assert_eq!(
            let_go(&tree, &[0]),
            (1..n).collect::<Vec<_>>(),
            "REPLACE root"
        );
        tree.nodes[0].refine = schema::Refine::Add;
        assert_eq!(let_go(&tree, &[0]), Vec::<usize>::new(), "ADD root");
        assert_eq!(
            let_go(&tree, &[0, 1]),
            tree.nodes[1].children,
            "REPLACE child under the ADD root"
        );
    }

    /// The motion belongs to one camera. When another camera takes over the
    /// stream, its first window measures no motion yet, so its far pose is
    /// not a jump and nothing is held back.
    #[test]
    fn a_camera_switch_is_not_a_jump() {
        let mut app = despawn_test_app(Tiles3dConfig {
            halt_new_loads: true,
            ..test_config()
        });
        app.insert_resource(Tiles3dLoadPolicy {
            min_dwell_s: Some(1000.0),
            ..default()
        });
        app.insert_resource(Time::<Real>::default());
        let tree = synth_tree([100.0, 6.0, 0.0]);
        let leaves = tiles_at_depth(&tree, 2);
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(0.0, 0.0, 600.0),
        );
        unload(&mut app, leaves.iter().copied());
        let tick = |app: &mut App| {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_millis(10));
            step(app);
        };
        // A still camera for 0.29 s; motion samples at 0, 0.1 and 0.2 s.
        for _ in 0..30 {
            tick(&mut app);
        }
        // At 0.3 s (a sample) a second camera 50 m to the side takes over.
        app.world_mut().entity_mut(cam).remove::<Tiles3dCamera>();
        app.world_mut().spawn((
            Camera::default(),
            Projection::default(),
            Frustum::default(),
            GlobalTransform::from(Transform::from_translation(Vec3::new(50.0, 0.0, 600.0))),
            Tiles3dCamera,
        ));
        set_halt(&mut app, false);
        tick(&mut app);
        assert_eq!(in_flight(&app), leaves);
    }

    /// A frame whose real time did not advance judges nothing, even with a
    /// rate measured before it: every leaf starts.
    #[test]
    fn fly_past_is_off_in_a_frame_whose_clock_did_not_advance() {
        assert_eq!(
            dolly(Dolly {
                stall_last: true,
                ..Dolly::default()
            }),
            tiles_at_depth(&synth_tree([100.0, 6.0, 0.0]), 2)
        );
    }

    /// A REPLACE quadtree of `levels` levels around the origin: the root has
    /// radius 100 and geometric error 100, each level halves both, and the
    /// leaves have geometric error 0. Tiles are numbered root first, level by
    /// level.
    fn quad_tree(levels: u32) -> TileTree {
        let mut tree = TileTree::default();
        let mut level = vec![(None, DVec3::ZERO)];
        for depth in 0..levels {
            let radius = 100.0 / f64::from(1u32 << depth);
            let geometric_error = if depth + 1 == levels { 0.0 } else { radius };
            let mut next = Vec::new();
            for (parent, center) in level {
                let i = tree.nodes.len();
                tree.nodes.push(traversal::TileNode {
                    parent,
                    children: vec![],
                    depth,
                    geometric_error,
                    refine: schema::Refine::Replace,
                    content_uri: Some("t.glb".into()),
                    volume: traversal::WorldVolume::Sphere { center, radius },
                    world_from_content: DMat4::IDENTITY,
                    world_from_tile: DMat4::IDENTITY,
                });
                if let Some(p) = parent {
                    tree.nodes[p].children.push(i);
                }
                for (x, z) in [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)] {
                    next.push((Some(i), center + DVec3::new(x, 0.0, z) * radius));
                }
            }
            level = next;
        }
        tree
    }

    /// A fast pan over a deep tree whose intermediate levels are all missing.
    /// The traversal asks for every one of them Urgent, but where a tile above
    /// already paints, or a shallower load is the area's fill, they are
    /// ordinary fly-past candidates: held back while the camera pans, loaded
    /// once it stops. With the root painting, nothing starts during the pan;
    /// from a cold start only the root (the fill) starts.
    #[test]
    fn fly_past_holds_back_intermediate_levels_under_a_fill() {
        let run = |root_painted: bool, min_dwell_s: Option<f32>| {
            let mut app = despawn_test_app(Tiles3dConfig {
                halt_new_loads: true,
                ..test_config()
            });
            app.insert_resource(Tiles3dLoadPolicy {
                min_dwell_s,
                ..default()
            });
            app.insert_resource(Time::<Real>::default());
            let tree = quad_tree(4);
            let n = tree.len();
            let (_, cam, _) = install_set(
                &mut app,
                tree,
                SetFrame::Anchored,
                Vec3::new(-45.0, 0.0, 600.0),
            );
            unload(&mut app, usize::from(root_painted)..n);
            let tick = |app: &mut App| {
                app.world_mut()
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(Duration::from_millis(10));
                step(app);
            };
            // 300 m/s sideways, 600 m out: a tile crosses the view in ~2 s.
            for f in 0..=30u32 {
                move_camera(&mut app, cam, Vec3::new(-45.0 + 3.0 * f as f32, 0.0, 600.0));
                if f == 30 {
                    set_halt(&mut app, false);
                }
                tick(&mut app);
            }
            let during_pan = in_flight(&app);
            // The camera stops; whatever starts lands at once.
            let mut started = Vec::new();
            for _ in 0..100 {
                tick(&mut app);
                started.extend(in_flight(&app));
                land_all_in_flight(&mut app);
            }
            (during_pan, started, visible_tiles(&app))
        };
        let tree = quad_tree(4);
        let intermediate: Vec<usize> = [1, 2]
            .iter()
            .flat_map(|&d| tiles_at_depth(&tree, d))
            .collect();
        let leaves = tiles_at_depth(&tree, 3);

        let (pan, started, vis) = run(true, Some(5.0));
        assert_eq!(pan, Vec::<usize>::new(), "under the painted root all wait");
        assert!(
            intermediate.iter().all(|t| started.contains(t)),
            "once the camera stops they load: {started:?}"
        );
        assert_eq!(vis, leaves, "the final cut is on screen");

        let (pan, _, vis) = run(false, Some(5.0));
        assert_eq!(pan, vec![0], "from cold only the fill starts");
        assert_eq!(vis, leaves, "the final cut is on screen");

        let (pan, _, _) = run(true, None);
        assert!(
            pan.iter().any(|t| intermediate.contains(t)),
            "without the filter they start during the pan: {pan:?}"
        );
    }

    /// Under a rendered ADD root, a Ready REPLACE tile whose child is on
    /// screen is an ancestor of the cut, not a tile waiting for a swap, and
    /// the ADD root paints its own content, not the REPLACE area below it:
    /// the missing sibling of that child is the fill of a gap next to a tile
    /// on screen, spared as such. When the REPLACE tile is on screen and the
    /// child is Ready but hidden (the swap waits for its sibling), the
    /// sibling's load completes the swap and is spared.
    #[test]
    fn an_ancestor_of_the_cut_is_not_a_waiting_swap() {
        let node = |parent, geometric_error, refine, x, radius| traversal::TileNode {
            parent,
            children: vec![],
            depth: 0,
            geometric_error,
            refine,
            content_uri: Some("t.glb".into()),
            volume: traversal::WorldVolume::Sphere {
                center: DVec3::new(x, 0.0, 0.0),
                radius,
            },
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        };
        let mut tree = TileTree::default();
        tree.nodes
            .push(node(None, 100.0, schema::Refine::Add, 0.0, 20.0));
        tree.nodes
            .push(node(Some(0), 50.0, schema::Refine::Replace, 0.0, 10.0));
        tree.nodes
            .push(node(Some(1), 0.0, schema::Refine::Replace, -5.0, 5.0));
        tree.nodes
            .push(node(Some(1), 0.0, schema::Refine::Replace, 5.0, 5.0));
        tree.nodes[0].children = vec![1];
        tree.nodes[1].children = vec![2, 3];
        let content = [
            TileContent::Ready,
            TileContent::Ready,
            TileContent::Ready,
            TileContent::Pending,
        ];
        let ready = TileSlot::Ready {
            entity: None,
            bytes: TEST_TILE_BYTES,
            cpu_bytes: TEST_TILE_BYTES,
            feature_bytes: 0,
        };
        let slots = [ready, ready, ready, TileSlot::NotLoaded];
        let params = SelectParams {
            cam_pos: DVec3::new(0.0, 0.0, 100.0),
            cam_forward: DVec3::NEG_Z,
            k_px: 1304.0,
            sse_threshold_px: traversal::DEFAULT_SSE_THRESHOLD_PX,
            detail_falloff_m: 0.0,
            cam_height_m: 0.0,
        };
        let judged = |child_on_screen: bool| {
            let history = History {
                rendered: vec![true, !child_on_screen, child_on_screen, false],
                refined: vec![true, child_on_screen, false, false],
            };
            let sel = traversal::select(&tree, &content, &history, &|_| false, params);
            let mut rendered = vec![false; 4];
            for &t in &sel.render {
                rendered[t] = true;
            }
            let exempt = fly_past_exempt(&tree, &rendered, &sel.touched, &slots, &sel.loads);
            let loads: Vec<usize> = sel.loads.iter().map(|r| r.tile).collect();
            (sel.render, loads, exempt[3])
        };
        assert_eq!(judged(true), (vec![0, 2], vec![3], true), "a gap");
        assert_eq!(judged(false), (vec![0, 1], vec![3], true), "a swap");
    }

    /// A fast pan over the four-level quadtree with the root on screen and
    /// one child landed, hidden while it waits for its three siblings. The
    /// filter spares those siblings (they complete the swap) and holds back
    /// every finer level, which loads once the camera stops.
    #[test]
    fn fly_past_spares_only_the_siblings_of_a_waiting_tile() {
        let mut app = despawn_test_app(Tiles3dConfig {
            halt_new_loads: true,
            ..test_config()
        });
        app.insert_resource(Tiles3dLoadPolicy {
            min_dwell_s: Some(5.0),
            ..default()
        });
        app.insert_resource(Time::<Real>::default());
        let tree = quad_tree(4);
        let n = tree.len();
        let (_, cam, _) = install_set(
            &mut app,
            tree,
            SetFrame::Anchored,
            Vec3::new(-45.0, 0.0, 600.0),
        );
        unload(&mut app, 2..n);
        let tick = |app: &mut App| {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_millis(10));
            step(app);
        };
        // 300 m/s sideways, 600 m out, as in the test above.
        for f in 0..=30u32 {
            move_camera(&mut app, cam, Vec3::new(-45.0 + 3.0 * f as f32, 0.0, 600.0));
            if f == 30 {
                set_halt(&mut app, false);
            }
            tick(&mut app);
        }
        assert_eq!(visible_tiles(&app), vec![0], "child 1 waits hidden");
        assert_eq!(in_flight(&app), vec![2, 3, 4], "only its siblings start");
        let mut started = Vec::new();
        for _ in 0..100 {
            tick(&mut app);
            started.extend(in_flight(&app));
            land_all_in_flight(&mut app);
        }
        let tree = quad_tree(4);
        assert!(
            tiles_at_depth(&tree, 2).iter().all(|t| started.contains(t)),
            "once the camera stops the finer levels load: {started:?}"
        );
        assert_eq!(visible_tiles(&app), tiles_at_depth(&tree, 3));
    }
}
