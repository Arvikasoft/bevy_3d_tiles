//! Tile-tree model + the per-frame selection algorithm.
//!
//! cesium-native's documented algorithm, adapted to what the basemap streamer
//! already proved, generalized from quadtree arithmetic to tileset-defined
//! children:
//!
//! 1. DFS from the root; frustum-culled children are skipped.
//! 2. `sse = geometricError / max(distance_to_bounding_volume, ε) × k_px`.
//!    Camera **inside** the volume ⇒ distance 0 ⇒ refine — this is what kills
//!    the whole-file LOD degeneracy: the camera is inside the *root*
//!    but outside most *leaves*.
//! 3. `sse > threshold` → refine into the tileset's children; else render
//!    this tile. Leaves always render. The threshold is **distance-relaxed**
//!    (`threshold × (1 + dist/detail_falloff_m)`): far terrain stops
//!    subdividing so a grazing horizon view doesn't pull the whole visible
//!    hemisphere to full LOD (and graft+stream thousands of far subtrees).
//! 4. **Zoom-out protection**: a tile that refined last frame but isn't
//!    renderable yet keeps refining — its descendants stay visible until the
//!    coarser tile loads.
//! 5. **Kicking (zoom-in protection)**: a refined tile whose selected
//!    descendants are not all renderable *and* none rendered last frame
//!    renders itself instead; the descendants stay in the load queue.
//!    (Basemap solved this with per-quadrant masks; mesh tiles are opaque
//!    GLBs, so frame-history kicking is the general mechanism.)
//! 6. Load priorities — Urgent (camera inside volume), then Normal (current
//!    cut), then Preload (ancestors of the cut) — recomputed every frame; the
//!    scheduler in `lib.rs` diffs against in-flight requests and drops the
//!    ones that fell out of the cut.
//! 7. Optional skip levels ([`crate::SkipLevels`], via `select_with`):
//!    fewer intermediate REPLACE levels load on the way to the cut. Off, the
//!    pass is exactly [`select`].
//!
//! Everything here is pure data + math (no ECS, no IO) so the decision logic
//! is unit-tested without rendering.

use bevy::math::{DMat4, DVec3, DVec4};

use super::geo;
use super::schema::{self, Refine, VolumeKind};

/// Refine when a tile's screen-space error exceeds this many pixels.
/// CesiumJS's default `maximumScreenSpaceError` — the calibration baseline.
pub const DEFAULT_SSE_THRESHOLD_PX: f64 = 16.0;

/// Distances under this count as "camera inside the volume" → infinite SSE.
const INSIDE_EPS: f64 = 1e-9;

/// A bounding volume in **Bevy world space** (f64 — tileset frames can be
/// planetary-magnitude before f32 conversion at render time).
#[derive(Debug, Clone, Copy)]
pub enum WorldVolume {
    Sphere {
        center: DVec3,
        radius: f64,
    },
    /// Center + three half-axis vectors (orientation × half-extent).
    Obb {
        center: DVec3,
        half_axes: [DVec3; 3],
    },
}

impl WorldVolume {
    /// Distance from `p` to the volume surface; `0.0` when inside.
    pub fn distance_to(&self, p: DVec3) -> f64 {
        match self {
            WorldVolume::Sphere { center, radius } => (p - *center).length() - radius,
            WorldVolume::Obb { center, half_axes } => {
                // Project into the box frame, clamp, measure the residual.
                let d = p - *center;
                let mut closest = *center;
                for axis in half_axes {
                    let len = axis.length();
                    if len < 1e-12 {
                        continue;
                    }
                    let unit = *axis / len;
                    closest += unit * d.dot(unit).clamp(-len, len);
                }
                (p - closest).length()
            }
        }
        .max(0.0)
    }

    /// Enclosing sphere (for frustum culling).
    pub fn bounding_sphere(&self) -> (DVec3, f64) {
        match self {
            WorldVolume::Sphere { center, radius } => (*center, *radius),
            WorldVolume::Obb { center, half_axes } => {
                let r2: f64 = half_axes.iter().map(|a| a.length_squared()).sum();
                (*center, r2.sqrt())
            }
        }
    }

    fn transformed(&self, m: &DMat4) -> WorldVolume {
        match self {
            WorldVolume::Sphere { center, radius } => WorldVolume::Sphere {
                center: m.transform_point3(*center),
                radius: radius * max_scale(m),
            },
            WorldVolume::Obb { center, half_axes } => WorldVolume::Obb {
                center: m.transform_point3(*center),
                half_axes: half_axes.map(|a| m.transform_vector3(a)),
            },
        }
    }
}

/// Largest column scale of the 3×3 part — the factor a sphere radius grows by
/// under `m` (exact for uniform/rigid transforms, conservative otherwise).
pub fn max_scale(m: &DMat4) -> f64 {
    m.x_axis
        .truncate()
        .length()
        .max(m.y_axis.truncate().length())
        .max(m.z_axis.truncate().length())
}

/// 3D Tiles' tileset frame is right-handed **Z-up** (x east, y north, z up
/// for local-metres tilesets); Bevy is Y-up with north = −Z. Maps
/// `(x, y, z)_zup → (x, z, −y)_bevy`.
pub const ZUP_TO_BEVY: DMat4 = DMat4::from_cols(
    DVec4::new(1.0, 0.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, -1.0, 0.0),
    DVec4::new(0.0, 1.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 0.0, 1.0),
);

/// glTF content is Y-up; the 3D Tiles spec mandates rotating it into the
/// tileset's Z-up frame: `(x, y, z)_gltf → (x, −z, y)_zup`. Composed with
/// [`ZUP_TO_BEVY`] this is the identity — Y-up content renders directly in
/// Bevy when the tile transform chain is identity, by construction.
pub const YUP_TO_ZUP: DMat4 = DMat4::from_cols(
    DVec4::new(1.0, 0.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 1.0, 0.0),
    DVec4::new(0.0, -1.0, 0.0, 0.0),
    DVec4::new(0.0, 0.0, 0.0, 1.0),
);

/// Which frame a tile tree's coordinates live in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeFrame {
    /// Local-metres Z-up tileset (our tilers / the dev fixture): the build's
    /// `world_from_tileset` (usually [`ZUP_TO_BEVY`]) is final, placement
    /// rides the anchor entity. `region` volumes degrade to the parent's.
    Local,
    /// Georeferenced tileset (Google P3DT, national open data): tree
    /// coordinates are **ECEF** (EPSG:4978) f64; `region` volumes convert via
    /// [`geo::region_to_ecef_volume`]. Build with `world_from_tileset =
    /// identity`; the per-frame ENU placement happens in `drive_tiles3d`.
    Ecef,
}

/// One flattened tile. Index 0 is the root.
#[derive(Debug, Clone)]
pub struct TileNode {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// Tree depth (root = 0) — for debug/cut-composition reporting.
    pub depth: u32,
    pub geometric_error: f64,
    pub refine: Refine,
    pub content_uri: Option<String>,
    /// Bounding volume in the tree frame (tile transforms pre-composed;
    /// Bevy world space for [`TreeFrame::Local`], ECEF for [`TreeFrame::Ecef`]).
    pub volume: WorldVolume,
    /// Full content placement: `world_from_tileset × cumulative tile
    /// transforms × glTF-Y-up rotation`. The spawned tile entity's transform
    /// (for ECEF trees: composed against the ENU placement first, in f64).
    pub world_from_content: DMat4,
    /// Cumulative tile-frame transform WITHOUT the glTF rotation — the parent
    /// matrix external tileset roots compose under when grafted here.
    pub world_from_tile: DMat4,
}

/// Flattened tileset tree, ready for per-frame traversal.
#[derive(Debug, Clone, Default)]
pub struct TileTree {
    pub nodes: Vec<TileNode>,
}

impl TileTree {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Flatten a parsed tileset. `world_from_tileset` places the tileset's
    /// frame in Bevy world space (for local-metres tilesets at the project
    /// origin: [`ZUP_TO_BEVY`]; for [`TreeFrame::Ecef`] pass the identity —
    /// the tree stays in ECEF and placement happens per frame).
    pub fn build(
        tileset: &schema::Tileset,
        world_from_tileset: DMat4,
        frame: TreeFrame,
    ) -> Result<TileTree, String> {
        let mut tree = TileTree::default();
        build_node(
            &mut tree,
            &tileset.root,
            None,
            0,
            Refine::Replace,
            world_from_tileset,
            None,
            frame,
        )?;
        Ok(tree)
    }

    /// Graft an external tileset (a tile whose `content.uri` named another
    /// `tileset.json`) under node `at`: the external root becomes a child of
    /// `at`, composing under `at`'s cumulative transform and inheriting its
    /// refine, per the 3D Tiles external-tileset semantics. The caller clears
    /// `at`'s `content_uri` (the content was *consumed* by the graft).
    /// Returns the new child's index; every appended node sits at indices
    /// `>=` that value, so per-tile side arrays just resize.
    pub fn graft(
        &mut self,
        at: usize,
        external: &schema::Tileset,
        frame: TreeFrame,
    ) -> Result<usize, String> {
        let parent_world = self.nodes[at].world_from_tile;
        let inherited_refine = self.nodes[at].refine;
        let parent_volume = Some(self.nodes[at].volume);
        let depth = self.nodes[at].depth + 1;
        let idx = build_node(
            self,
            &external.root,
            Some(at),
            depth,
            inherited_refine,
            parent_world,
            parent_volume,
            frame,
        )?;
        self.nodes[at].children.push(idx);
        Ok(idx)
    }

    /// Compact the tree to the nodes flagged `true` in `keep`, in place,
    /// returning the old→new index map (`usize::MAX` for a pruned node).
    ///
    /// `keep` MUST be ancestor-closed: every kept node's parent is kept. The
    /// compactor prunes whole subtrees (rooted at a grafted child), which
    /// guarantees this — `debug_assert`ed here. Per-tile side arrays the caller
    /// holds outside the tree (slots, last_touched, …) must be gathered with the
    /// SAME mask so their indices stay aligned with `nodes` afterwards.
    pub fn retain(&mut self, keep: &[bool]) -> Vec<usize> {
        let n = self.nodes.len();
        debug_assert_eq!(keep.len(), n);
        let mut new_index = vec![usize::MAX; n];
        let mut next = 0;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                new_index[i] = next;
                next += 1;
            }
        }
        if next == n {
            return new_index; // nothing pruned — leave `nodes` untouched
        }
        let old = std::mem::take(&mut self.nodes);
        let mut compacted = Vec::with_capacity(next);
        for (i, mut node) in old.into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            if let Some(p) = node.parent {
                debug_assert!(keep[p], "retain: kept node {i} has a pruned parent {p}");
                node.parent = Some(new_index[p]);
            }
            node.children.retain(|c| keep[*c]);
            for c in &mut node.children {
                *c = new_index[*c];
            }
            compacted.push(node);
        }
        self.nodes = compacted;
        new_index
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    tree: &mut TileTree,
    tile: &schema::Tile,
    parent: Option<usize>,
    depth: u32,
    inherited_refine: Refine,
    parent_world: DMat4,
    parent_volume: Option<WorldVolume>,
    frame: TreeFrame,
) -> Result<usize, String> {
    // The tile's own transform applies to its bounding volume AND content,
    // and composes down the tree (3D Tiles §"tile transforms").
    let local = tile
        .transform
        .map(|t| DMat4::from_cols_array(&t))
        .unwrap_or(DMat4::IDENTITY);
    let world = parent_world * local;

    let volume = match tile.bounding_volume.kind() {
        Some(VolumeKind::Sphere([cx, cy, cz, r])) => WorldVolume::Sphere {
            center: DVec3::new(cx, cy, cz),
            radius: r,
        }
        .transformed(&world),
        Some(VolumeKind::Box(b)) => WorldVolume::Obb {
            center: DVec3::new(b[0], b[1], b[2]),
            half_axes: [
                DVec3::new(b[3], b[4], b[5]),
                DVec3::new(b[6], b[7], b[8]),
                DVec3::new(b[9], b[10], b[11]),
            ],
        }
        .transformed(&world),
        // Regions are EPSG:4979 absolutes — per spec they are NOT affected
        // by tile transforms, so the conversion ignores `world`.
        Some(VolumeKind::Region(r)) if frame == TreeFrame::Ecef => geo::region_to_ecef_volume(&r),
        Some(VolumeKind::Region(_)) | None => {
            // A region volume in a LOCAL tree has no defined placement (our
            // tilers never emit them); it (or a missing volume) degrades to
            // the parent's, keeping the tree traversable. The root has no
            // parent to inherit.
            parent_volume.ok_or_else(|| {
                "root bounding volume must be box or sphere in a local-frame tileset \
                 (regions need the georeferenced ECEF path)"
                    .to_string()
            })?
        }
    };

    let refine = tile.refine.unwrap_or(inherited_refine);
    let idx = tree.nodes.len();
    tree.nodes.push(TileNode {
        parent,
        children: Vec::new(),
        depth,
        geometric_error: tile.geometric_error,
        refine,
        content_uri: tile.content.as_ref().map(|c| c.uri.clone()),
        volume,
        world_from_content: world * YUP_TO_ZUP,
        world_from_tile: world,
    });

    let mut children = Vec::with_capacity(tile.children.len());
    for child in &tile.children {
        children.push(build_node(
            tree,
            child,
            Some(idx),
            depth + 1,
            refine,
            world,
            Some(volume),
            frame,
        )?);
    }
    tree.nodes[idx].children = children;
    Ok(idx)
}

// ── Per-frame selection ──────────────────────────────────────────────────────

/// Camera-derived parameters for one selection pass.
#[derive(Debug, Clone, Copy)]
pub struct SelectParams {
    pub cam_pos: DVec3,
    /// Unit view direction (screen-center load-priority weighting).
    pub cam_forward: DVec3,
    /// Pinhole focal length in pixels: `viewport_h / (2·tan(fovy/2))`.
    pub k_px: f64,
    /// Refine while `sse > threshold` (px).
    pub sse_threshold_px: f64,
    /// Distance-relaxed detail falloff (metres). The effective refine threshold
    /// grows with how far the tile sits BEYOND the camera's own height —
    /// `threshold × (1 + max(0, dist − cam_height_m) / detail_falloff_m)` — so
    /// terrain toward the horizon stops subdividing instead of pulling the whole
    /// visible hemisphere to full LOD (the live P3DT "tilt → 98 k-tile tree"
    /// finding), while the tile directly under a high top-down view stays sharp
    /// (its `dist ≈ cam_height_m`, so it keeps the base threshold). `0` disables.
    pub detail_falloff_m: f64,
    /// Camera height above the planet surface (metres) for globe sets — the
    /// reference distance the falloff measures FROM, so altitude alone never
    /// coarsens the view (only reaching toward the horizon does). `0` for
    /// non-globe sets, where the falloff measures raw distance as before.
    pub cam_height_m: f64,
}

/// Screen-space error of a tile with geometric error `ge` at `dist` metres.
/// `f64::INFINITY` when the camera is inside the volume (`dist ≈ 0`).
pub fn screen_space_error(ge: f64, dist: f64, k_px: f64) -> f64 {
    if dist <= INSIDE_EPS {
        f64::INFINITY
    } else {
        ge * k_px / dist
    }
}

/// Load-priority tiers, highest first. `Ord`: `Urgent < Descend < Normal <
/// Preload` so an ascending sort puts the most important requests first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    /// Camera inside the tile's bounding volume.
    Urgent,
    /// Refinement frontier: a childless tile the camera still wants finer than.
    /// Loading it either grafts a deeper subtree (descending toward sharp) or
    /// paints the best-available coarse content there — so ranking it above
    /// settled `Normal` content makes the view reach target LOD before the
    /// periphery fills (faster "my view is sharp" at startup).
    Descend,
    /// In the current render cut at its chosen LOD.
    Normal,
    /// Ancestors of the cut — zoom-out insurance, loaded when idle.
    Preload,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadRequest {
    pub tile: usize,
    pub priority: Priority,
    /// Tie-break within a tier: distance weighted toward screen center
    /// (smaller = sooner).
    pub key: f64,
}

/// Result of one selection pass.
#[derive(Debug, Default)]
pub struct Selection {
    /// Tiles whose content should be visible this frame.
    pub render: Vec<usize>,
    /// Wanted content loads, sorted by `(priority, key)`. Includes tiles
    /// already in flight — the scheduler diffs; anything in flight but NOT
    /// here has fallen out of the cut and gets cancelled.
    pub loads: Vec<LoadRequest>,
    /// Tiles that refined this frame (input history for the next pass).
    pub refined: Vec<bool>,
    /// Tiles that are part of this frame's wanted set (render ∪ loads ∪
    /// traversed interior) — the eviction grace clock resets for these.
    pub touched: Vec<bool>,
    /// Whether the root subtree painted its whole footprint. `false` ⇒ a
    /// genuine traversal HOLE: some on-screen area has no Ready tile to render
    /// (vs. a render-side problem where `covered` is true but pixels are wrong).
    pub covered: bool,
}

/// Frame history needed by zoom-out protection + kicking.
#[derive(Debug, Clone, Default)]
pub struct History {
    pub rendered: Vec<bool>,
    pub refined: Vec<bool>,
}

impl History {
    pub fn resize(&mut self, n: usize) {
        self.rendered.resize(n, false);
        self.refined.resize(n, false);
    }

    /// Roll a selection into the history for the next frame.
    pub fn absorb(&mut self, sel: &Selection, n: usize) {
        self.rendered.clear();
        self.rendered.resize(n, false);
        for &t in &sel.render {
            self.rendered[t] = true;
        }
        self.refined = sel.refined.clone();
    }
}

/// Per-tile content readiness, as the traversal sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileContent {
    /// No content URI — an interior/grouping tile; nothing to load or draw.
    None,
    /// Content exists but isn't displayable yet (not requested or in flight).
    Pending,
    /// Content decoded + spawned; can be made visible this frame.
    Ready,
    /// Terminal decode/fetch failure — never displayable, never re-queued.
    Failed,
}

impl TileContent {
    /// "Nothing further to wait for": ready, content-free, or terminally
    /// failed. The coverage test for kicking.
    fn settled(self) -> bool {
        !matches!(self, TileContent::Pending)
    }

    fn loadable(self) -> bool {
        matches!(self, TileContent::Pending)
    }
}

/// The skip-levels rule for one selection pass ([`crate::SkipLevels`], with
/// its values made safe).
///
/// With it, a REPLACE tile's content is requested only when the tile is
/// *eligible*. Every tile that holds content for its subtree (Ready, in
/// flight, or Pending and eligible) is the *anchor* of the tiles below it;
/// content-free tiles pass the anchor through. A content tile is eligible when
/// any of these holds:
///
/// * its load is in flight (a running load is never dropped by the rule);
/// * it is ADD-refined (its content is part of the final picture);
/// * it has no anchor, or the anchor's geometric error is at least
///   `min_ratio` times its own ("enough finer");
/// * it is not below the cut (no ancestor refines only for zoom-out
///   protection), and it is in the present cut (it stops refining, or it is
///   the zoom-out-protected tile itself) or in the coarse base: the cut that
///   `base_factor` times the refine threshold selects, found from the root
///   down while no content tile above has stopped at that threshold.
///
/// An area that paints nothing still loads its shallowest tile Urgent, as
/// without the rule: a skipped tile that would have been the Urgent fill is
/// carried up as a *deferred fill* until a shallower tile takes the request or
/// the area turns out to be painted (a Ready REPLACE tile swaps in; an ADD
/// tile paints only its own content), and below the cut the protected tile
/// takes it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SkipCtx<'a> {
    /// NaN or at most 1: the ratio test never skips.
    min_ratio: f64,
    /// At least 1.
    base_factor: f64,
    /// `in_flight[i]`: tile `i`'s content is being fetched now.
    in_flight: &'a [bool],
}

impl<'a> SkipCtx<'a> {
    pub(crate) fn new(levels: &crate::api::SkipLevels, in_flight: &'a [bool]) -> Self {
        Self {
            // Kept as is: NaN, below 1 and 1 all compare so that nothing is
            // skipped (see `eligible`).
            min_ratio: levels.min_ratio,
            // NaN and values below 1 count as 1 (`>=` is false for NaN).
            base_factor: if levels.base_factor >= 1.0 {
                levels.base_factor
            } else {
                1.0
            },
            in_flight,
        }
    }
}

/// What the skip rule carries down one path of the DFS.
#[derive(Debug, Clone, Copy)]
struct PathState {
    /// Geometric error of the nearest ancestor that holds content for its
    /// subtree (Ready, in flight, or Pending and eligible).
    anchor_ge: Option<f64>,
    /// No content tile above stops at `base_factor × threshold` yet.
    coarse_open: bool,
    /// Some ancestor refines only for zoom-out protection.
    below_cut: bool,
}

/// Per-pass scratch of the skip rule.
struct SkipScratch {
    /// Per tile: whether its content may be requested (set for every visited
    /// content tile; read by the Preload pass).
    eligible: Vec<bool>,
    /// Deferred fills: skipped tiles that are the shallowest loadable tile of
    /// an area that paints nothing so far.
    deferred: Vec<usize>,
}

struct Ctx<'a, F: Fn(usize) -> bool> {
    tree: &'a TileTree,
    content: &'a [TileContent],
    history: &'a History,
    culled: &'a F,
    params: SelectParams,
    skip: Option<SkipCtx<'a>>,
}

struct VisitOut {
    /// The subtree paints its whole footprint (or has nothing to paint).
    covered: bool,
    /// Some tile of the selected subtree cut was rendered last frame.
    any_rendered_last: bool,
}

/// Run one selection pass. `content[i]` mirrors `tree.nodes[i]`;
/// `culled(i)` = tile `i`'s bounding sphere is outside the frustum.
pub fn select<F: Fn(usize) -> bool>(
    tree: &TileTree,
    content: &[TileContent],
    history: &History,
    culled: &F,
    params: SelectParams,
) -> Selection {
    select_with(tree, content, history, culled, params, None)
}

/// [`select`], with the skip-levels rule when `skip` is `Some`. `None` is
/// exactly [`select`].
pub(crate) fn select_with<F: Fn(usize) -> bool>(
    tree: &TileTree,
    content: &[TileContent],
    history: &History,
    culled: &F,
    params: SelectParams,
    skip: Option<SkipCtx<'_>>,
) -> Selection {
    let n = tree.nodes.len();
    debug_assert_eq!(content.len(), n);
    let mut sel = Selection {
        render: Vec::new(),
        loads: Vec::new(),
        refined: vec![false; n],
        touched: vec![false; n],
        covered: false,
    };
    if n == 0 {
        return sel;
    }
    let ctx = Ctx {
        tree,
        content,
        history,
        culled,
        params,
        skip,
    };
    let mut scratch = SkipScratch {
        eligible: if skip.is_some() {
            vec![false; n]
        } else {
            Vec::new()
        },
        deferred: Vec::new(),
    };
    let root_path = PathState {
        anchor_ge: None,
        coarse_open: true,
        below_cut: false,
    };
    sel.covered = visit(&ctx, 0, &mut sel, root_path, &mut scratch).covered;
    // Deferred fills nothing shallower took: the top of the tree paints
    // nothing there, so they load Urgent, as without the rule.
    for t in std::mem::take(&mut scratch.deferred) {
        push_urgent(&ctx, &mut sel, t);
    }

    // Preload tier: ancestors of the rendered cut that have unloaded content.
    // REPLACE refinement means a loaded ancestor gives instant zoom-out (and a
    // kick target) — basemap's "ancestors trickle in last" tier, generalized.
    // EVERY ancestor is marked touched (not just loadable ones): a READY
    // parent chain must stay resident, or kicks land on a much coarser
    // ancestor and the view collapses several levels while children stream.
    let mut queued = vec![false; n];
    for req in &sel.loads {
        queued[req.tile] = true;
    }
    for i in 0..sel.render.len() {
        let mut at = tree.nodes[sel.render[i]].parent;
        while let Some(p) = at {
            sel.touched[p] = true;
            // With the skip rule, only the levels it keeps are preloaded.
            if ctx.content[p].loadable() && !queued[p] && (skip.is_none() || scratch.eligible[p]) {
                queued[p] = true;
                let dist = tree.nodes[p].volume.distance_to(params.cam_pos);
                sel.loads.push(LoadRequest {
                    tile: p,
                    priority: Priority::Preload,
                    key: load_key(&ctx, p, dist),
                });
            }
            at = tree.nodes[p].parent;
        }
    }

    sel.loads.sort_by(|a, b| {
        (a.priority, a.key)
            .partial_cmp(&(b.priority, b.key))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    sel
}

/// Priority tie-break key: distance, weighted away from the screen edge —
/// `dist × (2 − cos θ)` where θ is the angle off the view axis. Center tiles
/// load first among equals. When the camera is within the tile's
/// bounding sphere the center direction says nothing about where its geometry
/// is on screen (a screen-filling tile can have its center behind the camera),
/// so the malus is floored there — otherwise such tiles starve in the queue
/// and the coarse parent stays rendered at exactly those view angles.
fn load_key<F: Fn(usize) -> bool>(ctx: &Ctx<'_, F>, tile: usize, dist: f64) -> f64 {
    let (center, radius) = ctx.tree.nodes[tile].volume.bounding_sphere();
    let to = center - ctx.params.cam_pos;
    let cos = if to.length_squared() <= (radius * radius).max(1e-12) {
        1.0
    } else {
        to.normalize().dot(ctx.params.cam_forward).clamp(-1.0, 1.0)
    };
    dist * (2.0 - cos)
}

fn push_load<F: Fn(usize) -> bool>(ctx: &Ctx<'_, F>, sel: &mut Selection, tile: usize, dist: f64) {
    if ctx.content[tile].loadable() {
        let priority = if dist <= INSIDE_EPS {
            Priority::Urgent
        } else {
            Priority::Normal
        };
        sel.loads.push(LoadRequest {
            tile,
            priority,
            key: load_key(ctx, tile, dist),
        });
    }
}

/// The kick fallback's request: Urgent, at the visit's (height-floored)
/// distance.
fn push_urgent<F: Fn(usize) -> bool>(ctx: &Ctx<'_, F>, sel: &mut Selection, tile: usize) {
    let dist = ctx.tree.nodes[tile]
        .volume
        .distance_to(ctx.params.cam_pos)
        .max(ctx.params.cam_height_m);
    sel.loads.push(LoadRequest {
        tile,
        priority: Priority::Urgent,
        key: load_key(ctx, tile, dist),
    });
}

/// Whether content tile `i` may be requested under the skip rule (see
/// [`SkipCtx`]). `in_cut`: the tile stops refining here, or it is the
/// zoom-out-protected tile itself.
fn eligible<F: Fn(usize) -> bool>(
    ctx: &Ctx<'_, F>,
    skip: &SkipCtx<'_>,
    i: usize,
    path: PathState,
    in_cut: bool,
    base_stop: bool,
) -> bool {
    let node = &ctx.tree.nodes[i];
    if skip.in_flight[i] || node.refine == Refine::Add {
        return true;
    }
    // `a < ratio × ge` is false for NaN on either side, so bad data never
    // skips, and neither does a ratio of 1 or less.
    let skipped_by_ratio = path
        .anchor_ge
        .is_some_and(|a| skip.min_ratio > 1.0 && a < skip.min_ratio * node.geometric_error);
    if !skipped_by_ratio {
        return true;
    }
    !path.below_cut && (in_cut || (path.coarse_open && base_stop))
}

fn visit<F: Fn(usize) -> bool>(
    ctx: &Ctx<'_, F>,
    i: usize,
    sel: &mut Selection,
    path: PathState,
    scratch: &mut SkipScratch,
) -> VisitOut {
    let node = &ctx.tree.nodes[i];
    sel.touched[i] = true;

    // Floor the SSE distance at the camera's height above the ground. A coarse
    // ground tile's bounding box is TALL (its big geometric error inflates the
    // vertical extent), so at 10-15 km the camera sits INSIDE it ⇒
    // `distance_to` returns 0 ⇒ infinite SSE ⇒ the tile is forced to refine
    // into street-level children that (rightly) aren't loaded from that height
    // ⇒ a permanent hole right under the camera (the live "tiles below vanish
    // in the 10-15 km band" finding). But the tile's CONTENT is the ground,
    // ~cam_height below, so the real viewing distance is never less than that —
    // flooring there caps the nadir at an altitude-appropriate LOD that IS
    // loaded, so it renders instead of holing. `cam_height_m == 0` for non-globe
    // sets ⇒ no change (genuine camera-inside still gives infinite SSE).
    let dist = node
        .volume
        .distance_to(ctx.params.cam_pos)
        .max(ctx.params.cam_height_m);
    let sse = screen_space_error(node.geometric_error, dist, ctx.params.k_px);

    // Distance-relaxed refine threshold: detail falls off with distance so a
    // grazing horizon view doesn't refine the whole visible hemisphere to full
    // LOD (and then graft+stream thousands of far subtrees it can't keep up
    // with). Near tiles (`dist ≪ falloff`) keep the base threshold; far tiles
    // need a proportionally larger error to subdivide, so the cut — and the
    // descent that triggers grafting — stays bounded to roughly the near view.
    // (`dist` is floored at the camera height above, so a high top-down view
    // refines to an altitude-appropriate level under the camera, never infinitely.)
    let threshold = if ctx.params.detail_falloff_m > 0.0 {
        // Measure the falloff from the camera's HEIGHT, not its position: the
        // tile right under a high top-down view has `dist ≈ cam_height_m` ⇒
        // `extra ≈ 0` ⇒ base threshold (stays sharp), while tiles reaching
        // toward the horizon (`dist ≫ height`) relax and stop subdividing.
        let extra = (dist - ctx.params.cam_height_m).max(0.0);
        ctx.params.sse_threshold_px * (1.0 + extra / ctx.params.detail_falloff_m)
    } else {
        ctx.params.sse_threshold_px
    };

    // Contentless tiles with children ALWAYS refine — there is nothing to
    // render at this level (structural interiors, and tiles whose external
    // tileset was grafted away), so stopping per SSE would paint a hole.
    // (Distance falloff can't stop here, but the content-bearing parent that
    // led here was already distance-gated, so far interiors are never reached.)
    let mut wants_refine =
        !node.children.is_empty() && (sse > threshold || node.content_uri.is_none());
    // Zoom-out protection: this tile became the desired cut but its
    // content isn't here yet — keep refining (descendants stay visible) while
    // the coarser content loads.
    let protected = !wants_refine
        && !node.children.is_empty()
        && ctx.history.refined[i]
        && !ctx.content[i].settled();
    // Skip rule (off: every tile may load). Only content tiles are judged.
    let elig = match &ctx.skip {
        Some(skip) if ctx.content[i] != TileContent::None => {
            let base_stop = node.children.is_empty() || sse <= skip.base_factor * threshold;
            let e = eligible(ctx, skip, i, path, !wants_refine, base_stop);
            scratch.eligible[i] = e;
            e
        }
        _ => true,
    };
    if protected {
        wants_refine = true;
        if elig {
            push_load(ctx, sel, i, dist);
        }
    }

    if !wants_refine {
        // Render this tile (leaves always land here).
        if elig {
            push_load(ctx, sel, i, dist);
        } else if ctx.content[i].loadable() {
            // Only below the cut (the cut itself is always eligible): an
            // unpainted spot there makes the protected tile load Urgent.
            scratch.deferred.push(i);
        }
        // Refinement frontier: a childless tile the camera still wants finer
        // than is the edge we descend from. Upgrade its load to `Descend` so
        // the tree extends toward the view (and the nearest detail paints)
        // before slots go to already-good-enough content elsewhere.
        if node.children.is_empty()
            && sse > threshold
            && let Some(req) = sel.loads.last_mut()
            && req.tile == i
            && req.priority == Priority::Normal
        {
            req.priority = Priority::Descend;
        }
        if ctx.content[i] == TileContent::Ready {
            sel.render.push(i);
        }
        return VisitOut {
            covered: ctx.content[i].settled(),
            any_rendered_last: ctx.history.rendered[i],
        };
    }

    sel.refined[i] = true;

    // What the skip rule hands the children: this tile anchors them when it
    // holds content for its subtree; content-free tiles pass everything on.
    let child_path = match &ctx.skip {
        None => path,
        Some(skip) => {
            let holds = match ctx.content[i] {
                TileContent::Ready => true,
                TileContent::Pending => elig,
                TileContent::None | TileContent::Failed => false,
            };
            PathState {
                anchor_ge: if holds {
                    Some(node.geometric_error)
                } else {
                    path.anchor_ge
                },
                coarse_open: path.coarse_open
                    && (ctx.content[i] == TileContent::None || sse > skip.base_factor * threshold),
                below_cut: path.below_cut || protected,
            }
        }
    };
    // Deferred fills of this subtree sit above this mark.
    let mark = scratch.deferred.len();

    if node.refine == Refine::Add {
        // Additive refinement: the parent renders alongside its children —
        // no replacement, so no kicking either.
        push_load(ctx, sel, i, dist);
        if ctx.content[i] == TileContent::Ready {
            sel.render.push(i);
        }
        let mut any_last = ctx.history.rendered[i];
        for &c in &node.children {
            if (ctx.culled)(c) {
                continue;
            }
            any_last |= visit(ctx, c, sel, child_path, scratch).any_rendered_last;
        }
        // An ADD tile paints its own content, not the REPLACE area below it,
        // Ready or not, so the fills climb on.
        return VisitOut {
            covered: ctx.content[i].settled(),
            any_rendered_last: any_last,
        };
    }

    // REPLACE refinement.
    let checkpoint = sel.render.len();
    let mut all_covered = true;
    let mut any_last = false;
    for &c in &node.children {
        if (ctx.culled)(c) {
            continue;
        }
        let v = visit(ctx, c, sel, child_path, scratch);
        all_covered &= v.covered;
        any_last |= v.any_rendered_last;
    }
    // Below the cut no fill loads for itself: an unpainted spot there makes
    // the protected tile (the new cut) load Urgent instead.
    if protected && !path.below_cut && scratch.deferred.len() > mark {
        scratch.deferred.truncate(mark);
        push_urgent(ctx, sel, i);
    }
    if all_covered {
        return VisitOut {
            covered: true,
            any_rendered_last: any_last,
        };
    }
    // Some selected descendant isn't paintable yet. Resolution ORDER is
    // load-bearing (each clause earned by a live-P3DT regression):
    //
    // 1. Some of this subtree's FINER level was on screen last frame → KEEP
    //    IT. Hold the ready children that are already showing and let the
    //    pending siblings stream into a transient gap; this tile is queued as
    //    a backstop but NOT rendered, so coarse photogrammetry never overlaps
    //    the fine it would occlude. This is the "don't unload what the user is
    //    already looking at" rule — and because it returns *covered*, one
    //    freshly-grafted pending tile can no longer cascade up through the
    //    contentless graft-interiors and collapse every on-screen sibling to
    //    coarse (the live "spin → everything blinks coarse" finding). MUST run
    //    before the atomic swap, or a Ready ancestor wins and wipes the cut.
    if any_last {
        if elig {
            push_load(ctx, sel, i, dist);
        }
        // The gap paints nothing: its deferred fills load Urgent, as their
        // own kick would without the skip rule. Below the cut they climb to
        // the protected tile instead.
        if !path.below_cut {
            for t in scratch.deferred.split_off(mark) {
                push_urgent(ctx, sel, t);
            }
        }
        return VisitOut {
            covered: true,
            any_rendered_last: true,
        };
    }
    // 2. Nothing finer has ever shown here (initial load, or zoom-in from this
    //    coarse tile) and it's renderable → ATOMIC SWAP: paint this tile's own
    //    content in place of the partial cut below. Coarse-first, never an
    //    overlap (coarse sits ABOVE fine and occludes it), never a hole.
    if ctx.content[i] == TileContent::Ready {
        sel.render.truncate(checkpoint);
        sel.render.push(i);
        scratch.deferred.truncate(mark); // painted
        return VisitOut {
            covered: true,
            any_rendered_last: ctx.history.rendered[i],
        };
    }
    // 3. Nothing finer shown AND nothing to swap to (contentless/pending):
    //    drop the partial selections and report uncovered so the nearest READY
    //    ancestor paints the whole footprint coarse-first. Load the fallback
    //    URGENTLY: this is a genuine HOLE (no Ready ancestor covers here yet),
    //    and the worst case is right under the camera, where the nadir refines
    //    hardest and its fine children stream slowest. At Normal priority the
    //    coarse backdrop queued behind all that fine detail and the gap
    //    persisted; Urgent makes the coarse backdrop win the race, so the view
    //    fills coarse-first and refines on top instead of holing. Every tile on
    //    the uncovered ancestor path lands here, so the SHALLOWEST loadable one
    //    (the quickest, smallest coarse tile) paints the footprint first.
    //    With the skip rule, a skipped tile here does not load: it replaces
    //    the deferred fills below it (it is shallower), and the first eligible
    //    tile above takes the Urgent request for the whole area. Content-free
    //    and failed tiles pass the fills on.
    sel.render.truncate(checkpoint);
    if ctx.content[i].loadable() {
        scratch.deferred.truncate(mark);
        if elig {
            push_urgent(ctx, sel, i);
        } else {
            scratch.deferred.push(i);
        }
    }
    VisitOut {
        covered: false,
        any_rendered_last: false,
    }
}

/// Seconds a bounding sphere stays on screen at the camera's present motion:
/// the angle it has to cross (the vertical field of view plus its own angular
/// size) over the rate it crosses the screen at. `vel` is the camera's
/// velocity and `spin` its angular velocity (axis × rad/s), both in the
/// sphere's frame. A uniform scale of that frame changes nothing, since only
/// angles enter. Infinite when the camera is inside the sphere, when the
/// sphere does not move on screen, and for non-finite input.
pub(crate) fn screen_dwell_s(
    cam_pos: DVec3,
    vel: DVec3,
    spin: DVec3,
    center: DVec3,
    radius: f64,
    fov_y: f64,
) -> f64 {
    let to = center - cam_pos;
    let d = to.length();
    if d.is_nan() || d <= radius {
        return f64::INFINITY;
    }
    let u = to / d;
    // How the direction to the centre turns as the camera moves, relative to
    // how the view turns. Its part along `u` is a roll about the line of sight,
    // which moves nothing across the screen.
    let rel = -u.cross(vel) / d - spin;
    let across = (rel - u * rel.dot(u)).length();
    let sweep = fov_y + 2.0 * (radius / d).atan();
    let dwell = sweep / across;
    if dwell.is_nan() { f64::INFINITY } else { dwell }
}

#[cfg(test)]
mod tests {
    use super::*;
    use schema::Refine;

    /// k for a 1080-px viewport at 45° vertical FOV.
    fn k_1080() -> f64 {
        1080.0 / (2.0 * (45f64.to_radians() / 2.0).tan())
    }

    fn params(cam: DVec3) -> SelectParams {
        SelectParams {
            cam_pos: cam,
            cam_forward: (DVec3::ZERO - cam).normalize_or(DVec3::NEG_Z),
            k_px: k_1080(),
            sse_threshold_px: DEFAULT_SSE_THRESHOLD_PX,
            // Disabled in most tests so the SSE assertions stay exact; the
            // falloff has its own dedicated test below.
            detail_falloff_m: 0.0,
            cam_height_m: 0.0,
        }
    }

    fn sphere(center: DVec3, radius: f64) -> WorldVolume {
        WorldVolume::Sphere { center, radius }
    }

    /// root(ge 16, r 30) → 4 children (ge 4, r 9) → 4 leaves each (ge 0, r 4).
    /// All tiles carry content. Returns the tree; children are nodes 1–4,
    /// leaves 5–20 (children of node c start at 1+4+(c-1)*4).
    fn fixture_tree() -> TileTree {
        let mut tree = TileTree::default();
        tree.nodes.push(TileNode {
            parent: None,
            children: vec![],
            depth: 0,
            geometric_error: 16.0,
            refine: Refine::Replace,
            content_uri: Some("root.glb".into()),
            volume: sphere(DVec3::ZERO, 30.0),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        });
        let quad = [(-10.0, -10.0), (10.0, -10.0), (-10.0, 10.0), (10.0, 10.0)];
        for (cx, cz) in quad {
            let c = tree.nodes.len();
            tree.nodes.push(TileNode {
                parent: Some(0),
                children: vec![],
                depth: 1,
                geometric_error: 4.0,
                refine: Refine::Replace,
                content_uri: Some(format!("c{c}.glb")),
                volume: sphere(DVec3::new(cx, 0.0, cz), 9.0),
                world_from_content: DMat4::IDENTITY,
                world_from_tile: DMat4::IDENTITY,
            });
            tree.nodes[0].children.push(c);
        }
        for c in 1..=4 {
            let (cx, cz) = quad[c - 1];
            for (lx, lz) in quad {
                let l = tree.nodes.len();
                tree.nodes.push(TileNode {
                    parent: Some(c),
                    children: vec![],
                    depth: 2,
                    geometric_error: 0.0,
                    refine: Refine::Replace,
                    content_uri: Some(format!("l{l}.glb")),
                    volume: sphere(DVec3::new(cx + lx * 0.25, 0.0, cz + lz * 0.25), 4.0),
                    world_from_content: DMat4::IDENTITY,
                    world_from_tile: DMat4::IDENTITY,
                });
                let cc = tree.nodes[c].children.clone();
                tree.nodes[c].children = [cc, vec![l]].concat();
            }
        }
        tree
    }

    fn all(content: TileContent, n: usize) -> Vec<TileContent> {
        vec![content; n]
    }

    fn no_cull(_: usize) -> bool {
        false
    }

    #[test]
    fn sse_math() {
        // 16 m error at 1000 m through a 1304-px focal length ≈ 20.9 px.
        let k = k_1080();
        let sse = screen_space_error(16.0, 1000.0, k);
        assert!((sse - 16.0 * k / 1000.0).abs() < 1e-9);
        assert_eq!(screen_space_error(16.0, 0.0, k), f64::INFINITY);
        assert_eq!(screen_space_error(0.0, 100.0, k), 0.0);
    }

    #[test]
    fn load_key_floors_angular_malus_inside_bounding_sphere() {
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        // Camera inside child 1's sphere (center (-10,0,-10), r 9), looking
        // +X: child 1's center sits dead behind the view axis (cos −1), yet
        // its geometry fills the view — the spin-coarse starvation case.
        let mut p = params(DVec3::new(-6.0, 0.0, -10.0));
        p.cam_forward = DVec3::X;
        let ctx = Ctx {
            tree: &tree,
            content: &content,
            history: &history,
            culled: &no_cull,
            params: p,
            skip: None,
        };
        // No angular malus inside the sphere: same key as child 2, which is
        // the same nominal distance but dead ON-axis (and outside its sphere).
        assert_eq!(load_key(&ctx, 1, 7.0), 7.0);
        assert_eq!(load_key(&ctx, 1, 7.0), load_key(&ctx, 2, 7.0));
        // A genuinely off-axis tile outside its sphere keeps the
        // screen-center malus: child 3 (center (-10,0,10)) is ~20 m away,
        // well off the +X view axis.
        assert!(load_key(&ctx, 3, 7.0) > 7.0);
    }

    #[test]
    fn distance_falloff_stops_far_refinement() {
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        // ~970 m out: root SSE ≈ 21 px > the 16 px base threshold.
        let cam = DVec3::new(0.0, 0.0, 1000.0);

        // No falloff → the root refines into its children (pre-fix behaviour).
        let near = select(&tree, &content, &history, &no_cull, params(cam));
        assert_eq!(
            near.render,
            vec![1, 2, 3, 4],
            "without falloff the root refines"
        );

        // 500 m falloff → the root's threshold relaxes to ≈47 px (> its 21 px
        // SSE), so it renders coarse and its far subtree is never descended —
        // no graft/stream storm toward the horizon.
        let relaxed = SelectParams {
            detail_falloff_m: 500.0,
            ..params(cam)
        };
        let far = select(&tree, &content, &history, &no_cull, relaxed);
        assert_eq!(far.render, vec![0], "falloff keeps the distant tile coarse");
    }

    #[test]
    fn high_camera_inside_tall_volume_renders_coarse_not_a_hole() {
        // The fixture root (ge 16, r 30) is centred at the origin, so a camera
        // AT the origin sits INSIDE it ⇒ `distance_to == 0` ⇒ infinite SSE ⇒
        // forced refinement to the finest leaves. That's the tall-bounding-box
        // trap behind the live "tiles directly below vanish in the 10-15 km
        // band" finding: a coarse ground tile's box reaches up to the camera, so
        // the nadir demands street-level tiles that aren't loaded from altitude.
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        let cam = DVec3::ZERO; // inside the root volume

        // No height floor (the bug): infinite SSE forces refinement to the leaves.
        let unfloored = select(&tree, &content, &history, &no_cull, params(cam));
        assert!(
            !unfloored.render.is_empty() && unfloored.render.iter().all(|&t| t >= 5),
            "without the floor an inside camera over-refines to the leaves: {:?}",
            unfloored.render
        );

        // 2 km height floor: root SSE ≈ 10 px < the 16 px threshold, so the
        // coarse root renders — altitude-appropriate, no over-refine, no hole.
        let floored = SelectParams {
            cam_height_m: 2000.0,
            ..params(cam)
        };
        let sel = select(&tree, &content, &history, &no_cull, floored);
        assert_eq!(
            sel.render,
            vec![0],
            "the height floor renders the coarse tile, not a hole"
        );
    }

    #[test]
    fn refine_frontier_loads_at_descend_priority() {
        // A childless tile the camera wants finer than (here SSE ≫ threshold)
        // is the refinement frontier — its load outranks settled Normal
        // content but still yields to Urgent.
        let mut tree = TileTree::default();
        tree.nodes.push(TileNode {
            parent: None,
            children: vec![],
            depth: 0,
            geometric_error: 16.0,
            refine: Refine::Replace,
            content_uri: Some("x.glb".into()),
            volume: sphere(DVec3::ZERO, 30.0),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        });
        let content = vec![TileContent::Pending];
        let history = History {
            rendered: vec![false; 1],
            refined: vec![false; 1],
        };
        // 10 m off the surface: SSE ≫ threshold, but the camera is NOT inside.
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 0.0, 40.0)),
        );
        let req = sel.loads.iter().find(|r| r.tile == 0).expect("queued");
        assert_eq!(req.priority, Priority::Descend);
        // And Descend outranks Normal / Preload in the sort.
        assert!(Priority::Urgent < Priority::Descend && Priority::Descend < Priority::Normal);
    }

    #[test]
    fn far_camera_renders_root_only() {
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        // Root sse = 16·k/d; d ≈ 3000−30 → sse ≈ 7 px < 16 → no refine.
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 0.0, 3000.0)),
        );
        assert_eq!(sel.render, vec![0]);
        assert!(sel.loads.is_empty());
    }

    #[test]
    fn near_camera_selects_leaves() {
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        // Inside the root sphere → refine; children near → refine; leaves render.
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        assert_eq!(sel.render.len(), 16);
        assert!(
            sel.render.iter().all(|&t| t >= 5),
            "only leaves: {:?}",
            sel.render
        );
        assert!(sel.refined[0]);
        assert!((1..=4).all(|c| sel.refined[c]));
    }

    #[test]
    fn unloaded_leaves_kick_to_ready_parent() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        for slot in content.iter_mut().skip(5) {
            *slot = TileContent::Pending;
        }
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        // Children render in place of their unloaded leaves…
        assert_eq!(sel.render, vec![1, 2, 3, 4]);
        // …and every leaf stays in the load queue at Normal/Urgent priority.
        let leaf_loads: Vec<usize> = sel
            .loads
            .iter()
            .filter(|r| r.tile >= 5)
            .map(|r| r.tile)
            .collect();
        assert_eq!(leaf_loads.len(), 16);
        assert!(
            sel.loads.iter().all(|r| r.priority != Priority::Preload),
            "cut loads must not be Preload"
        );
    }

    #[test]
    fn kick_cascades_when_parent_unloaded_too() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Pending, tree.len());
        content[0] = TileContent::Ready;
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        // Nothing below the root can paint → the kick cascades to the root.
        assert_eq!(sel.render, vec![0]);
        // Children + leaves all queued.
        assert!(sel.loads.len() >= 20);
    }

    #[test]
    fn partial_refinement_keeps_onscreen_children_no_coarse_collapse() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        // Child 1's leaves: two ready (and previously rendered), two pending.
        let kids = tree.nodes[1].children.clone();
        content[kids[2]] = TileContent::Pending;
        content[kids[3]] = TileContent::Pending;
        let mut history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        history.rendered[kids[0]] = true;
        history.rendered[kids[1]] = true;
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        // The on-screen fine leaves KEEP rendering — a streaming sibling must
        // never collapse them back to the coarse parent…
        assert!(sel.render.contains(&kids[0]) && sel.render.contains(&kids[1]));
        // …and the parent does NOT render (no coarse-over-fine overlap); the
        // two pending footprints are a transient gap, not a coarse swap.
        assert!(
            !sel.render.contains(&1),
            "no coarse collapse over visible fine"
        );
        // The pending two stay queued so the gap fills with full detail.
        let queued: Vec<usize> = sel.loads.iter().map(|r| r.tile).collect();
        assert!(queued.contains(&kids[2]) && queued.contains(&kids[3]));
    }

    /// A pending tile under a CONTENTLESS parent (P3DT's grafted interiors)
    /// whose siblings were on screen must NOT wipe them: the cascade brakes,
    /// the rendered siblings stay, the pending one is a small hole until it
    /// lands. (Pre-brake, the uncovered signal climbed through the
    /// contentless chain and swapped huge footprints — or the whole tileset
    /// — to coarse/black on rotation.)
    #[test]
    fn contentless_parent_with_rendered_siblings_brakes_the_cascade() {
        let mut tree = fixture_tree();
        tree.nodes[1].content_uri = None; // consumed/grafted interior
        let mut content = all(TileContent::Ready, tree.len());
        content[1] = TileContent::None;
        let kids = tree.nodes[1].children.clone();
        content[kids[3]] = TileContent::Pending; // one new sibling streaming
        let mut history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        for &k in &kids[0..3] {
            history.rendered[k] = true;
        }
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        // The three on-screen leaves keep rendering; no ancestor swap.
        for &k in &kids[0..3] {
            assert!(sel.render.contains(&k), "rendered sibling {k} kept");
        }
        assert!(!sel.render.contains(&0), "root does not wipe the region");
        // The pending sibling stays queued.
        assert!(sel.loads.iter().any(|r| r.tile == kids[3]));
        // The other quadrants' leaves are untouched.
        assert_eq!(sel.render.len(), 3 + 12);
    }

    /// Ready ancestors of the rendered cut stay `touched` — evicting them
    /// would make every kick collapse several levels instead of one.
    #[test]
    fn cut_ancestors_stay_touched_for_residency() {
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        assert_eq!(sel.render.len(), 16, "leaves render");
        for anc in 0..=4 {
            assert!(sel.touched[anc], "ancestor {anc} kept resident");
        }
    }

    #[test]
    fn zoom_out_keeps_children_until_parent_loads() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        content[0] = TileContent::Pending; // the coarse target isn't in yet
        let mut history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        history.refined[0] = true; // we were refined through the root last frame
        for c in 1..=4 {
            history.rendered[c] = true;
        }
        // Far camera → SSE wants the root alone, but it has no content yet.
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 0.0, 3000.0)),
        );
        assert_eq!(sel.render, vec![1, 2, 3, 4], "children stay visible");
        assert!(sel.loads.iter().any(|r| r.tile == 0), "root load queued");
        // Once the root lands, the very next pass collapses to it.
        content[0] = TileContent::Ready;
        let mut h2 = History::default();
        h2.absorb(&sel, tree.len());
        let sel2 = select(
            &tree,
            &content,
            &h2,
            &no_cull,
            params(DVec3::new(0.0, 0.0, 3000.0)),
        );
        assert_eq!(sel2.render, vec![0]);
    }

    #[test]
    fn camera_inside_volume_is_urgent() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        let leaf = 5;
        content[leaf] = TileContent::Pending;
        let history = History {
            rendered: vec![true; tree.len()],
            refined: vec![false; tree.len()],
        };
        // Camera inside leaf 5's sphere (center (-10.25,0,-10.25), r 4).
        let cam = DVec3::new(-10.0, 0.0, -10.0);
        let sel = select(&tree, &content, &history, &no_cull, params(cam));
        let req = sel
            .loads
            .iter()
            .find(|r| r.tile == leaf)
            .expect("leaf queued");
        assert_eq!(req.priority, Priority::Urgent);
        // Urgent sorts first.
        assert_eq!(sel.loads.first().unwrap().priority, Priority::Urgent);
    }

    #[test]
    fn ancestors_of_cut_become_preload() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        for slot in content.iter_mut().take(5) {
            *slot = TileContent::Pending;
        }
        // History: leaves rendered last frame so no kicking interferes.
        let mut history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        for leaf in 5..tree.len() {
            history.rendered[leaf] = true;
        }
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        assert_eq!(sel.render.len(), 16);
        // Root + children queued as Preload (they're not in the cut).
        for anc in 0..=4 {
            let req = sel
                .loads
                .iter()
                .find(|r| r.tile == anc)
                .expect("ancestor queued");
            assert_eq!(req.priority, Priority::Preload, "tile {anc}");
        }
        // …and Preload sorts after the cut's own (empty here) tier.
        assert!(sel.loads.windows(2).all(|w| w[0].priority <= w[1].priority));
    }

    #[test]
    fn culled_children_are_skipped() {
        let tree = fixture_tree();
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        // Cull child 1 and its subtree (the traversal only tests children at
        // their parent, so culling node 1 prunes nodes 5–8 implicitly).
        let culled = |i: usize| i == 1;
        let sel = select(
            &tree,
            &content,
            &history,
            &culled,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        assert_eq!(sel.render.len(), 12, "3 visible children × 4 leaves");
        assert!(sel.render.iter().all(|&t| !(5..=8).contains(&t) && t != 1));
        // Culled subtrees request nothing.
        assert!(sel.loads.iter().all(|r| r.tile != 1));
    }

    #[test]
    fn add_refinement_renders_parent_and_children() {
        let mut tree = fixture_tree();
        for node in &mut tree.nodes {
            node.refine = Refine::Add;
        }
        let content = all(TileContent::Ready, tree.len());
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        // ADD: every level renders together.
        assert!(sel.render.contains(&0));
        assert!((1..=4).all(|c| sel.render.contains(&c)));
        assert_eq!(sel.render.len(), 21);
    }

    #[test]
    fn contentless_interior_tile_covers_via_children() {
        // root (no content) → 2 ready leaves: root renders nothing, leaves
        // paint, nothing queues for the root.
        let mut tree = TileTree::default();
        tree.nodes.push(TileNode {
            parent: None,
            children: vec![1, 2],
            depth: 0,
            geometric_error: 16.0,
            refine: Refine::Replace,
            content_uri: None,
            volume: sphere(DVec3::ZERO, 10.0),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        });
        for i in 0..2 {
            tree.nodes.push(TileNode {
                parent: Some(0),
                children: vec![],
                depth: 1,
                geometric_error: 0.0,
                refine: Refine::Replace,
                content_uri: Some(format!("l{i}.glb")),
                volume: sphere(DVec3::new(i as f64 * 4.0 - 2.0, 0.0, 0.0), 5.0),
                world_from_content: DMat4::IDENTITY,
                world_from_tile: DMat4::IDENTITY,
            });
        }
        let content = vec![TileContent::None, TileContent::Ready, TileContent::Ready];
        let history = History {
            rendered: vec![false; 3],
            refined: vec![false; 3],
        };
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 1.0, 0.0)),
        );
        assert_eq!(sel.render, vec![1, 2]);
        assert!(sel.loads.is_empty());

        // FAR camera: SSE alone would stop at the contentless root and paint
        // a hole — empty tiles must refine through to their children (the
        // grafted-subtree shape: the consumed tile keeps its volume but has
        // nothing to draw).
        let sel_far = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 0.0, 5000.0)),
        );
        assert_eq!(sel_far.render, vec![1, 2], "refines through the empty root");
    }

    /// A contentless interior whose children are ALL pending must report its
    /// footprint uncovered, so the ancestor kick backfills it (pre-fix it
    /// claimed coverage and left a hole while a grafted subtree streamed).
    #[test]
    fn pending_subtree_under_contentless_interior_kicks_to_ancestor() {
        let mut tree = fixture_tree();
        // Make child 1 contentless (a consumed/grafted interior).
        tree.nodes[1].content_uri = None;
        let mut content = all(TileContent::Ready, tree.len());
        content[1] = TileContent::None;
        for &leaf in tree.nodes[1].children.clone().iter() {
            content[leaf] = TileContent::Pending;
        }
        let history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        let sel = select(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 5.0, 0.0)),
        );
        // Child 1's subtree is unpainted → the ROOT kicks and renders itself.
        assert_eq!(sel.render, vec![0], "root backfills the unpainted quadrant");
        // The pending leaves stay queued.
        let queued: Vec<usize> = sel.loads.iter().map(|r| r.tile).collect();
        for &leaf in &tree.nodes[1].children {
            assert!(queued.contains(&leaf), "leaf {leaf} queued");
        }
    }

    #[test]
    fn obb_distance_and_sphere() {
        let obb = WorldVolume::Obb {
            center: DVec3::ZERO,
            half_axes: [
                DVec3::new(2.0, 0.0, 0.0),
                DVec3::new(0.0, 3.0, 0.0),
                DVec3::new(0.0, 0.0, 4.0),
            ],
        };
        assert_eq!(obb.distance_to(DVec3::new(1.0, 1.0, 1.0)), 0.0); // inside
        assert!((obb.distance_to(DVec3::new(5.0, 0.0, 0.0)) - 3.0).abs() < 1e-9);
        let (_, r) = obb.bounding_sphere();
        assert!((r - (4.0f64 + 9.0 + 16.0).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn tree_build_composes_transforms_and_inherits() {
        let json = r#"{
            "asset": { "version": "1.1" },
            "geometricError": 64,
            "root": {
                "boundingVolume": { "sphere": [0, 0, 0, 30] },
                "geometricError": 16,
                "refine": "REPLACE",
                "children": [{
                    "boundingVolume": { "box": [0,0,0, 5,0,0, 0,5,0, 0,0,1] },
                    "geometricError": 4,
                    "transform": [1,0,0,0, 0,1,0,0, 0,0,1,0, 10,0,3,1],
                    "children": [{
                        "boundingVolume": { "region": [0,0,0,0,0,0] },
                        "geometricError": 0
                    }]
                }]
            }
        }"#;
        let ts = schema::parse_tileset(json.as_bytes()).unwrap();
        let tree = TileTree::build(&ts, ZUP_TO_BEVY, TreeFrame::Local).unwrap();
        assert_eq!(tree.len(), 3);
        // Child volume center: zup (10,0,3) → bevy (10, 3, 0).
        let WorldVolume::Obb { center, .. } = tree.nodes[1].volume else {
            panic!("expected obb")
        };
        assert!((center - DVec3::new(10.0, 3.0, 0.0)).length() < 1e-9);
        // Region grandchild inherits the (transformed) parent volume…
        let WorldVolume::Obb { center: gc, .. } = tree.nodes[2].volume else {
            panic!("expected inherited obb")
        };
        assert_eq!(gc, center);
        // …and the REPLACE refine.
        assert_eq!(tree.nodes[2].refine, Refine::Replace);
        // Content placement: world_from_content = zup→bevy × T × yup→zup; a
        // glTF point at origin lands at the tile's translation in Bevy space.
        let p = tree.nodes[1]
            .world_from_content
            .transform_point3(DVec3::ZERO);
        assert!((p - DVec3::new(10.0, 3.0, 0.0)).length() < 1e-9);
    }

    #[test]
    fn region_root_rejected_in_local_frame_accepted_in_ecef() {
        let json = r#"{
            "asset": { "version": "1.1" },
            "geometricError": 1,
            "root": {
                "boundingVolume": { "region": [-1.32, 0.69, -1.31, 0.70, 0, 90] },
                "geometricError": 0
            }
        }"#;
        let ts = schema::parse_tileset(json.as_bytes()).unwrap();
        assert!(TileTree::build(&ts, ZUP_TO_BEVY, TreeFrame::Local).is_err());
        let tree = TileTree::build(&ts, DMat4::IDENTITY, TreeFrame::Ecef).unwrap();
        // The region landed as a real ECEF volume — its centre sits at
        // planetary magnitude, not at the local origin.
        let (center, radius) = tree.nodes[0].volume.bounding_sphere();
        assert!(center.length() > 6_000_000.0, "center = {center:?}");
        assert!(radius > 100.0 && radius < 100_000.0, "radius = {radius}");
    }

    #[test]
    fn graft_external_tileset_under_content_tile() {
        // Host: root → child with a translated transform whose content is an
        // external tileset.json.
        let host = r#"{
            "asset": { "version": "1.1" },
            "geometricError": 64,
            "root": {
                "boundingVolume": { "sphere": [0, 0, 0, 100] },
                "geometricError": 32,
                "refine": "REPLACE",
                "children": [{
                    "boundingVolume": { "sphere": [0, 0, 0, 40] },
                    "geometricError": 16,
                    "transform": [1,0,0,0, 0,1,0,0, 0,0,1,0, 100,0,0,1],
                    "content": { "uri": "sub/tileset.json" }
                }]
            }
        }"#;
        // External: a root with its own child, positioned in the HOST tile's
        // frame (the +100 X translation must compose through).
        let external = r#"{
            "asset": { "version": "1.1" },
            "geometricError": 16,
            "root": {
                "boundingVolume": { "sphere": [0, 0, 0, 40] },
                "geometricError": 8,
                "content": { "uri": "sub/root.glb" },
                "children": [{
                    "boundingVolume": { "sphere": [5, 0, 0, 10] },
                    "geometricError": 0,
                    "content": { "uri": "sub/leaf.glb" }
                }]
            }
        }"#;
        let host_ts = schema::parse_tileset(host.as_bytes()).unwrap();
        let ext_ts = schema::parse_tileset(external.as_bytes()).unwrap();
        let mut tree = TileTree::build(&host_ts, ZUP_TO_BEVY, TreeFrame::Local).unwrap();
        assert_eq!(tree.len(), 2);

        let new_root = tree.graft(1, &ext_ts, TreeFrame::Local).unwrap();
        tree.nodes[1].content_uri = None; // consumed by the graft
        assert_eq!(new_root, 2);
        assert_eq!(tree.len(), 4);
        assert_eq!(tree.nodes[1].children, vec![2]);
        assert_eq!(tree.nodes[2].parent, Some(1));
        assert_eq!(tree.nodes[2].depth, 2);
        // Inherited REPLACE refine (external carries none).
        assert_eq!(tree.nodes[2].refine, Refine::Replace);
        // The host tile's +100 X (zup) transform composes into the grafted
        // volumes: zup (100,0,0) → bevy (100,0,0).
        let (c2, _) = tree.nodes[2].volume.bounding_sphere();
        assert!(
            (c2 - DVec3::new(100.0, 0.0, 0.0)).length() < 1e-9,
            "c2 = {c2:?}"
        );
        let (c3, _) = tree.nodes[3].volume.bounding_sphere();
        assert!(
            (c3 - DVec3::new(105.0, 0.0, 0.0)).length() < 1e-9,
            "c3 = {c3:?}"
        );
        // Content placement composes the same chain.
        let p = tree.nodes[3]
            .world_from_content
            .transform_point3(DVec3::ZERO);
        assert!(
            (p - DVec3::new(100.0, 0.0, 0.0)).length() < 1e-9,
            "p = {p:?}"
        );
    }

    /// A bare node for the structural `retain` tests (geometry irrelevant).
    fn bare(parent: Option<usize>, children: Vec<usize>) -> TileNode {
        TileNode {
            parent,
            children,
            depth: 0,
            geometric_error: 1.0,
            refine: Refine::Replace,
            content_uri: None,
            volume: sphere(DVec3::ZERO, 1.0),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        }
    }

    #[test]
    fn retain_drops_pruned_subtrees_and_renumbers_siblings() {
        // root(0) → [1, 2, 3]; prune the odd children, keep root + 2.
        let mut tree = TileTree::default();
        tree.nodes.push(bare(None, vec![1, 2, 3]));
        tree.nodes.push(bare(Some(0), vec![]));
        tree.nodes.push(bare(Some(0), vec![]));
        tree.nodes.push(bare(Some(0), vec![]));

        let map = tree.retain(&[true, false, true, false]);
        assert_eq!(map[0], 0);
        assert_eq!(map[2], 1);
        assert_eq!(map[1], usize::MAX);
        assert_eq!(map[3], usize::MAX);
        assert_eq!(tree.len(), 2);
        // root keeps only old-node-2, renumbered to new index 1.
        assert_eq!(tree.nodes[0].children, vec![1]);
        assert_eq!(tree.nodes[1].parent, Some(0));
        assert!(tree.nodes[1].children.is_empty());
    }

    #[test]
    fn retain_remaps_a_kept_chain() {
        // root(0) → 1 → 2 (a chain), plus root → 3. Prune node 3; the chain
        // survives and renumbers contiguously, parent/child links intact.
        let mut tree = TileTree::default();
        tree.nodes.push(bare(None, vec![1, 3]));
        tree.nodes.push(bare(Some(0), vec![2]));
        tree.nodes.push(bare(Some(1), vec![]));
        tree.nodes.push(bare(Some(0), vec![]));

        let map = tree.retain(&[true, true, true, false]);
        assert_eq!(tree.len(), 3);
        assert_eq!(map[3], usize::MAX);
        assert_eq!(tree.nodes[0].children, vec![1]); // old [1,3] → [1]
        assert_eq!(tree.nodes[1].parent, Some(0));
        assert_eq!(tree.nodes[1].children, vec![2]);
        assert_eq!(tree.nodes[2].parent, Some(1));
    }

    #[test]
    fn retain_noop_when_all_kept() {
        let mut tree = TileTree::default();
        tree.nodes.push(bare(None, vec![1]));
        tree.nodes.push(bare(Some(0), vec![]));
        let map = tree.retain(&[true, true]);
        assert_eq!(map, vec![0, 1]);
        assert_eq!(tree.len(), 2);
    }

    // ── Generated cases ──────────────────────────────────────────────────────

    /// xorshift64*: a small seeded generator, so every generated case is the
    /// same on every machine and every run.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Uniform in `[0, 1)`.
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
        fn chance(&mut self, p: f64) -> bool {
            self.unit() < p
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// One generated selection input.
    struct Case {
        tree: TileTree,
        content: Vec<TileContent>,
        history: History,
        culled: Vec<bool>,
        params: SelectParams,
    }

    /// A random tree (1–40 tiles; content-free nodes, ADD and REPLACE, mostly
    /// halving geometric error with some non-monotone and NaN values), random
    /// content states and frame history, random culling, and a random camera.
    /// One seed in three marks every pending content tile with children as
    /// refined last frame, so zoom-out protection fires wherever SSE stops.
    fn generated_case(seed: u64) -> Case {
        let mut rng = Rng::new(seed);
        let n = 1 + rng.below(40);
        let mut tree = TileTree::default();
        for i in 0..n {
            let parent = (i > 0).then(|| rng.below(i));
            let (depth, parent_ge, parent_center, parent_radius) = match parent {
                Some(p) => {
                    let node = &tree.nodes[p];
                    let (c, r) = node.volume.bounding_sphere();
                    (node.depth + 1, node.geometric_error, c, r)
                }
                None => (0, 512.0, DVec3::ZERO, 1000.0),
            };
            let parent_ge = if parent_ge.is_finite() {
                parent_ge
            } else {
                64.0
            };
            let geometric_error = if rng.chance(0.02) {
                f64::NAN
            } else if rng.chance(0.1) {
                parent_ge * rng.range(0.5, 2.0)
            } else {
                parent_ge * rng.range(0.3, 0.7)
            };
            let offset = DVec3::new(
                rng.range(-0.5, 0.5),
                rng.range(-0.5, 0.5),
                rng.range(-0.5, 0.5),
            ) * parent_radius;
            let radius = parent_radius * rng.range(0.3, 0.7);
            let content_uri = rng.chance(0.8).then(|| "t.glb".to_string());
            let refine = if rng.chance(0.15) {
                Refine::Add
            } else {
                Refine::Replace
            };
            tree.nodes.push(TileNode {
                parent,
                children: vec![],
                depth,
                geometric_error,
                refine,
                content_uri,
                volume: sphere(parent_center + offset, radius),
                world_from_content: DMat4::IDENTITY,
                world_from_tile: DMat4::IDENTITY,
            });
            if let Some(p) = parent {
                tree.nodes[p].children.push(i);
            }
        }
        let content: Vec<TileContent> = tree
            .nodes
            .iter()
            .map(|node| {
                if node.content_uri.is_none() {
                    return TileContent::None;
                }
                let u = rng.unit();
                if u < 0.45 {
                    TileContent::Pending
                } else if u < 0.85 {
                    TileContent::Ready
                } else {
                    TileContent::Failed
                }
            })
            .collect();
        let mut history = History {
            rendered: (0..n).map(|_| rng.chance(0.3)).collect(),
            refined: (0..n).map(|_| rng.chance(0.3)).collect(),
        };
        if seed.is_multiple_of(3) {
            for (i, node) in tree.nodes.iter().enumerate() {
                if content[i] == TileContent::Pending && !node.children.is_empty() {
                    history.refined[i] = true;
                }
            }
        }
        let culled = (0..n).map(|i| i > 0 && rng.chance(0.1)).collect();
        let cam_pos = if rng.chance(0.2) {
            tree.nodes[rng.below(n)].volume.bounding_sphere().0
        } else {
            DVec3::new(
                rng.range(-1500.0, 1500.0),
                rng.range(-1500.0, 1500.0),
                rng.range(-1500.0, 1500.0),
            )
        };
        let cam_forward = DVec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        )
        .normalize_or(DVec3::NEG_Z);
        let params = SelectParams {
            cam_pos,
            cam_forward,
            k_px: 1304.0,
            sse_threshold_px: rng.range(4.0, 32.0),
            detail_falloff_m: if rng.chance(0.3) {
                rng.range(100.0, 3000.0)
            } else {
                0.0
            },
            cam_height_m: if rng.chance(0.2) {
                rng.range(0.0, 500.0)
            } else {
                0.0
            },
        };
        Case {
            tree,
            content,
            history,
            culled,
            params,
        }
    }

    /// FNV-1a over 64-bit words: written out so the pinned value never
    /// depends on a std hasher that may change between releases.
    struct Fnv(u64);

    impl Fnv {
        fn new() -> Self {
            Fnv(0xcbf2_9ce4_8422_2325)
        }
        fn word(&mut self, v: u64) {
            for b in v.to_le_bytes() {
                self.0 ^= u64::from(b);
                self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }

    /// Everything a selection decides: the render cut, every load request in
    /// order (tile, tier, key bits), the refine and touch flags, coverage.
    fn digest_selection(h: &mut Fnv, sel: &Selection) {
        h.word(sel.render.len() as u64);
        for &t in &sel.render {
            h.word(t as u64);
        }
        h.word(sel.loads.len() as u64);
        for req in &sel.loads {
            h.word(req.tile as u64);
            h.word(req.priority as u64);
            h.word(req.key.to_bits());
        }
        for (&r, &t) in sel.refined.iter().zip(&sel.touched) {
            h.word(u64::from(r) | u64::from(t) << 1);
        }
        h.word(u64::from(sel.covered));
    }

    /// Digest of `select` over 500 generated cases.
    const PINNED_SELECTION_DIGEST: u64 = 0x2b04_5c1a_4fd9_d2a1;

    /// Pins the selection of this release over many generated inputs, so a
    /// later change to the traversal shows up here even where no hand-written
    /// test looks.
    #[test]
    fn generated_selections_match_the_pinned_digest() {
        let mut h = Fnv::new();
        for seed in 0..500 {
            let case = generated_case(seed);
            let culled = |i: usize| case.culled[i];
            let sel = select(
                &case.tree,
                &case.content,
                &case.history,
                &culled,
                case.params,
            );
            digest_selection(&mut h, &sel);
        }
        assert_eq!(h.0, PINNED_SELECTION_DIGEST, "digest is {:#018x}", h.0);
    }

    // ── Skip levels ──────────────────────────────────────────────────────────

    use crate::api::SkipLevels;

    /// Everything a selection decides, in comparable form.
    #[allow(clippy::type_complexity)]
    fn decided(
        sel: &Selection,
    ) -> (
        Vec<usize>,
        Vec<(usize, Priority, u64)>,
        &[bool],
        &[bool],
        bool,
    ) {
        (
            sel.render.clone(),
            sel.loads
                .iter()
                .map(|r| (r.tile, r.priority, r.key.to_bits()))
                .collect(),
            &sel.refined,
            &sel.touched,
            sel.covered,
        )
    }

    fn skip_select(case: &Case, levels: &SkipLevels, in_flight: &[bool]) -> Selection {
        let culled = |i: usize| case.culled[i];
        select_with(
            &case.tree,
            &case.content,
            &case.history,
            &culled,
            case.params,
            Some(SkipCtx::new(levels, in_flight)),
        )
    }

    /// The skip rule at a ratio that can never skip runs every part of
    /// the rule (anchors, the coarse base, deferred fills) and must still
    /// decide exactly what the rule-free pass decides, for every generated
    /// case: same render, same requests in the same order with the same tier
    /// and key, same flags. So do the nonsense ratios, which count as "never
    /// skip", with any base factor. Other nonsense values must not panic.
    #[test]
    fn a_ratio_that_never_skips_matches_off_on_generated_trees() {
        let never = [1.0, 0.5, 0.0, -1.0, f64::NAN, f64::NEG_INFINITY];
        let any_base = [1.0, 64.0, 0.0, -3.0, f64::NAN, f64::INFINITY];
        for seed in 0..500 {
            let case = generated_case(seed);
            let mut rng = Rng::new(seed ^ 0x5EED);
            let in_flight: Vec<bool> = case
                .content
                .iter()
                .map(|c| *c == TileContent::Pending && rng.chance(0.3))
                .collect();
            let culled = |i: usize| case.culled[i];
            let off = select(
                &case.tree,
                &case.content,
                &case.history,
                &culled,
                case.params,
            );
            let levels = SkipLevels {
                min_ratio: never[rng.below(never.len())],
                base_factor: any_base[rng.below(any_base.len())],
            };
            let on = skip_select(&case, &levels, &in_flight);
            assert_eq!(decided(&on), decided(&off), "seed {seed}, {levels:?}");
            // Nonsense that does skip: runs, no panic, no loop.
            for (min_ratio, base_factor) in [
                (f64::INFINITY, f64::NAN),
                (f64::INFINITY, f64::INFINITY),
                (4.0, -1.0),
                (4.0, f64::INFINITY),
            ] {
                let levels = SkipLevels {
                    min_ratio,
                    base_factor,
                };
                let _ = skip_select(&case, &levels, &in_flight);
            }
        }
    }

    /// How `Sim::run` lands the loads it issued.
    #[derive(Clone, Copy, Debug)]
    enum Landing {
        /// Everything in flight lands at the end of each frame.
        AllAtOnce,
        /// One load per frame, the deepest in flight first.
        DeepestFirst,
    }

    /// Content state of a frame loop at a fixed camera: what the scheduler
    /// and the receive path do, without the ECS.
    struct Sim {
        content: Vec<TileContent>,
        in_flight: Vec<bool>,
        history: History,
        /// Loads issued so far (a re-issue after an abort counts again).
        issued: usize,
        /// Tiles in issue order (first issue only).
        issue_order: Vec<usize>,
    }

    impl Sim {
        fn new(tree: &TileTree) -> Self {
            let n = tree.len();
            let mut history = History::default();
            history.resize(n);
            Sim {
                content: tree
                    .nodes
                    .iter()
                    .map(|node| {
                        if node.content_uri.is_some() {
                            TileContent::Pending
                        } else {
                            TileContent::None
                        }
                    })
                    .collect(),
                in_flight: vec![false; n],
                history,
                issued: 0,
                issue_order: Vec::new(),
            }
        }

        fn select(
            &self,
            tree: &TileTree,
            params: SelectParams,
            skip: Option<&SkipLevels>,
            culled: &dyn Fn(usize) -> bool,
        ) -> Selection {
            let culled = |i: usize| culled(i);
            let skip = skip.map(|levels| SkipCtx::new(levels, &self.in_flight));
            select_with(tree, &self.content, &self.history, &culled, params, skip)
        }

        /// One frame: select, abort what fell out of the requests, issue every
        /// requested pending tile, then land per `landing` (a tile for which
        /// `fails` is true lands Failed). Returns the frame's selection and
        /// whether anything is still in flight.
        fn frame(
            &mut self,
            tree: &TileTree,
            params: SelectParams,
            skip: Option<&SkipLevels>,
            culled: &dyn Fn(usize) -> bool,
            fails: &dyn Fn(usize) -> bool,
            landing: Landing,
        ) -> (Selection, bool) {
            let sel = self.select(tree, params, skip, culled);
            let mut wanted = vec![false; tree.len()];
            for r in &sel.loads {
                wanted[r.tile] = true;
            }
            for (f, w) in self.in_flight.iter_mut().zip(&wanted) {
                *f &= *w;
            }
            for r in &sel.loads {
                if self.content[r.tile] == TileContent::Pending && !self.in_flight[r.tile] {
                    self.in_flight[r.tile] = true;
                    self.issued += 1;
                    if !self.issue_order.contains(&r.tile) {
                        self.issue_order.push(r.tile);
                    }
                }
            }
            let flying: Vec<usize> = (0..tree.len()).filter(|&i| self.in_flight[i]).collect();
            let land: Vec<usize> = match landing {
                Landing::AllAtOnce => flying.clone(),
                Landing::DeepestFirst => flying
                    .iter()
                    .copied()
                    .max_by_key(|&i| (tree.nodes[i].depth, std::cmp::Reverse(i)))
                    .into_iter()
                    .collect(),
            };
            for t in land {
                self.content[t] = if fails(t) {
                    TileContent::Failed
                } else {
                    TileContent::Ready
                };
                self.in_flight[t] = false;
            }
            self.history.absorb(&sel, tree.len());
            (sel, !flying.is_empty())
        }

        /// Frames until one issues nothing and has nothing in flight; returns
        /// that frame's selection. `observe` sees every frame's selection with
        /// the content it was made from.
        #[allow(clippy::too_many_arguments)]
        fn run(
            &mut self,
            tree: &TileTree,
            params: SelectParams,
            skip: Option<&SkipLevels>,
            culled: &dyn Fn(usize) -> bool,
            fails: &dyn Fn(usize) -> bool,
            landing: Landing,
            observe: &mut dyn FnMut(&Selection, &[TileContent]),
        ) -> Selection {
            for _ in 0..5000 {
                let before = self.content.clone();
                let (sel, busy) = self.frame(tree, params, skip, culled, fails, landing);
                observe(&sel, &before);
                if !busy {
                    return sel;
                }
            }
            panic!("no convergence in 5000 frames");
        }
    }

    fn no_fail(_: usize) -> bool {
        false
    }

    fn sorted(mut v: Vec<usize>) -> Vec<usize> {
        v.sort_unstable();
        v
    }

    /// At a static camera, once every load has landed (some fail), the
    /// rendered cut with the rule on equals the cut with it off, for every
    /// generated tree (ADD and REPLACE, content-free nodes, culling), several
    /// parameter sets and both landing orders.
    #[test]
    fn static_camera_converges_to_the_same_cut() {
        let rules = [
            SkipLevels::default(),
            SkipLevels {
                min_ratio: 2.0,
                base_factor: 1.0,
            },
            SkipLevels {
                min_ratio: 1000.0,
                base_factor: 1.0,
            },
        ];
        for seed in 0..300u64 {
            let case = generated_case(seed);
            let culled = |i: usize| case.culled[i];
            let fails = |i: usize| (i as u64 * 7 + seed).is_multiple_of(10);
            let off = Sim::new(&case.tree).run(
                &case.tree,
                case.params,
                None,
                &culled,
                &fails,
                Landing::AllAtOnce,
                &mut |_, _| {},
            );
            for levels in &rules {
                for landing in [Landing::AllAtOnce, Landing::DeepestFirst] {
                    let on = Sim::new(&case.tree).run(
                        &case.tree,
                        case.params,
                        Some(levels),
                        &culled,
                        &fails,
                        landing,
                        &mut |_, _| {},
                    );
                    assert_eq!(
                        sorted(on.render),
                        sorted(off.render.clone()),
                        "seed {seed}, {levels:?}, {landing:?}"
                    );
                }
            }
        }
    }

    /// A straight REPLACE chain at the origin: tile `k` has geometric error
    /// `ge[k]` and a sphere of radius `10 / (k + 1)`; tile `k + 1` is its one
    /// child. Every tile carries content.
    fn chain(ge: &[f64]) -> TileTree {
        let mut tree = TileTree::default();
        for (k, &g) in ge.iter().enumerate() {
            tree.nodes.push(TileNode {
                parent: k.checked_sub(1),
                children: if k + 1 < ge.len() {
                    vec![k + 1]
                } else {
                    vec![]
                },
                depth: k as u32,
                geometric_error: g,
                refine: Refine::Replace,
                content_uri: Some(format!("t{k}.glb")),
                volume: sphere(DVec3::ZERO, 10.0 / (k + 1) as f64),
                world_from_content: DMat4::IDENTITY,
                world_from_tile: DMat4::IDENTITY,
            });
        }
        tree
    }

    const NINE: [f64; 9] = [256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 0.0];

    /// No tile of `render` has a rendered REPLACE ancestor: one rung per area.
    fn one_rung(tree: &TileTree, render: &[usize]) -> bool {
        render.iter().all(|&t| {
            let mut up = tree.nodes[t].parent;
            while let Some(a) = up {
                if tree.nodes[a].refine == Refine::Replace && render.contains(&a) {
                    return false;
                }
                up = tree.nodes[a].parent;
            }
            true
        })
    }

    /// A cold start with the rule requests the shallowest tile Urgent in
    /// the first frame, and while loads land (deepest first, the slowest
    /// order for the coarse picture) every frame shows one rung per area, and
    /// the whole footprint once the root has landed.
    #[test]
    fn cold_start_loads_the_shallowest_tile_urgently_and_never_overlaps() {
        let levels = SkipLevels::default();
        for (tree, cam) in [
            (chain(&NINE), DVec3::ZERO),
            (fixture_tree(), DVec3::new(0.0, 5.0, 0.0)),
        ] {
            let mut sim = Sim::new(&tree);
            let first = sim.select(&tree, params(cam), Some(&levels), &no_cull);
            let root = first
                .loads
                .iter()
                .find(|r| r.tile == 0)
                .expect("root requested");
            assert_eq!(root.priority, Priority::Urgent);
            let mut frames = 0;
            sim.run(
                &tree,
                params(cam),
                Some(&levels),
                &no_cull,
                &no_fail,
                Landing::DeepestFirst,
                &mut |sel, content| {
                    frames += 1;
                    assert!(one_rung(&tree, &sel.render), "overlap: {:?}", sel.render);
                    if content[0] == TileContent::Ready {
                        assert!(sel.covered, "hole after the root landed: {:?}", sel.render);
                    }
                },
            );
            assert!(frames > 2);
        }
    }

    /// A nine-level chain (geometric error 256 halving to 2, then a leaf)
    /// with the camera at the leaf loads all nine levels without the rule and
    /// FIVE with the defaults (levels 0, 2, 4, 6 and the leaf), whatever order
    /// the loads land in, and ends on the same cut.
    #[test]
    fn nine_level_chain_reaches_its_cut_with_fewer_loads() {
        let tree = chain(&NINE);
        for landing in [Landing::AllAtOnce, Landing::DeepestFirst] {
            let mut off = Sim::new(&tree);
            let off_sel = off.run(
                &tree,
                params(DVec3::ZERO),
                None,
                &no_cull,
                &no_fail,
                landing,
                &mut |_, _| {},
            );
            let mut on = Sim::new(&tree);
            let on_sel = on.run(
                &tree,
                params(DVec3::ZERO),
                Some(&SkipLevels::default()),
                &no_cull,
                &no_fail,
                landing,
                &mut |_, _| {},
            );
            assert_eq!(off.issued, 9, "{landing:?}");
            assert_eq!(on.issued, 5, "{landing:?}");
            assert_eq!(sorted(on.issue_order), vec![0, 2, 4, 6, 8], "{landing:?}");
            assert_eq!(on_sel.render, vec![8]);
            assert_eq!(off_sel.render, vec![8]);
        }
    }

    /// A gap next to fine tiles that are on screen (kick case 1). Its
    /// tile is one the rule skips, yet it still loads Urgent, as it would
    /// without the rule: an area that paints nothing is never left waiting.
    #[test]
    fn gap_next_to_onscreen_fine_tiles_loads_its_skipped_tile_urgently() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        content[2] = TileContent::Pending;
        for &l in &tree.nodes[2].children {
            content[l] = TileContent::Pending;
        }
        let mut history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        for &l in &tree.nodes[1].children {
            history.rendered[l] = true;
        }
        // Child 2 (ge 4) is skipped: root ge 16 < 8 × 4, and not base (1×).
        let levels = SkipLevels {
            min_ratio: 8.0,
            base_factor: 1.0,
        };
        let in_flight = vec![false; tree.len()];
        let p = params(DVec3::new(0.0, 5.0, 0.0));
        let on = select_with(
            &tree,
            &content,
            &history,
            &no_cull,
            p,
            Some(SkipCtx::new(&levels, &in_flight)),
        );
        let off = select(&tree, &content, &history, &no_cull, p);
        for sel in [&on, &off] {
            let req = sel
                .loads
                .iter()
                .find(|r| r.tile == 2)
                .expect("gap tile requested");
            assert_eq!(req.priority, Priority::Urgent);
        }
    }

    /// Below the zoom-out cut no skipped tile loads for itself, but an
    /// unpainted spot there (a leaf that never loaded, next to on-screen
    /// siblings) makes the protected tile — the new cut — load Urgent.
    #[test]
    fn gap_under_a_protected_tile_makes_it_urgent() {
        let mut tree = fixture_tree();
        for leaf in 5..tree.len() {
            tree.nodes[leaf].geometric_error = 3.0; // 16 < 8 × 3: skipped
        }
        let kids = tree.nodes[1].children.clone();
        let mut content = all(TileContent::Ready, tree.len());
        content[0] = TileContent::Pending; // the new cut, not loaded yet
        content[1] = TileContent::Pending; // skipped on the way in
        content[kids[1]] = TileContent::Pending; // never loaded
        let mut history = History {
            rendered: vec![false; tree.len()],
            refined: vec![false; tree.len()],
        };
        history.refined[0] = true;
        history.refined[1] = true;
        history.rendered[kids[0]] = true;
        for c in 2..=4 {
            history.rendered[c] = true;
        }
        let levels = SkipLevels {
            min_ratio: 8.0,
            base_factor: 1.0,
        };
        let in_flight = vec![false; tree.len()];
        let far = params(DVec3::new(0.0, 0.0, 3000.0));
        let sel = select_with(
            &tree,
            &content,
            &history,
            &no_cull,
            far,
            Some(SkipCtx::new(&levels, &in_flight)),
        );
        assert!(
            sel.loads
                .iter()
                .any(|r| r.tile == 0 && r.priority == Priority::Urgent),
            "the protected tile loads Urgent: {:?}",
            sel.loads
        );
        assert!(
            sel.loads.iter().all(|r| r.tile == 0),
            "nothing below the cut loads: {:?}",
            sel.loads
        );
        assert!(
            sel.render.contains(&kids[0]),
            "the fine tile stays on screen"
        );
        assert!(!sel.render.contains(&0));
    }

    /// An ADD tile that has not landed paints nothing, so the skipped
    /// REPLACE tile under it is still the Urgent fill of its area.
    #[test]
    fn skipped_tile_under_a_pending_add_tile_still_fills_urgently() {
        let mut tree = chain(&[64.0, 32.0, 0.0]);
        tree.nodes[0].refine = Refine::Add;
        let levels = SkipLevels {
            min_ratio: 4.0,
            base_factor: 1.0,
        };
        let sim = Sim::new(&tree);
        let sel = sim.select(&tree, params(DVec3::ZERO), Some(&levels), &no_cull);
        let req = sel.loads.iter().find(|r| r.tile == 1).expect("filled");
        assert_eq!(req.priority, Priority::Urgent);
        assert!(sel.loads.iter().any(|r| r.tile == 0), "the ADD tile loads");
    }

    /// ADD refinement is never skipped: an all-ADD tree issues the same
    /// loads with and without the rule, and a mixed ADD-over-REPLACE tree ends
    /// on the same cut with every ADD tile loaded.
    #[test]
    fn add_refinement_is_never_skipped() {
        let mut add = fixture_tree();
        for node in &mut add.nodes {
            node.refine = Refine::Add;
        }
        let cam = params(DVec3::new(0.0, 5.0, 0.0));
        let levels = SkipLevels {
            min_ratio: 100.0,
            base_factor: 1.0,
        };
        let mut off = Sim::new(&add);
        let off_sel = off.run(
            &add,
            cam,
            None,
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
            &mut |_, _| {},
        );
        let mut on = Sim::new(&add);
        let on_sel = on.run(
            &add,
            cam,
            Some(&levels),
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
            &mut |_, _| {},
        );
        assert_eq!(on.issue_order, off.issue_order);
        assert_eq!(sorted(on_sel.render), sorted(off_sel.render));

        let mut mixed = fixture_tree();
        mixed.nodes[0].refine = Refine::Add;
        let mut on = Sim::new(&mixed);
        let on_sel = on.run(
            &mixed,
            cam,
            Some(&levels),
            &no_cull,
            &no_fail,
            Landing::DeepestFirst,
            &mut |_, _| {},
        );
        let off_sel = Sim::new(&mixed).run(
            &mixed,
            cam,
            None,
            &no_cull,
            &no_fail,
            Landing::DeepestFirst,
            &mut |_, _| {},
        );
        assert_eq!(sorted(on_sel.render), sorted(off_sel.render));
        assert_eq!(on.content[0], TileContent::Ready, "the ADD root loaded");
    }

    /// Content-free nodes (a content-free root, graft points whose
    /// external tileset was grafted) pass the anchor through, so nested
    /// external tilesets still load intermediate levels at the ratio, across
    /// the graft points. The coarse base is found from the root down, so an
    /// external root inside the coarse band below the base does not count as
    /// base.
    #[test]
    fn content_free_nodes_and_external_roots_keep_the_ratio() {
        let host = r#"{
            "asset": { "version": "1.1" }, "geometricError": 1024,
            "root": {
                "boundingVolume": { "sphere": [0, 0, 0, 8] }, "geometricError": 512,
                "refine": "REPLACE",
                "children": [{
                    "boundingVolume": { "sphere": [0, 0, 0, 7] }, "geometricError": 256,
                    "content": { "uri": "a.glb" },
                    "children": [{
                        "boundingVolume": { "sphere": [0, 0, 0, 6] }, "geometricError": 128,
                        "content": { "uri": "ext1/tileset.json" }
                    }]
                }]
            }
        }"#;
        let ext1 = r#"{
            "asset": { "version": "1.1" }, "geometricError": 128,
            "root": {
                "boundingVolume": { "sphere": [0, 0, 0, 5] }, "geometricError": 64,
                "content": { "uri": "e1.glb" },
                "children": [{
                    "boundingVolume": { "sphere": [0, 0, 0, 4.5] }, "geometricError": 48,
                    "content": { "uri": "ext2/tileset.json" }
                }]
            }
        }"#;
        let ext2 = r#"{
            "asset": { "version": "1.1" }, "geometricError": 48,
            "root": {
                "boundingVolume": { "sphere": [0, 0, 0, 4] }, "geometricError": 32,
                "content": { "uri": "e2.glb" },
                "children": [{
                    "boundingVolume": { "sphere": [0, 0, 0, 3] }, "geometricError": 16,
                    "content": { "uri": "16.glb" },
                    "children": [{
                        "boundingVolume": { "sphere": [0, 0, 0, 2] }, "geometricError": 8,
                        "content": { "uri": "8.glb" },
                        "children": [{
                            "boundingVolume": { "sphere": [0, 0, 0, 1.5] }, "geometricError": 4,
                            "content": { "uri": "4.glb" },
                            "children": [{
                                "boundingVolume": { "sphere": [0, 0, 0, 1] }, "geometricError": 2,
                                "content": { "uri": "2.glb" },
                                "children": [{
                                    "boundingVolume": { "sphere": [0, 0, 0, 0.5] },
                                    "geometricError": 0,
                                    "content": { "uri": "leaf.glb" }
                                }]
                            }]
                        }]
                    }]
                }]
            }
        }"#;
        let parse = |s: &str| schema::parse_tileset(s.as_bytes()).unwrap();
        let mut tree = TileTree::build(&parse(host), ZUP_TO_BEVY, TreeFrame::Local).unwrap();
        // 100 m out: SSE ≈ 13 × geometric error, so the cut is the leaf and
        // the coarse band (16 px < SSE ≤ 64 × 16 px) holds both external roots.
        let cam = params(DVec3::new(0.0, 0.0, 100.0));
        let levels = SkipLevels::default();

        // Before the graft, the graft point is a childless content tile in the
        // cut: its tileset.json is fetched, never skipped.
        let mut sim = Sim::new(&tree);
        sim.frame(
            &tree,
            cam,
            Some(&levels),
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
        );
        assert!(sim.issue_order.contains(&2), "graft point 1 fetched");

        tree.graft(2, &parse(ext1), TreeFrame::Local).unwrap();
        tree.nodes[2].content_uri = None;
        tree.graft(4, &parse(ext2), TreeFrame::Local).unwrap();
        tree.nodes[4].content_uri = None;
        // 0 root (no content), 1 a, 2 graft, 3 e1, 4 graft, 5 e2, 6 16,
        // 7 8, 8 4, 9 2, 10 leaf.
        assert_eq!(tree.len(), 11);

        let mut off = Sim::new(&tree);
        off.run(
            &tree,
            cam,
            None,
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
            &mut |_, _| {},
        );
        assert_eq!(sorted(off.issue_order), vec![1, 3, 5, 6, 7, 8, 9, 10]);
        let mut on = Sim::new(&tree);
        let sel = on.run(
            &tree,
            cam,
            Some(&levels),
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
            &mut |_, _| {},
        );
        // a (shallowest), e1 (ratio 4 and base), 16 and 4 (ratio 4 steps
        // across the graft points), the leaf (the cut). e2 (32) is in the
        // coarse band but below the base, and 64 < 4 × 32: skipped.
        assert_eq!(sorted(on.issue_order), vec![1, 3, 6, 8, 10]);
        assert_eq!(sel.render, vec![10]);
    }

    /// The nine-level chain loaded with ratio 8 (levels 0, 3, 6 and the leaf).
    fn chain_zoomed_in(levels: &SkipLevels) -> (TileTree, Sim) {
        let tree = chain(&NINE);
        let mut sim = Sim::new(&tree);
        sim.run(
            &tree,
            params(DVec3::ZERO),
            Some(levels),
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
            &mut |_, _| {},
        );
        let ready: Vec<usize> = (0..tree.len())
            .filter(|&i| sim.content[i] == TileContent::Ready)
            .collect();
        assert_eq!(ready, vec![0, 3, 6, 8]);
        (tree, sim)
    }

    /// Zooming out to a level the rule skipped on the way in loads that
    /// level (the new cut) and nothing else, where the rule-free pass also
    /// loads the skipped level below it (protected too) and two skipped
    /// ancestors. The finer tile on screen stays until the new cut lands.
    #[test]
    fn zoom_out_loads_the_new_cut_not_the_skipped_levels() {
        let levels = SkipLevels {
            min_ratio: 8.0,
            ..SkipLevels::default()
        };
        let (tree, mut sim) = chain_zoomed_in(&levels);
        // 2 km out: level 4 (ge 16) is the cut, level 3 (ge 32) refines.
        let out = params(DVec3::new(0.0, 0.0, 2000.0));
        let pending = |sel: &Selection, sim: &Sim| -> Vec<usize> {
            sorted(
                sel.loads
                    .iter()
                    .map(|r| r.tile)
                    .filter(|&t| sim.content[t] == TileContent::Pending)
                    .collect(),
            )
        };
        let off = sim.select(&tree, out, None, &no_cull);
        assert_eq!(pending(&off, &sim), vec![1, 2, 4, 5]);
        let on = sim.select(&tree, out, Some(&levels), &no_cull);
        assert_eq!(pending(&on, &sim), vec![4]);
        assert_eq!(on.render, vec![6], "the finer tile stays on screen");

        let (sel, _) = sim.frame(
            &tree,
            out,
            Some(&levels),
            &no_cull,
            &no_fail,
            Landing::AllAtOnce,
        );
        assert_eq!(sel.render, vec![6]);
        let sel = sim.select(&tree, out, Some(&levels), &no_cull);
        assert_eq!(sel.render, vec![4], "the new cut, once it landed");
    }

    /// A load in flight stays requested (so the scheduler never aborts
    /// it) when the rule would skip it now: an intermediate above the cut,
    /// and one a small zoom-out put below the new cut.
    #[test]
    fn in_flight_loads_survive_a_small_zoom() {
        let levels = SkipLevels {
            min_ratio: 8.0,
            ..SkipLevels::default()
        };
        let (tree, mut sim) = chain_zoomed_in(&levels);
        let out = params(DVec3::new(0.0, 0.0, 2000.0));
        let requested = |sim: &Sim| -> Vec<usize> {
            sorted(
                sim.select(&tree, out, Some(&levels), &no_cull)
                    .loads
                    .iter()
                    .map(|r| r.tile)
                    .collect(),
            )
        };
        assert_eq!(requested(&sim), vec![4]);
        sim.in_flight[1] = true;
        sim.in_flight[5] = true;
        assert_eq!(requested(&sim), vec![1, 4, 5]);
    }

    #[test]
    fn screen_dwell_math() {
        let fov = std::f64::consts::FRAC_PI_4;
        let sweep = |r: f64, d: f64| fov + 2.0 * (r / d).atan();
        let tile = DVec3::new(0.0, 0.0, -100.0);
        // Sideways at 10 m/s, 100 m off: the tile crosses at 0.1 rad/s.
        let d = screen_dwell_s(
            DVec3::ZERO,
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::ZERO,
            tile,
            1.0,
            fov,
        );
        assert!((d - sweep(1.0, 100.0) / 0.1).abs() < 1e-9, "{d}");
        // The same motion with every length ×10: the same dwell.
        let d10 = screen_dwell_s(
            DVec3::ZERO,
            DVec3::new(100.0, 0.0, 0.0),
            DVec3::ZERO,
            tile * 10.0,
            10.0,
            fov,
        );
        assert!((d10 - d).abs() < 1e-9);
        // Orbit about the tile, looking at it: it never moves on screen.
        let orbit = screen_dwell_s(
            DVec3::new(100.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 10.0),
            DVec3::new(0.0, -0.1, 0.0),
            DVec3::ZERO,
            1.0,
            fov,
        );
        assert_eq!(orbit, f64::INFINITY);
        // A spin in place at 1 rad/s.
        let spin = screen_dwell_s(DVec3::ZERO, DVec3::ZERO, DVec3::Y, tile, 1.0, fov);
        assert!((spin - sweep(1.0, 100.0)).abs() < 1e-9);
        // A roll about the line of sight moves nothing across the screen.
        let roll = screen_dwell_s(DVec3::ZERO, DVec3::ZERO, DVec3::Z, tile, 1.0, fov);
        assert_eq!(roll, f64::INFINITY);
        // Inside the sphere, standing still, and nonsense: infinite.
        let inside = screen_dwell_s(DVec3::ZERO, DVec3::X * 1e6, DVec3::ZERO, tile, 200.0, fov);
        assert_eq!(inside, f64::INFINITY);
        let still = screen_dwell_s(DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, tile, 1.0, fov);
        assert_eq!(still, f64::INFINITY);
        let nan = screen_dwell_s(DVec3::NAN, DVec3::X, DVec3::ZERO, tile, 1.0, fov);
        assert_eq!(nan, f64::INFINITY);
        let nan_v = screen_dwell_s(DVec3::ZERO, DVec3::NAN, DVec3::ZERO, tile, 1.0, fov);
        assert_eq!(nan_v, f64::INFINITY);
    }

    /// 0 ADD (ge 200, Ready, on screen) > 1 (ge 100, Ready) > {2 (ge 50,
    /// Pending) > {3, 4 (Pending)}, 5 (Ready, on screen)}: a gap next to
    /// fine tiles on screen, under a Ready ADD tile.
    fn gap_under_a_ready_add_tile() -> (TileTree, Vec<TileContent>, History) {
        let mut tree = chain(&[200.0, 100.0, 50.0, 0.0]);
        tree.nodes[0].refine = Refine::Add;
        for (parent, x) in [(2, 1.0), (1, -3.0)] {
            let i = tree.len();
            tree.nodes.push(TileNode {
                parent: Some(parent),
                children: vec![],
                depth: tree.nodes[parent].depth + 1,
                geometric_error: 0.0,
                refine: Refine::Replace,
                content_uri: Some(format!("t{i}.glb")),
                volume: sphere(DVec3::new(x, 0.0, 0.0), 1.0),
                world_from_content: DMat4::IDENTITY,
                world_from_tile: DMat4::IDENTITY,
            });
            tree.nodes[parent].children.push(i);
        }
        use TileContent::{Pending, Ready};
        let content = vec![Ready, Ready, Pending, Pending, Pending, Ready];
        let mut history = History::default();
        history.resize(tree.len());
        history.rendered[0] = true;
        history.rendered[5] = true;
        (tree, content, history)
    }

    /// The ADD tile paints its own content, not the REPLACE area below it,
    /// so the skipped gap tile still loads Urgent, as it does without the
    /// rule.
    #[test]
    fn gap_under_a_ready_add_tile_still_fills_urgently() {
        let (tree, content, history) = gap_under_a_ready_add_tile();
        // Tile 2 refines and is skipped: 100 < 4 × 50, and above the base.
        let levels = SkipLevels::default();
        let in_flight = vec![false; tree.len()];
        let p = params(DVec3::new(0.0, 0.0, 50.0));
        let on = select_with(
            &tree,
            &content,
            &history,
            &no_cull,
            p,
            Some(SkipCtx::new(&levels, &in_flight)),
        );
        let off = select(&tree, &content, &history, &no_cull, p);
        for sel in [&on, &off] {
            assert!(
                sel.loads
                    .iter()
                    .any(|r| r.tile == 2 && r.priority == Priority::Urgent),
                "the gap tile loads Urgent: {:?}",
                sel.loads
            );
        }
    }

    /// The fly-past filter spares the Urgent fill of a gap under a rendered
    /// ADD tile, with and without skip levels, and judges the finer tiles
    /// under that fill.
    #[test]
    fn fly_past_spares_a_gap_under_a_ready_add_tile() {
        let (tree, content, history) = gap_under_a_ready_add_tile();
        let n = tree.len();
        let levels = SkipLevels::default();
        let in_flight = vec![false; n];
        let p = params(DVec3::new(0.0, 0.0, 50.0));
        let slots: Vec<crate::TileSlot> = content
            .iter()
            .map(|&c| match c {
                TileContent::Ready => crate::TileSlot::Ready {
                    entity: None,
                    bytes: 1,
                    cpu_bytes: 1,
                    feature_bytes: 0,
                },
                _ => crate::TileSlot::NotLoaded,
            })
            .collect();
        for skip in [None, Some(SkipCtx::new(&levels, &in_flight))] {
            let sel = select_with(&tree, &content, &history, &no_cull, p, skip);
            assert_eq!(sel.render, vec![0, 5]);
            let mut rendered = vec![false; n];
            for &t in &sel.render {
                rendered[t] = true;
            }
            let exempt = crate::fly_past_exempt(&tree, &rendered, &sel.touched, &slots, &sel.loads);
            for r in &sel.loads {
                let fill = r.tile == 2 && r.priority == Priority::Urgent;
                assert_eq!(exempt[r.tile], fill, "{:?}: {exempt:?}", sel.loads);
            }
            assert!(
                sel.loads.iter().any(|r| r.tile == 2),
                "the gap loads: {:?}",
                sel.loads
            );
        }
    }

    /// Zooming out with skip levels on, a spot below the new cut under a
    /// Ready ADD tile paints nothing of the REPLACE area, so the protected
    /// tile (the new cut) loads Urgent, and the fly-past filter spares it.
    #[test]
    fn a_gap_under_a_ready_add_tile_below_a_zoom_out_makes_the_new_cut_urgent() {
        // 0 (ge 1, Pending, refined last frame) > 1 ADD (ge 1000, Ready) > 2
        // (ge 300, Pending). 1 km out tile 0 stops refining and tile 1
        // refines; 1000 < 4 × 300, so tile 2 is skipped below the new cut.
        let mut tree = chain(&[1.0, 1000.0, 300.0]);
        tree.nodes[1].refine = Refine::Add;
        use TileContent::{Pending, Ready};
        let content = [Pending, Ready, Pending];
        let mut history = History::default();
        history.resize(3);
        history.refined[0] = true;
        history.rendered[1] = true;
        let levels = SkipLevels::default();
        let in_flight = [false; 3];
        let sel = select_with(
            &tree,
            &content,
            &history,
            &no_cull,
            params(DVec3::new(0.0, 0.0, 1000.0)),
            Some(SkipCtx::new(&levels, &in_flight)),
        );
        assert_eq!(sel.render, vec![1]);
        assert!(
            sel.loads
                .iter()
                .any(|r| r.tile == 0 && r.priority == Priority::Urgent),
            "the new cut loads Urgent: {:?}",
            sel.loads
        );
        let ready = crate::TileSlot::Ready {
            entity: None,
            bytes: 1,
            cpu_bytes: 1,
            feature_bytes: 0,
        };
        let slots = [
            crate::TileSlot::NotLoaded,
            ready,
            crate::TileSlot::NotLoaded,
        ];
        let exempt = crate::fly_past_exempt(
            &tree,
            &[false, true, false],
            &sel.touched,
            &slots,
            &sel.loads,
        );
        assert!(exempt[0], "the fill is spared");
    }

    /// A content-free node inside the coarse band (a graft point) does not
    /// close the coarse base: the first content tile below it (the external
    /// root) is the base, and loads although the ratio would skip it.
    #[test]
    fn a_content_free_node_does_not_close_the_coarse_base() {
        let mut tree = chain(&[256.0, 72.0, 70.0, 16.0, 4.0, 0.0]);
        tree.nodes[1].content_uri = None;
        let mut sim = Sim::new(&tree);
        sim.content[0] = TileContent::Ready;
        // 100 m out: SSE ~3700 px for tile 0, above the band (64 × 16 px);
        // ~990 px for the graft point and ~940 px for tile 2, inside it.
        // 256 < 4 × 70, so the ratio alone would skip tile 2.
        let sel = sim.select(
            &tree,
            params(DVec3::new(0.0, 0.0, 100.0)),
            Some(&SkipLevels::default()),
            &no_cull,
        );
        assert!(
            sel.loads.iter().any(|r| r.tile == 2),
            "the external root loads as the base: {:?}",
            sel.loads
        );
    }

    /// The fly-past filter never holds back the fill of an area that paints
    /// nothing, over generated trees, with and without skip levels, random
    /// loads in flight and random camera motions. For every visited Pending
    /// tile that stops refining (it is where the cut wants content) with no
    /// rendered REPLACE tile at or above it and no rendered tile below it,
    /// some request on its path from the root goes ahead: it is in flight,
    /// the filter spares it, or it stays on screen long enough. A rendered
    /// ADD tile above does not paint the area, so such tiles are checked
    /// too.
    #[test]
    fn fly_past_never_holds_back_the_fill_of_an_empty_area() {
        let (mut checked, mut under_add) = (0usize, 0usize);
        for seed in 0..5000 {
            let case = generated_case(seed);
            let n = case.tree.len();
            let mut rng = Rng::new(seed ^ 0xF1F1);
            let in_flight: Vec<bool> = case
                .content
                .iter()
                .map(|&c| c == TileContent::Pending && rng.chance(0.2))
                .collect();
            let levels = SkipLevels {
                min_ratio: rng.range(1.5, 8.0),
                base_factor: rng.range(1.0, 64.0),
            };
            let sel = if rng.chance(0.5) {
                skip_select(&case, &levels, &in_flight)
            } else {
                let culled = |i: usize| case.culled[i];
                select(
                    &case.tree,
                    &case.content,
                    &case.history,
                    &culled,
                    case.params,
                )
            };
            let mut rendered = vec![false; n];
            for &t in &sel.render {
                rendered[t] = true;
            }
            let slots: Vec<crate::TileSlot> = (0..n)
                .map(|i| match case.content[i] {
                    TileContent::Ready => crate::TileSlot::Ready {
                        entity: None,
                        bytes: 1,
                        cpu_bytes: 1,
                        feature_bytes: 0,
                    },
                    TileContent::Pending if in_flight[i] => {
                        crate::TileSlot::InFlight { generation: 1 }
                    }
                    TileContent::Failed => crate::TileSlot::Failed,
                    _ => crate::TileSlot::NotLoaded,
                })
                .collect();
            let exempt =
                crate::fly_past_exempt(&case.tree, &rendered, &sel.touched, &slots, &sel.loads);
            let r = |lo: f64, hi: f64, rng: &mut Rng| {
                DVec3::new(rng.range(lo, hi), rng.range(lo, hi), rng.range(lo, hi))
            };
            let vel = r(-1000.0, 1000.0, &mut rng);
            let spin = r(-2.0, 2.0, &mut rng);
            let min_dwell = rng.range(0.5, 60.0);
            let mut goes = vec![false; n];
            for req in &sel.loads {
                let (center, radius) = case.tree.nodes[req.tile].volume.bounding_sphere();
                let dwell = screen_dwell_s(case.params.cam_pos, vel, spin, center, radius, 0.785);
                goes[req.tile] = in_flight[req.tile] || exempt[req.tile] || dwell >= min_dwell;
            }
            let path = |mut t: usize| {
                let mut p = vec![t];
                while let Some(up) = case.tree.nodes[t].parent {
                    p.push(up);
                    t = up;
                }
                p
            };
            let below = |a: usize, t: usize| path(t)[1..].contains(&a);
            for t in 0..n {
                if !sel.touched[t]
                    || sel.refined[t]
                    || case.content[t] != TileContent::Pending
                    || path(t)
                        .iter()
                        .any(|&a| rendered[a] && case.tree.nodes[a].refine == Refine::Replace)
                    || (0..n).any(|d| rendered[d] && below(t, d))
                {
                    continue;
                }
                checked += 1;
                under_add += usize::from(path(t).iter().any(|&a| rendered[a]));
                assert!(
                    path(t).iter().any(|&a| goes[a]),
                    "seed {seed}: tile {t} paints nothing and its fill is held back"
                );
            }
        }
        assert!(checked > 1000, "only {checked} empty areas generated");
        assert!(
            under_add > 100,
            "only {under_add} empty areas under a rendered ADD tile"
        );
    }
}
