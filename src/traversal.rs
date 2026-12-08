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
//! 6. Load priorities — Urgent (camera inside volume, or a hole to fill),
//!    then Progressive (the coarse view, when enabled), Descend (refinement
//!    frontier), Normal (current cut), then Preload (ancestors of the cut) —
//!    recomputed every frame; the scheduler in `lib.rs` diffs against
//!    in-flight requests and drops the ones that fell out of the cut.
//! 7. Optional CesiumJS request policies, all off by default (see
//!    [`SelectParams`]): skipping levels of detail ([`SkipLod`]), the coarse
//!    view first, no requests for small tiles while the camera moves, and the
//!    centre of the view first ([`Foveated`]).
//!
//! Everything here is pure data + math (no ECS, no IO) so the decision logic
//! is unit-tested without rendering.

use bevy::math::{DMat4, DVec3, DVec4};

use super::geo;
use super::geodesy;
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
    /// The root's lowest and highest heights above the ellipsoid (metres)
    /// when its bounding volume is a region in a georeferenced tree, which
    /// the region's ECEF volume does not keep; `None` otherwise. The dynamic
    /// screen-space error measures the camera's height against them.
    pub root_heights: Option<(f64, f64)>,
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
        tree.root_heights = match tileset.root.bounding_volume.kind() {
            Some(VolumeKind::Region([.., min_height, max_height])) if frame == TreeFrame::Ecef => {
                Some((min_height, max_height))
            }
            _ => None,
        };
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

/// CesiumJS's skipping of levels of detail (`skipLevelOfDetail`). Once a
/// tile's screen-space error is below [`base_sse_px`](Self::base_sse_px), the
/// traversal loads only the descendants whose error is
/// [`skip_sse_factor`](Self::skip_sse_factor) times smaller than that of the
/// nearest ancestor with content, and that sit more than
/// [`skip_levels`](Self::skip_levels) levels below it. The content of the
/// levels in between is never downloaded. The tiles where refinement stops
/// always load.
///
/// One difference from CesiumJS: a tile without content of its own (a grafted
/// external tileset, a structural interior) passes its parent's reference on,
/// where CesiumJS makes it the reference. CesiumJS draws each finer tile over
/// its loaded ancestor as soon as it arrives. This crate shows one level at a
/// time and swaps only when the whole area is ready, and photorealistic
/// tilesets nest an external tileset every few levels. Resetting the
/// reference there would leave no intermediate level between the coarse base
/// levels and the final ones, so the coarse stand-in would stay on screen far
/// longer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkipLod {
    /// CesiumJS `baseScreenSpaceError` (px): every tile whose error is above
    /// this, or above the refine threshold when that is larger, loads level
    /// by level. Default 1024.
    pub base_sse_px: f64,
    /// CesiumJS `skipScreenSpaceErrorFactor`. Default 16.
    pub skip_sse_factor: f64,
    /// CesiumJS `skipLevels`: the levels skipped at least. Default 1.
    pub skip_levels: u32,
}

impl Default for SkipLod {
    /// CesiumJS's defaults.
    fn default() -> Self {
        Self {
            base_sse_px: 1024.0,
            skip_sse_factor: 16.0,
            skip_levels: 1,
        }
    }
}

/// CesiumJS's foveated screen-space error (`foveatedScreenSpaceError`): loads
/// away from the centre of the view sort after the others, and do not start
/// until the camera has been still for [`time_delay_s`](Self::time_delay_s).
/// As in CesiumJS it applies to replaced tiles only while levels are skipped
/// ([`SkipLod`]), never to the coarse view's tiles, and always to additive
/// tiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Foveated {
    /// CesiumJS `foveatedConeSize`: the share of the view, measured from its
    /// centre, whose tiles are never held back. 0 to 1; 1 turns the rule off.
    /// Default 0.1.
    pub cone_size: f64,
    /// CesiumJS `foveatedMinimumScreenSpaceErrorRelaxation` (px). Just outside
    /// the cone, a tile whose error is below the refine threshold minus this
    /// is not held back; that bound falls linearly to 0 at the edge of the
    /// view. Default 0.
    pub min_relaxation_px: f64,
    /// CesiumJS `foveatedTimeDelay` (seconds). Default 0.2.
    pub time_delay_s: f64,
}

impl Default for Foveated {
    /// CesiumJS's defaults.
    fn default() -> Self {
        Self {
            cone_size: 0.1,
            min_relaxation_px: 0.0,
            time_delay_s: 0.2,
        }
    }
}

/// CesiumJS's dynamic screen-space error (`dynamicScreenSpaceError`): in a
/// view toward the horizon from low down, a tile's error is lowered more the
/// farther the tile is, by at most [`factor`](Self::factor) pixels, so distant
/// tiles refine less. A tile `d` metres away loses
/// `factor × (1 − e^−(d·ρ)²)`, where the density `ρ` is
/// [`density`](Self::density) scaled each frame by how level the view is and
/// how low the camera is in the tileset's height range
/// ([`frame_density`](Self::frame_density)).
///
/// One difference from CesiumJS: how level the view is and how high the camera
/// is are measured against the up direction and the height at the camera
/// itself. CesiumJS takes both from the root's bounding volume: for a root box
/// around the whole Earth, as in Google's Photorealistic 3D Tiles, that makes
/// the polar axis its "up" and the distance along that axis its "height", so
/// its effect follows latitude and heading rather than the camera's altitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicSse {
    /// CesiumJS `dynamicScreenSpaceErrorDensity`. Default 0.0002.
    pub density: f64,
    /// CesiumJS `dynamicScreenSpaceErrorFactor` (px): the most a tile's error
    /// is lowered. In physical pixels, like the error itself. Default 24.
    pub factor: f64,
    /// CesiumJS `dynamicScreenSpaceErrorHeightFalloff`: the share of the
    /// height range, from its bottom, in which the lowering is at full
    /// strength. Above it the lowering fades, to none at the top. Default
    /// 0.25.
    pub height_falloff: f64,
    /// The top of the height range, in metres above the ground at the
    /// georeference origin, for a georeferenced tileset whose root has no
    /// heights of its own (a box or a sphere, not a region); the range starts
    /// at that ground. Not a CesiumJS option. Default 850: the tallest
    /// building, 828 m, and a margin.
    pub top_height_m: f64,
}

impl Default for DynamicSse {
    /// CesiumJS's defaults, and an 850 m height range.
    fn default() -> Self {
        Self {
            density: 2.0e-4,
            factor: 24.0,
            height_falloff: 0.25,
            top_height_m: 850.0,
        }
    }
}

impl DynamicSse {
    /// This frame's density (CesiumJS's computed density) for a camera
    /// looking along `forward`, with `up` the up direction at the camera, at
    /// `height` in a tileset whose heights run from `bottom` to `top`.
    pub fn frame_density(
        &self,
        forward: DVec3,
        up: DVec3,
        height: f64,
        bottom: f64,
        top: f64,
    ) -> f64 {
        let close = bottom + (top - bottom) * self.height_falloff;
        let span = top - close;
        let high = if span > 0.0 {
            ((height - close) / span).clamp(0.0, 1.0)
        } else if height > close {
            1.0
        } else {
            0.0
        };
        let level = 1.0
            - forward
                .normalize_or_zero()
                .dot(up.normalize_or_zero())
                .abs();
        self.density * level * (1.0 - high)
    }

    /// This frame's [`DynamicError`] for `tree`, for a camera at `cam_pos`
    /// looking along `cam_forward`, both in the tree's frame; `None` for a
    /// tree without a root. `ground_height_m` is the camera's height above
    /// the ground at the georeference origin.
    ///
    /// - A georeferenced tree whose root is a region: the up direction and
    ///   the height above the ellipsoid at the camera, against the region's
    ///   heights, as in CesiumJS.
    /// - Any other georeferenced tree: the up direction at the camera and
    ///   `ground_height_m`, against `0..top_height_m`.
    /// - A local tree: the root frame's Z as up and the camera's Z in that
    ///   frame, against the root volume's centre ± its Z half-axis or radius,
    ///   as in CesiumJS.
    pub fn frame_error(
        &self,
        tree: &TileTree,
        frame: TreeFrame,
        cam_pos: DVec3,
        cam_forward: DVec3,
        ground_height_m: f64,
    ) -> Option<DynamicError> {
        let root = tree.nodes.first()?;
        let density = match frame {
            TreeFrame::Ecef => {
                let (lat, lon, height) = geodesy::ecef_to_geodetic(cam_pos.x, cam_pos.y, cam_pos.z);
                let up = geodesy::ellipsoid_normal(lat, lon);
                match tree.root_heights {
                    Some((bottom, top)) => self.frame_density(cam_forward, up, height, bottom, top),
                    None => {
                        self.frame_density(cam_forward, up, ground_height_m, 0.0, self.top_height_m)
                    }
                }
            }
            TreeFrame::Local => {
                let local_from_tree = root.world_from_tile.inverse();
                let (centre, half_height) = match root.volume {
                    WorldVolume::Sphere { center, radius } => (center, radius),
                    WorldVolume::Obb { center, half_axes } => (center, half_axes[2].length()),
                };
                let centre_z = local_from_tree.transform_point3(centre).z;
                self.frame_density(
                    local_from_tree.transform_vector3(cam_forward),
                    DVec3::Z,
                    local_from_tree.transform_point3(cam_pos).z,
                    centre_z - half_height,
                    centre_z + half_height,
                )
            }
        };
        Some(DynamicError {
            density,
            factor_px: self.factor,
        })
    }
}

/// One tileset's dynamic screen-space error for one frame ([`DynamicSse`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicError {
    /// [`DynamicSse::frame_density`] for this frame.
    pub density: f64,
    /// [`DynamicSse::factor`].
    pub factor_px: f64,
}

impl DynamicError {
    /// How much a tile's error of `raw_sse` px is lowered when the tile is
    /// `dist` metres away: CesiumJS's `fog(dist, density) × factor`. An error
    /// of 0 is not lowered, so it stays 0 for the rules that read a 0 as "no
    /// error of its own", and an infinite one (the camera inside the tile)
    /// stays infinite.
    pub fn lowering_px(&self, raw_sse: f64, dist: f64) -> f64 {
        if raw_sse == 0.0 || raw_sse.is_infinite() {
            return 0.0;
        }
        let scaled = dist * self.density;
        self.factor_px * (1.0 - (-(scaled * scaled)).exp())
    }
}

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
    /// Skip levels of detail ([`SkipLod`]); `None` loads every level.
    pub skip_lod: Option<SkipLod>,
    /// CesiumJS `progressiveResolutionHeightFraction`: the tiles a screen this
    /// fraction as tall would need (a coarse but complete view) load at
    /// [`Priority::Progressive`], ahead of the rest. Values outside (0, 0.5]
    /// turn it off, as in CesiumJS.
    pub progressive_resolution_height_fraction: f64,
    /// CesiumJS `cullRequestsWhileMovingMultiplier`: a load is
    /// [deferred](LoadRequest::deferred) while `multiplier × camera_movement /
    /// max(2 × tile radius, 1) ≥ 1`, so small tiles wait during a camera
    /// flight while large ones still load. `0` turns it off.
    pub cull_requests_while_moving_multiplier: f64,
    /// How far the camera moved since the previous frame, in this tileset's
    /// frame. The caller passes the previous frame's movement when this
    /// frame's is 0, as CesiumJS does.
    pub camera_movement: f64,
    /// Hold back loads away from the centre of the view ([`Foveated`]).
    pub foveated: Option<Foveated>,
    /// The wider of the camera's vertical and horizontal fields of view
    /// (radians), the angle CesiumJS sizes the foveated cone from.
    pub fov_rad: f64,
    /// Seconds since the camera last moved; `None` without a clock, which
    /// turns the foveated hold-back off.
    pub since_camera_moved_s: Option<f64>,
    /// This frame's dynamic screen-space error ([`DynamicSse`]); `None` turns
    /// it off.
    pub dynamic_error: Option<DynamicError>,
}

impl SelectParams {
    /// The coarse view's height fraction, when it is in CesiumJS's valid range.
    fn progressive_fraction(&self) -> Option<f64> {
        let f = self.progressive_resolution_height_fraction;
        (f > 0.0 && f <= 0.5).then_some(f)
    }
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

/// Load-priority tiers, highest first. `Ord`: `Urgent < Progressive < Descend
/// < Normal < Preload` so an ascending sort puts the most important requests
/// first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    /// Camera inside the tile's bounding volume.
    Urgent,
    /// Part of the coarse view (CesiumJS's progressive resolution, see
    /// [`SelectParams::progressive_resolution_height_fraction`]): a tile the
    /// coarse view refines through, or one where it stops. Loading these
    /// first completes a coarse view of the whole screen before any area
    /// refines to full detail.
    Progressive,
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
    /// Not to be started this frame: the camera moves too fast for the tile's
    /// size ([`SelectParams::cull_requests_while_moving_multiplier`]), or the
    /// tile is [off-centre](Self::off_centre) and the camera moved too
    /// recently. The load stays wanted, so one already in flight goes on.
    pub deferred: bool,
    /// Away from the centre of the view ([`Foveated`]): sorts after the other
    /// loads of its tier.
    pub off_centre: bool,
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
    /// Skipping levels only ([`SelectParams::skip_lod`]): Ready tiles where
    /// refinement stops that are not rendered this frame, because a coarser
    /// tile paints their area until the rest of it arrives. One such swap can
    /// span many levels and many tiles, so the caller keeps these resident
    /// and spawned until it lands.
    pub ready_waiting: Vec<bool>,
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
    /// Content exists but isn't displayable yet, and is not known to be in
    /// flight.
    Pending,
    /// Content requested and in flight; not displayable yet either. Skipping
    /// levels keeps such a tile wanted, so a zoom does not abort it halfway.
    Loading,
    /// Content decoded + spawned; can be made visible this frame.
    Ready,
    /// Terminal decode/fetch failure — never displayable, never re-queued.
    Failed,
}

impl TileContent {
    /// "Nothing further to wait for": ready, content-free, or terminally
    /// failed. The coverage test for kicking.
    fn settled(self) -> bool {
        !self.loadable()
    }

    fn loadable(self) -> bool {
        matches!(self, TileContent::Pending | TileContent::Loading)
    }
}

struct Ctx<'a, F: Fn(usize) -> bool> {
    tree: &'a TileTree,
    content: &'a [TileContent],
    history: &'a History,
    culled: &'a F,
    params: SelectParams,
}

struct VisitOut {
    /// The subtree paints its whole footprint (or has nothing to paint).
    covered: bool,
    /// Some tile of the selected subtree cut was rendered last frame.
    any_rendered_last: bool,
}

/// What a tile passes down to its children during one pass.
#[derive(Debug, Clone, Copy)]
struct Inherit {
    /// Skipping levels: the nearest ancestor with content that is Ready, in
    /// flight, or requested in this pass, as `(screen-space error, depth)`.
    /// Tiles without content, and failed ones, pass their parent's on (see
    /// [`SkipLod`] for why that departs from CesiumJS).
    anchor: Option<(f64, u32)>,
    /// The parent's screen-space error, which the foveated rule uses for a
    /// tile whose own error is 0, as CesiumJS does.
    parent_sse: Option<f64>,
    /// The parent belongs to the coarse view: its error on the coarse view's
    /// shorter screen is still above its threshold.
    parent_in_coarse_view: bool,
    /// The parent refines by its own error (or has no content to show). A
    /// tile under it where refinement stops is the natural end of the cut.
    parent_refines: bool,
    /// Skipping levels, zooming out: a tile above is loading as the new end of
    /// the cut, so the tiles below it, which were skipped on the way in, load
    /// nothing and only keep showing what is already Ready.
    zoom_out_above: bool,
}

impl Inherit {
    const ROOT: Inherit = Inherit {
        anchor: None,
        parent_sse: None,
        parent_in_coarse_view: false,
        parent_refines: true,
        zoom_out_above: false,
    };
}

/// Per-tile working state of one pass, beside the public [`Selection`].
struct Scratch {
    /// The tile's load may not start this frame ([`LoadRequest::deferred`]).
    deferred: Vec<bool>,
    /// The tile is away from the centre of the view
    /// ([`LoadRequest::off_centre`]).
    off_centre: Vec<bool>,
    /// The skip rule wants the tile's content; always true when levels are not
    /// skipped. The Preload pass loads only such ancestors.
    skip_wanted: Vec<bool>,
    /// Skipping levels: hole fills, as `(tile, load key)`. A skipped tile on a
    /// path that nothing paints records itself here, replacing the ones
    /// recorded below it, so each such path keeps only its shallowest tile
    /// that can load. A tile that cannot load passes them on. A tile above
    /// either loads them Urgent (when nothing else will paint that area) or
    /// drops them (when it paints the area itself).
    holes: Vec<(usize, f64)>,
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
    let n = tree.nodes.len();
    debug_assert_eq!(content.len(), n);
    let mut sel = Selection {
        render: Vec::new(),
        loads: Vec::new(),
        refined: vec![false; n],
        touched: vec![false; n],
        covered: false,
        ready_waiting: vec![false; n],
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
    };
    let mut scratch = Scratch {
        deferred: vec![false; n],
        off_centre: vec![false; n],
        skip_wanted: vec![true; n],
        holes: Vec::new(),
    };
    sel.covered = visit(&ctx, 0, &mut sel, &mut scratch, Inherit::ROOT).covered;
    // Nothing paints part of the view at all: load the hole fills now.
    if !sel.covered {
        flush_holes(&mut sel, &mut scratch, 0);
    }
    for &t in &sel.render {
        sel.ready_waiting[t] = false;
    }

    // Preload tier: ancestors of the rendered cut that have unloaded content.
    // REPLACE refinement means a loaded ancestor gives instant zoom-out (and a
    // kick target) — basemap's "ancestors trickle in last" tier, generalized.
    // EVERY ancestor is marked touched (not just loadable ones): a READY
    // parent chain must stay resident, or kicks land on a much coarser
    // ancestor and the view collapses several levels while children stream.
    // When levels are skipped, only the ancestors the skip rule wants load.
    let mut queued = vec![false; n];
    for req in &sel.loads {
        queued[req.tile] = true;
    }
    for i in 0..sel.render.len() {
        let mut at = tree.nodes[sel.render[i]].parent;
        while let Some(p) = at {
            sel.touched[p] = true;
            if ctx.content[p].loadable() && !queued[p] && scratch.skip_wanted[p] {
                queued[p] = true;
                let dist = tree.nodes[p].volume.distance_to(params.cam_pos);
                sel.loads.push(LoadRequest {
                    tile: p,
                    priority: Priority::Preload,
                    key: load_key(&ctx, p, dist),
                    deferred: scratch.deferred[p],
                    off_centre: scratch.off_centre[p],
                });
            }
            at = tree.nodes[p].parent;
        }
    }

    sel.loads.sort_by(|a, b| {
        (a.priority, a.off_centre, a.key)
            .partial_cmp(&(b.priority, b.off_centre, b.key))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    sel
}

/// Load the hole fills recorded since `mark` at Urgent priority, and forget
/// them.
fn flush_holes(sel: &mut Selection, scratch: &mut Scratch, mark: usize) {
    for (tile, key) in scratch.holes.drain(mark..) {
        sel.loads.push(LoadRequest {
            tile,
            priority: Priority::Urgent,
            key,
            deferred: scratch.deferred[tile],
            off_centre: scratch.off_centre[tile],
        });
    }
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

/// Queue `tile`'s load when it has content still to come. `progressive` puts
/// a load that would be Normal in the coarse view's tier instead; the Descend
/// upgrade in `visit` only touches Normal loads, so it leaves that alone.
fn push_load<F: Fn(usize) -> bool>(
    ctx: &Ctx<'_, F>,
    sel: &mut Selection,
    scratch: &Scratch,
    tile: usize,
    dist: f64,
    progressive: bool,
) {
    if ctx.content[tile].loadable() {
        let priority = if dist <= INSIDE_EPS {
            Priority::Urgent
        } else if progressive {
            Priority::Progressive
        } else {
            Priority::Normal
        };
        sel.loads.push(LoadRequest {
            tile,
            priority,
            key: load_key(ctx, tile, dist),
            deferred: scratch.deferred[tile],
            off_centre: scratch.off_centre[tile],
        });
    }
}

/// `(deferred, off_centre)` for a tile's load: CesiumJS's request culling
/// while the camera moves, and its foveated hold-back.
fn request_flags<F: Fn(usize) -> bool>(
    ctx: &Ctx<'_, F>,
    node: &TileNode,
    sse: f64,
    threshold: f64,
    progressive: bool,
    parent_sse: Option<f64>,
) -> (bool, bool) {
    let p = &ctx.params;
    let (center, radius) = node.volume.bounding_sphere();
    let moving = p.cull_requests_while_moving_multiplier > 0.0
        && p.cull_requests_while_moving_multiplier * p.camera_movement / (2.0 * radius).max(1.0)
            >= 1.0;
    let Some(foveated) = p.foveated else {
        return (moving, false);
    };
    let applies = node.refine == Refine::Add || (p.skip_lod.is_some() && !progressive);
    let off_centre =
        applies && foveated_off_centre(p, &foveated, center, radius, sse, threshold, parent_sse);
    let recently_moved = p
        .since_camera_moved_s
        .is_some_and(|s| s < foveated.time_delay_s);
    (moving || (off_centre && recently_moved), off_centre)
}

/// CesiumJS's `isPriorityDeferred` for one tile: away from the view's centre
/// by more than the cone, with an error above a bound that falls from the
/// threshold (less the minimum relaxation) at the cone's edge to 0 at the
/// view's edge.
fn foveated_off_centre(
    p: &SelectParams,
    foveated: &Foveated,
    center: DVec3,
    radius: f64,
    sse: f64,
    threshold: f64,
    parent_sse: Option<f64>,
) -> bool {
    if foveated.cone_size >= 1.0 {
        return false;
    }
    // 1 − |cos| of the angle between the view axis and the sphere's point
    // nearest to it; 0 when the axis passes through the sphere.
    let forward = p.cam_forward;
    let depth = (center - p.cam_pos).dot(forward);
    let to_axis = p.cam_pos + forward * depth - center;
    let off_axis = to_axis.length();
    let factor = if off_axis > radius {
        let nearest = center + to_axis / off_axis * radius;
        1.0 - forward.dot((nearest - p.cam_pos).normalize_or_zero()).abs()
    } else {
        0.0
    };
    let max_factor = 1.0 - (p.fov_rad * 0.5).cos();
    let cone = foveated.cone_size.max(0.0) * max_factor;
    if factor <= cone {
        return false;
    }
    let t = ((factor - cone) / (max_factor - cone)).clamp(0.0, 1.0);
    let relaxation = foveated.min_relaxation_px + (threshold - foveated.min_relaxation_px) * t;
    let sse = match parent_sse {
        Some(parent) if sse == 0.0 => parent * 0.5,
        _ => sse,
    };
    threshold - relaxation <= sse
}

fn visit<F: Fn(usize) -> bool>(
    ctx: &Ctx<'_, F>,
    i: usize,
    sel: &mut Selection,
    scratch: &mut Scratch,
    inh: Inherit,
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
    let raw_sse = screen_space_error(node.geometric_error, dist, ctx.params.k_px);
    // CesiumJS's dynamic screen-space error ([`DynamicSse`]), measured from the
    // distance to the tile's own volume, not floored at the camera's height,
    // as CesiumJS measures it.
    let lowering = ctx.params.dynamic_error.map_or(0.0, |dynamic| {
        dynamic.lowering_px(raw_sse, node.volume.distance_to(ctx.params.cam_pos))
    });
    let sse = raw_sse - lowering;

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
    let refines = !node.children.is_empty() && (sse > threshold || node.content_uri.is_none());
    let mut wants_refine = refines;
    let content = ctx.content[i];
    let skip = ctx.params.skip_lod;

    // The coarse view (CesiumJS's progressive resolution): the error on a
    // screen `fraction` as tall is the raw error × `fraction`, since the error
    // grows with the viewport height, less the whole dynamic lowering, as in
    // CesiumJS. Tiles the coarse view refines through, and those where it
    // stops, load first.
    let fraction = ctx.params.progressive_fraction();
    let in_coarse_view = fraction.is_some_and(|f| raw_sse * f - lowering > threshold);
    let coarse_view_leaf = fraction.is_some() && !in_coarse_view && inh.parent_in_coarse_view;
    let progressive = in_coarse_view || coarse_view_leaf;

    let (deferred, off_centre) =
        request_flags(ctx, node, sse, threshold, progressive, inh.parent_sse);
    scratch.deferred[i] = deferred;
    scratch.off_centre[i] = off_centre;

    // Skipping levels ([`SkipLod`]), decided on entry because the children
    // take this tile as their anchor when it is wanted. A replaced tile with
    // content is wanted when it is a base level (no anchor yet, or an error
    // above the base), when it is far enough below its anchor, when it is
    // where the coarse view stops (so it paints while the rest loads), or
    // when it is already in flight (so a zoom does not abort it halfway).
    let mut skip_wanted = match (skip, inh.anchor) {
        _ if inh.zoom_out_above => false,
        (Some(s), Some((anchor_sse, anchor_depth)))
            if node.refine == Refine::Replace && node.content_uri.is_some() =>
        {
            sse > s.base_sse_px.max(threshold)
                || (sse < anchor_sse / s.skip_sse_factor
                    && node.depth > anchor_depth + s.skip_levels)
                || coarse_view_leaf
                || content == TileContent::Loading
        }
        _ => true,
    };

    // Zoom-out protection: this tile became the desired cut but its
    // content isn't here yet — keep refining (descendants stay visible) while
    // the coarser content loads. When levels are skipped, the tiles below the
    // new end of the cut were mostly skipped on the way in, and every one of
    // them refined last frame: only the tile where refinement now stops by
    // its own error loads, and nothing below it.
    let mut zoom_out_here = false;
    if !wants_refine && !node.children.is_empty() && ctx.history.refined[i] && !content.settled() {
        wants_refine = true;
        if skip.is_none() {
            push_load(ctx, sel, scratch, i, dist, progressive);
        } else if inh.parent_refines && !inh.zoom_out_above {
            skip_wanted = true;
            zoom_out_here = true;
            push_load(ctx, sel, scratch, i, dist, progressive);
        }
    }
    scratch.skip_wanted[i] = skip_wanted;

    let anchor = match content {
        _ if skip.is_none() || node.content_uri.is_none() => inh.anchor,
        TileContent::Ready | TileContent::Loading => Some((sse, node.depth)),
        TileContent::Pending if skip_wanted && !deferred => Some((sse, node.depth)),
        _ => inh.anchor,
    };
    let child = Inherit {
        anchor,
        parent_sse: Some(sse),
        parent_in_coarse_view: in_coarse_view,
        parent_refines: refines,
        zoom_out_above: inh.zoom_out_above || zoom_out_here,
    };

    if !wants_refine {
        // Render this tile (leaves always land here).
        if !inh.zoom_out_above {
            push_load(ctx, sel, scratch, i, dist, progressive);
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
        if content == TileContent::Ready {
            sel.render.push(i);
            // `select` clears this again for the tiles that stay rendered.
            if skip.is_some() {
                sel.ready_waiting[i] = true;
            }
        }
        return VisitOut {
            covered: content.settled(),
            any_rendered_last: ctx.history.rendered[i],
        };
    }

    sel.refined[i] = true;

    if node.refine == Refine::Add {
        // Additive refinement: the parent renders alongside its children —
        // no replacement, so no kicking either.
        if !inh.zoom_out_above {
            push_load(ctx, sel, scratch, i, dist, progressive);
        }
        if content == TileContent::Ready {
            sel.render.push(i);
        }
        let holes = scratch.holes.len();
        let mut any_last = ctx.history.rendered[i];
        for &c in &node.children {
            if (ctx.culled)(c) {
                continue;
            }
            any_last |= visit(ctx, c, sel, scratch, child).any_rendered_last;
        }
        // An additive tile does not stand in for its children, so no tile
        // above fills a hole they leave: load the hole fills now.
        flush_holes(sel, scratch, holes);
        return VisitOut {
            covered: content.settled(),
            any_rendered_last: any_last,
        };
    }

    // REPLACE refinement.
    let checkpoint = sel.render.len();
    let holes = scratch.holes.len();
    let mut all_covered = true;
    let mut any_last = false;
    for &c in &node.children {
        if (ctx.culled)(c) {
            continue;
        }
        let v = visit(ctx, c, sel, scratch, child);
        all_covered &= v.covered;
        any_last |= v.any_rendered_last;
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
    //    When levels are skipped, the area that just came into view has no
    //    such backstop below it, since the tiles between were skipped: its
    //    hole fill loads now, or that area stays empty until every final tile
    //    in it has arrived.
    if any_last {
        if skip_wanted && !inh.zoom_out_above {
            push_load(ctx, sel, scratch, i, dist, progressive);
        }
        flush_holes(sel, scratch, holes);
        return VisitOut {
            covered: true,
            any_rendered_last: true,
        };
    }
    // 2. Nothing finer has ever shown here (initial load, or zoom-in from this
    //    coarse tile) and it's renderable → ATOMIC SWAP: paint this tile's own
    //    content in place of the partial cut below. Coarse-first, never an
    //    overlap (coarse sits ABOVE fine and occludes it), never a hole.
    if content == TileContent::Ready {
        sel.render.truncate(checkpoint);
        sel.render.push(i);
        scratch.holes.truncate(holes);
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
    //    When levels are skipped, a tile the skip rule passes over is not
    //    loaded here; it becomes the path's hole fill instead, which a tile
    //    above loads only if nothing else will paint this area. A tile that
    //    cannot load (no content, or failed) passes the hole fills below it
    //    up instead, or the area would wait for every final tile in it.
    sel.render.truncate(checkpoint);
    if content.loadable() && !inh.zoom_out_above {
        scratch.holes.truncate(holes);
        let key = load_key(ctx, i, dist);
        if skip_wanted {
            sel.loads.push(LoadRequest {
                tile: i,
                priority: Priority::Urgent,
                key,
                deferred,
                off_centre,
            });
        } else {
            scratch.holes.push((i, key));
        }
    }
    VisitOut {
        covered: false,
        any_rendered_last: false,
    }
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
            skip_lod: None,
            progressive_resolution_height_fraction: 0.0,
            cull_requests_while_moving_multiplier: 0.0,
            camera_movement: 0.0,
            foveated: None,
            fov_rad: 45f64.to_radians(),
            since_camera_moved_s: None,
            dynamic_error: None,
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

    // ── CesiumJS's request policies ──────────────────────────────────────────

    /// Where the camera looks at [`chain`] from: 1000 m up the Z axis.
    const CHAIN_CAM: DVec3 = DVec3::new(0.0, 0.0, 1000.0);

    /// Nine nested tiles in a chain, depth 0 to 8, centred at the origin,
    /// REPLACE, all with content. The geometric error starts at 2048 and the
    /// radius at 100, both halving per level, as photorealistic tilesets
    /// roughly do. The radii shrink, so the distance from [`CHAIN_CAM`] grows a
    /// little per level and the errors drop slightly more than 2× per level:
    /// about 2967, 1405, 685, 338, 168, 83.7, 41.8, 20.9 and 10.4 px. None sits
    /// on the 1024 px base or exactly 16× below another, so rounding never
    /// decides the skip rule's strict comparisons. The cut ends at depth 8.
    fn chain() -> TileTree {
        let mut tree = TileTree::default();
        for depth in 0..9u32 {
            let i = depth as usize;
            tree.nodes.push(TileNode {
                parent: i.checked_sub(1),
                children: vec![],
                depth,
                geometric_error: 2048.0 / f64::from(1u32 << depth),
                refine: Refine::Replace,
                content_uri: Some(format!("d{depth}.glb")),
                volume: sphere(DVec3::ZERO, 100.0 / f64::from(1u32 << depth)),
                world_from_content: DMat4::IDENTITY,
                world_from_tile: DMat4::IDENTITY,
            });
            if i > 0 {
                tree.nodes[i - 1].children.push(i);
            }
        }
        tree
    }

    /// Content as a fresh set has it: Pending where there is content.
    fn fresh(tree: &TileTree) -> Vec<TileContent> {
        tree.nodes
            .iter()
            .map(|node| match node.content_uri {
                Some(_) => TileContent::Pending,
                None => TileContent::None,
            })
            .collect()
    }

    fn no_history(n: usize) -> History {
        History {
            rendered: vec![false; n],
            refined: vec![false; n],
        }
    }

    fn skip_params(cam: DVec3) -> SelectParams {
        SelectParams {
            skip_lod: Some(SkipLod::default()),
            ..params(cam)
        }
    }

    /// The tiles a selection wants loaded, sorted, each once.
    fn loaded(sel: &Selection) -> Vec<usize> {
        let mut tiles: Vec<usize> = sel.loads.iter().map(|r| r.tile).collect();
        tiles.sort_unstable();
        tiles.dedup();
        tiles
    }

    fn load_of(sel: &Selection, tile: usize) -> LoadRequest {
        *sel.loads
            .iter()
            .find(|r| r.tile == tile)
            .unwrap_or_else(|| panic!("tile {tile} is not loaded: {:?}", sel.loads))
    }

    #[test]
    fn skip_lod_loads_the_base_one_level_16_times_finer_and_the_cut() {
        let tree = chain();
        let content = fresh(&tree);
        let history = no_history(tree.len());

        let every = select(&tree, &content, &history, &no_cull, params(CHAIN_CAM));
        assert_eq!(loaded(&every), (0..=8).collect::<Vec<_>>(), "every level");

        // Depths 0 and 1 are above the 1024 px base. Depth 5 is the first
        // level more than one below depth 1 with a 16× smaller error. Depth 8
        // is where the cut ends.
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert_eq!(loaded(&sel), vec![0, 1, 5, 8]);
        for tile in [0, 1, 5] {
            assert_eq!(
                load_of(&sel, tile).priority,
                Priority::Urgent,
                "tile {tile}"
            );
        }
    }

    /// External tilesets nest every few levels in photorealistic tilesets. A
    /// grafted tile has no content and passes the skip rule's reference on, so
    /// the levels it skips are counted across it.
    #[test]
    fn skip_lod_counts_levels_across_tiles_without_content() {
        let mut tree = chain();
        for i in [3, 6] {
            tree.nodes[i].content_uri = None;
        }
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert_eq!(loaded(&sel), vec![0, 1, 5, 8]);

        // A contentless root passes no reference on: the first tile with
        // content is a base level, and loads Urgent with nothing else painted.
        let mut tree = chain();
        tree.nodes[0].content_uri = None;
        let content = fresh(&tree);
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert!(sel.render.is_empty());
        assert_eq!(load_of(&sel, 1).priority, Priority::Urgent);
        assert_eq!(loaded(&sel), vec![1, 5, 8]);
    }

    #[test]
    fn skip_lod_shows_the_coarse_level_until_the_final_one_is_ready() {
        let tree = chain();
        let mut content = fresh(&tree);
        content[1] = TileContent::Ready;
        content[8] = TileContent::Pending;
        let history = no_history(tree.len());
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert_eq!(sel.render, vec![1], "one level on screen, no hole");
        // The root above the painting tile is zoom-out insurance, as without
        // skipping.
        assert_eq!(load_of(&sel, 0).priority, Priority::Preload);
        assert_eq!(loaded(&sel), vec![0, 5, 8]);
    }

    /// `tree` (a [`chain`]) after the camera turned: a sibling of tile 2 under
    /// the Ready tile 1 was on screen last frame, and the chain below tile 1
    /// is new to the view and has not arrived. Returns the tree, its content,
    /// its history and the sibling.
    fn turned_into_view(mut tree: TileTree) -> (TileTree, Vec<TileContent>, History, usize) {
        // A sibling of depth 2 that was on screen last frame.
        let shown = tree.len();
        tree.nodes.push(TileNode {
            parent: Some(1),
            children: vec![],
            depth: 2,
            geometric_error: 0.0,
            refine: Refine::Replace,
            content_uri: Some("shown.glb".into()),
            volume: sphere(DVec3::new(40.0, 0.0, 0.0), 10.0),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        });
        tree.nodes[1].children.push(shown);
        let mut content = fresh(&tree);
        content[1] = TileContent::Ready;
        content[shown] = TileContent::Ready;
        let mut history = no_history(tree.len());
        history.rendered[shown] = true;
        (tree, content, history, shown)
    }

    /// Turning the camera brings in an area whose finer tiles were never on
    /// screen, under a tile whose other children were. That tile keeps its
    /// children, so it does not paint the new area; without a hole fill, the
    /// area would stay empty until every final tile in it arrived.
    #[test]
    fn skip_lod_fills_an_area_that_comes_into_view_with_its_shallowest_tile() {
        let (tree, content, history, shown) = turned_into_view(chain());

        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert_eq!(sel.render, vec![shown], "what was on screen stays");
        assert_eq!(
            load_of(&sel, 2).priority,
            Priority::Urgent,
            "the new area's shallowest tile fills it"
        );
        assert_eq!(loaded(&sel), vec![0, 2, 5, 8], "nothing else in between");
    }

    /// Photorealistic tilesets nest an external tileset every few levels, so
    /// the path into a new area often crosses a tile without content. Such a
    /// tile cannot fill the hole, and neither can a failed one: the hole fill
    /// recorded below it has to reach the tile above.
    #[test]
    fn skip_lod_fills_an_area_across_a_tile_that_cannot_load() {
        let mut tree = chain();
        tree.nodes[2].content_uri = None;
        let (tree, content, history, shown) = turned_into_view(tree);
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert_eq!(sel.render, vec![shown], "what was on screen stays");
        assert_eq!(
            load_of(&sel, 3).priority,
            Priority::Urgent,
            "the shallowest tile that can load fills the area"
        );
        assert_eq!(loaded(&sel), vec![0, 3, 5, 8]);

        let (tree, mut content, history, _) = turned_into_view(chain());
        content[2] = TileContent::Failed;
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert_eq!(
            load_of(&sel, 3).priority,
            Priority::Urgent,
            "past a failed tile"
        );
        assert_eq!(loaded(&sel), vec![0, 3, 5, 8]);
    }

    /// After a zoom-in that skipped levels, every tile on the way down refined
    /// last frame. Zooming out must load the new end of the cut, not the
    /// skipped tiles between it and the old one.
    #[test]
    fn skip_lod_zoom_out_loads_the_new_end_of_the_cut_only() {
        let tree = chain();
        let mut content = fresh(&tree);
        for tile in [0, 1, 5, 8] {
            content[tile] = TileContent::Ready;
        }
        let mut history = no_history(tree.len());
        history.refined[..8].fill(true);
        history.rendered[8] = true;
        // From 30 km, refinement ends at depth 3 (≈11 px; depth 2 is ≈22).
        let far = DVec3::new(0.0, 0.0, 30_000.0);
        let sel = select(&tree, &content, &history, &no_cull, skip_params(far));
        assert_eq!(loaded(&sel), vec![3], "only the new end of the cut");
        assert_eq!(
            sel.render,
            vec![5],
            "the finest Ready tile below it shows meanwhile"
        );
    }

    #[test]
    fn skip_lod_keeps_a_tile_in_flight_and_measures_from_it() {
        let tree = chain();
        let mut content = fresh(&tree);
        content[3] = TileContent::Loading;
        let history = no_history(tree.len());
        let sel = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        // Depth 3 is not 16× finer than depth 1, but it is already loading:
        // it stays wanted, and the next skip is measured from it (depth 7,
        // ≈20.9 px, is just under its ≈338 / 16).
        assert_eq!(loaded(&sel), vec![0, 1, 3, 7, 8]);
    }

    /// Land one requested load per frame, in the selection's order (a slow
    /// network), until nothing is left to load. Returns the tiles loaded,
    /// whether the view stayed covered from its first paint on, and the final
    /// render list.
    fn simulate(tree: &TileTree, p: SelectParams) -> (Vec<usize>, bool, Vec<usize>) {
        let n = tree.len();
        let mut content = fresh(tree);
        let mut history = no_history(n);
        let mut landed = Vec::new();
        let mut painted = false;
        let mut stayed_covered = true;
        for _ in 0..64 {
            let sel = select(tree, &content, &history, &no_cull, p);
            if painted && !sel.covered {
                stayed_covered = false;
            }
            painted |= !sel.render.is_empty();
            history.absorb(&sel, n);
            let next = sel
                .loads
                .iter()
                .find(|r| !r.deferred && content[r.tile] == TileContent::Pending);
            match next {
                Some(r) => {
                    content[r.tile] = TileContent::Ready;
                    landed.push(r.tile);
                }
                None => return (landed, stayed_covered, sel.render),
            }
        }
        panic!("the selection never settled");
    }

    #[test]
    fn skip_lod_reaches_the_same_cut_with_fewer_loads() {
        let tree = chain();
        let (every, every_covered, every_cut) = simulate(&tree, params(CHAIN_CAM));
        let (mut skipped, skipped_covered, skipped_cut) = simulate(&tree, skip_params(CHAIN_CAM));
        assert_eq!(every_cut, vec![8]);
        assert_eq!(skipped_cut, every_cut, "the same final cut");
        assert_eq!(every.len(), 9);
        skipped.sort_unstable();
        assert_eq!(skipped, vec![0, 1, 5, 8], "four loads instead of nine");
        assert!(
            every_covered && skipped_covered,
            "no hole after the first paint"
        );
    }

    /// A contentless root over two childless tiles. Seen from (0, 0, 1000):
    /// `near` at the origin errs ≈100 px, `far` 1000 m further back ≈30 px,
    /// and the root ≈1.5 px, so the root is not part of the coarse view.
    fn two_frontiers() -> TileTree {
        let node = |parent, geometric_error, center, radius, uri: Option<&str>| TileNode {
            parent,
            children: vec![],
            depth: u32::from(parent.is_some()),
            geometric_error,
            refine: Refine::Replace,
            content_uri: uri.map(str::to_string),
            volume: sphere(center, radius),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        };
        let mut tree = TileTree::default();
        tree.nodes
            .push(node(None, 1.0, DVec3::new(0.0, 0.0, -500.0), 600.0, None));
        tree.nodes
            .push(node(Some(0), 76.0, DVec3::ZERO, 10.0, Some("near.glb")));
        tree.nodes.push(node(
            Some(0),
            46.0,
            DVec3::new(0.0, 0.0, -1000.0),
            10.0,
            Some("far.glb"),
        ));
        tree.nodes[0].children = vec![1, 2];
        tree
    }

    #[test]
    fn coarse_view_frontier_loads_before_the_rest() {
        let tree = two_frontiers();
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let cam = DVec3::new(0.0, 0.0, 1000.0);
        let coarse = SelectParams {
            progressive_resolution_height_fraction: 0.3,
            ..params(cam)
        };

        let sel = select(&tree, &content, &history, &no_cull, params(cam));
        assert_eq!(load_of(&sel, 1).priority, Priority::Descend);
        assert_eq!(load_of(&sel, 2).priority, Priority::Descend);

        // ≈100 × 0.3 is still above 16 px: the coarse view needs the near
        // tile, and it outranks the far frontier (≈30 × 0.3 = 9 px).
        let sel = select(&tree, &content, &history, &no_cull, coarse);
        assert_eq!(load_of(&sel, 1).priority, Priority::Progressive);
        assert_eq!(load_of(&sel, 2).priority, Priority::Descend);
        assert_eq!(sel.loads[0].tile, 1, "the coarse view sorts first");

        // A fraction outside (0, 0.5] turns it off, as in CesiumJS.
        let off = SelectParams {
            progressive_resolution_height_fraction: 0.6,
            ..coarse
        };
        let sel = select(&tree, &content, &history, &no_cull, off);
        assert_eq!(load_of(&sel, 1).priority, Priority::Descend);

        // A camera inside the tile still makes it Urgent.
        let inside = SelectParams {
            cam_pos: DVec3::new(0.0, 0.0, 5.0),
            ..coarse
        };
        let sel = select(&tree, &content, &history, &no_cull, inside);
        assert_eq!(load_of(&sel, 1).priority, Priority::Urgent);
    }

    /// Nearly every ancestor of the cut belongs to the coarse view. Promoting
    /// them would put every zoom-out load ahead of the cut's own loads.
    #[test]
    fn coarse_view_leaves_the_preload_tier_alone() {
        let tree = fixture_tree();
        let mut content = all(TileContent::Ready, tree.len());
        for slot in content.iter_mut().take(5) {
            *slot = TileContent::Pending;
        }
        let mut history = no_history(tree.len());
        history.rendered[5..].fill(true);
        let p = SelectParams {
            progressive_resolution_height_fraction: 0.3,
            ..params(DVec3::new(0.0, 5.0, 0.0))
        };
        let sel = select(&tree, &content, &history, &no_cull, p);
        for anc in 0..=4 {
            assert_eq!(load_of(&sel, anc).priority, Priority::Preload, "tile {anc}");
        }
    }

    /// Where the coarse view stops is a skip target too, so it paints while
    /// the final tiles load.
    #[test]
    fn coarse_view_leaf_is_loaded_when_skipping_levels() {
        let tree = chain();
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let p = SelectParams {
            progressive_resolution_height_fraction: 0.3,
            ..skip_params(CHAIN_CAM)
        };
        // Depth 5 is the coarse view's last refining tile (83.7 × 0.3 > 16)
        // and depth 6 where it stops (41.8 × 0.3 < 16).
        let sel = select(&tree, &content, &history, &no_cull, p);
        assert_eq!(loaded(&sel), vec![0, 1, 5, 6, 8]);
    }

    #[test]
    fn a_moving_camera_defers_small_tiles_only() {
        let tree = chain();
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let moving = |camera_movement| SelectParams {
            cull_requests_while_moving_multiplier: 60.0,
            camera_movement,
            ..params(CHAIN_CAM)
        };

        // 1 m in a frame: 60 / diameter ≥ 1 for every tile of radius 30 m or
        // less. Deferred loads stay wanted.
        let sel = select(&tree, &content, &history, &no_cull, moving(1.0));
        assert_eq!(loaded(&sel), (0..=8).collect::<Vec<_>>());
        for req in &sel.loads {
            let (_, radius) = tree.nodes[req.tile].volume.bounding_sphere();
            assert_eq!(req.deferred, radius <= 30.0, "tile {}", req.tile);
        }

        // Under 1/60 m defers nothing: diameters count as at least 1 m.
        let sel = select(&tree, &content, &history, &no_cull, moving(0.016));
        assert!(sel.loads.iter().all(|r| !r.deferred));

        // The multiplier at 0 turns it off.
        let off = SelectParams {
            cull_requests_while_moving_multiplier: 0.0,
            ..moving(1.0)
        };
        let sel = select(&tree, &content, &history, &no_cull, off);
        assert!(sel.loads.iter().all(|r| !r.deferred));
    }

    /// A deferred tile is not requested this frame, so, as in CesiumJS, it is
    /// no reference for the skip rule.
    #[test]
    fn a_deferred_tile_is_not_a_skip_reference() {
        let tree = chain();
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let p = SelectParams {
            cull_requests_while_moving_multiplier: 60.0,
            camera_movement: 2.0,
            ..skip_params(CHAIN_CAM)
        };
        // 2 m defers depth 1 (radius 50) but not the root (radius 100): the
        // skip rule measures from the root, so depth 4 (≈168 px, under
        // ≈2967 / 16) is wanted.
        let sel = select(&tree, &content, &history, &no_cull, p);
        assert!(load_of(&sel, 1).deferred);
        assert!(!load_of(&sel, 0).deferred);
        assert!(loaded(&sel).contains(&4));
        let still = select(&tree, &content, &history, &no_cull, skip_params(CHAIN_CAM));
        assert!(!loaded(&still).contains(&4));
    }

    /// A contentless root over a tile on the view axis and one 45° off it,
    /// seen from (0, 0, 100) looking at the origin.
    fn centre_and_edge() -> TileTree {
        let node = |parent: Option<usize>, center, radius, uri: Option<&str>| TileNode {
            parent,
            children: vec![],
            depth: u32::from(parent.is_some()),
            geometric_error: 1.0,
            refine: Refine::Replace,
            content_uri: uri.map(str::to_string),
            volume: sphere(center, radius),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        };
        let mut tree = TileTree::default();
        tree.nodes
            .push(node(None, DVec3::new(0.0, 0.0, -150.0), 240.0, None));
        tree.nodes.push(node(
            Some(0),
            DVec3::new(0.0, 0.0, -300.0),
            5.0,
            Some("centre.glb"),
        ));
        tree.nodes.push(node(
            Some(0),
            DVec3::new(100.0, 0.0, 0.0),
            5.0,
            Some("edge.glb"),
        ));
        tree.nodes[0].children = vec![1, 2];
        tree
    }

    #[test]
    fn foveated_holds_back_the_edge_of_the_view() {
        let tree = centre_and_edge();
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let cam = DVec3::new(0.0, 0.0, 100.0);
        let (centre, edge) = (1, 2);
        let order = |sel: &Selection| sel.loads.iter().map(|r| r.tile).collect::<Vec<_>>();

        // Without it, the nearer edge tile loads first.
        let sel = select(&tree, &content, &history, &no_cull, skip_params(cam));
        assert_eq!(order(&sel), vec![edge, centre]);

        let foveated = |since_camera_moved_s| SelectParams {
            foveated: Some(Foveated::default()),
            since_camera_moved_s,
            ..skip_params(cam)
        };
        // Right after a move, the edge tile waits; it sorts last either way.
        let sel = select(&tree, &content, &history, &no_cull, foveated(Some(0.0)));
        assert_eq!(order(&sel), vec![centre, edge]);
        assert!(load_of(&sel, edge).deferred && load_of(&sel, edge).off_centre);
        assert!(!load_of(&sel, centre).deferred && !load_of(&sel, centre).off_centre);

        // After the 0.2 s delay it may start, still after the centre.
        let sel = select(&tree, &content, &history, &no_cull, foveated(Some(1.0)));
        assert_eq!(order(&sel), vec![centre, edge]);
        assert!(!load_of(&sel, edge).deferred);

        // Without a clock nothing is held back.
        let sel = select(&tree, &content, &history, &no_cull, foveated(None));
        assert!(sel.loads.iter().all(|r| !r.deferred));

        // As in CesiumJS, replaced tiles are held back only while levels are
        // skipped.
        let p = SelectParams {
            skip_lod: None,
            ..foveated(Some(0.0))
        };
        let sel = select(&tree, &content, &history, &no_cull, p);
        assert!(sel.loads.iter().all(|r| !r.deferred && !r.off_centre));
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn dynamic_density_follows_the_view_and_the_camera_height() {
        let d = DynamicSse::default();
        let density =
            |forward: DVec3, height| d.frame_density(forward, DVec3::Z, height, 0.0, 850.0);
        // A level view low down gets the whole density, a view straight down
        // none, and a view 45° down the part a level view leaves.
        assert!(close(density(DVec3::X, 0.0), 2.0e-4));
        assert!(close(density(DVec3::NEG_Z, 0.0), 0.0));
        let tilted = density(DVec3::new(1.0, 0.0, -1.0), 0.0);
        assert!(close(tilted, 2.0e-4 * (1.0 - 0.5f64.sqrt())), "{tilted}");
        // Full strength up to a quarter of the range, then fading to none at
        // its top and above.
        assert!(close(density(DVec3::X, 212.5), 2.0e-4));
        assert!(close(density(DVec3::X, 531.25), 1.0e-4));
        assert!(close(density(DVec3::X, 850.0), 0.0));
        assert!(close(density(DVec3::X, 5000.0), 0.0));
        // A range without height has no fade: full below it, none above.
        assert!(close(
            d.frame_density(DVec3::X, DVec3::Z, -1.0, 10.0, 10.0),
            2.0e-4
        ));
        assert!(close(
            d.frame_density(DVec3::X, DVec3::Z, 11.0, 10.0, 10.0),
            0.0
        ));
    }

    #[test]
    fn dynamic_error_lowers_far_tiles_most_and_leaves_no_error_alone() {
        let e = DynamicError {
            density: 2.0e-4,
            factor_px: 24.0,
        };
        assert!(close(e.lowering_px(20.0, 0.0), 0.0));
        // At 1/density metres the lowering is factor × (1 − 1/e).
        assert!(close(
            e.lowering_px(20.0, 5000.0),
            24.0 * (1.0 - (-1.0f64).exp())
        ));
        assert!(e.lowering_px(20.0, 1000.0) < e.lowering_px(20.0, 5000.0));
        let far = e.lowering_px(20.0, 1.0e9);
        assert!(far <= 24.0 && far > 23.99, "{far}");
        // An error of 0 stays 0, and an infinite one stays infinite.
        assert!(close(e.lowering_px(0.0, 5000.0), 0.0));
        assert!(close(e.lowering_px(f64::INFINITY, 5000.0), 0.0));
    }

    /// A contentless root over a near tile 100 m from the origin and a far
    /// one 4 km away, each erring 20 px seen from the origin and each over a
    /// leaf.
    fn near_and_far() -> TileTree {
        let node = |parent, geometric_error, z: f64, radius, uri: &str| TileNode {
            parent,
            children: vec![],
            depth: 0,
            geometric_error,
            refine: Refine::Replace,
            content_uri: Some(uri.to_string()),
            volume: sphere(DVec3::new(0.0, 0.0, z), radius),
            world_from_content: DMat4::IDENTITY,
            world_from_tile: DMat4::IDENTITY,
        };
        let twenty_px = |dist: f64| 20.0 * dist / k_1080();
        let mut tree = TileTree::default();
        tree.nodes.push(TileNode {
            content_uri: None,
            ..node(None, 1.0, -2000.0, 2100.0, "")
        });
        tree.nodes
            .push(node(Some(0), twenty_px(99.0), -100.0, 1.0, "near.glb"));
        tree.nodes
            .push(node(Some(0), twenty_px(3999.0), -4000.0, 1.0, "far.glb"));
        tree.nodes
            .push(node(Some(1), 0.0, -100.0, 0.5, "near-leaf.glb"));
        tree.nodes
            .push(node(Some(2), 0.0, -4000.0, 0.5, "far-leaf.glb"));
        tree.nodes[0].children = vec![1, 2];
        tree.nodes[1].children = vec![3];
        tree.nodes[2].children = vec![4];
        tree
    }

    #[test]
    fn dynamic_error_stops_far_tiles_refining() {
        let tree = near_and_far();
        let mut content = all(TileContent::Ready, tree.len());
        content[0] = TileContent::None;
        let history = no_history(tree.len());
        let (far, near_leaf, far_leaf) = (2, 3, 4);
        let with = |density| SelectParams {
            dynamic_error: Some(DynamicError {
                density,
                factor_px: 24.0,
            }),
            ..params(DVec3::ZERO)
        };

        let sel = select(&tree, &content, &history, &no_cull, params(DVec3::ZERO));
        assert!(sel.render.contains(&near_leaf) && sel.render.contains(&far_leaf));

        // A level view low down: the far tile's 20 px drop by about 11 px,
        // below the 16 px threshold, and the near tile's barely move.
        let sel = select(&tree, &content, &history, &no_cull, with(2.0e-4));
        assert!(sel.render.contains(&near_leaf) && sel.render.contains(&far));
        assert!(!sel.render.contains(&far_leaf));

        // A density of 0, as in a view straight down, changes nothing.
        let sel = select(&tree, &content, &history, &no_cull, with(0.0));
        assert!(sel.render.contains(&near_leaf) && sel.render.contains(&far_leaf));
    }

    #[test]
    fn dynamic_error_lowers_the_coarse_view_after_scaling_it() {
        let tree = two_frontiers();
        let content = fresh(&tree);
        let history = no_history(tree.len());
        let near = 1;
        // Lowers the near tile, 990 m away, by 20 px: from ≈100 px to ≈80.
        let lowered = SelectParams {
            progressive_resolution_height_fraction: 0.3,
            dynamic_error: Some(DynamicError {
                density: 2f64.ln().sqrt() / 990.0,
                factor_px: 40.0,
            }),
            ..params(DVec3::new(0.0, 0.0, 1000.0))
        };
        // As in CesiumJS, the coarse view's error is 100 × 0.3 − 20 = 10 px,
        // below the 16 px threshold, so the near tile is not part of it;
        // lowering before scaling would give (100 − 20) × 0.3 = 24 px. It still
        // refines at full size, 80 px being above the threshold.
        let sel = select(&tree, &content, &history, &no_cull, lowered);
        assert_eq!(load_of(&sel, near).priority, Priority::Descend);
    }

    #[test]
    fn region_root_keeps_its_heights_in_ecef_only() {
        let region = r#"{
            "asset": { "version": "1.1" },
            "geometricError": 1,
            "root": {
                "boundingVolume": { "region": [-1.32, 0.69, -1.31, 0.70, -20, 90] },
                "geometricError": 0
            }
        }"#;
        let ts = schema::parse_tileset(region.as_bytes()).unwrap();
        let tree = TileTree::build(&ts, DMat4::IDENTITY, TreeFrame::Ecef).unwrap();
        assert_eq!(tree.root_heights, Some((-20.0, 90.0)));

        let boxed = r#"{
            "asset": { "version": "1.1" },
            "geometricError": 1,
            "root": {
                "boundingVolume": { "box": [0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10] },
                "geometricError": 0
            }
        }"#;
        let ts = schema::parse_tileset(boxed.as_bytes()).unwrap();
        let tree = TileTree::build(&ts, DMat4::IDENTITY, TreeFrame::Ecef).unwrap();
        assert_eq!(tree.root_heights, None);
    }

    /// A root alone, with `world_from_tile` and `volume`.
    fn root_only(
        world_from_tile: DMat4,
        volume: WorldVolume,
        root_heights: Option<(f64, f64)>,
    ) -> TileTree {
        TileTree {
            nodes: vec![TileNode {
                parent: None,
                children: vec![],
                depth: 0,
                geometric_error: 1.0,
                refine: Refine::Replace,
                content_uri: None,
                volume,
                world_from_content: world_from_tile,
                world_from_tile,
            }],
            root_heights,
        }
    }

    #[test]
    fn dynamic_density_in_a_georeferenced_tileset_uses_the_camera_up_and_height() {
        let d = DynamicSse::default();
        let (lat, lon) = (44.0584, -123.0684);
        let at = |h| {
            let (x, y, z) = geodesy::geodetic_to_ecef(lat, lon, h);
            DVec3::new(x, y, z)
        };
        let up = geodesy::ellipsoid_normal(lat, lon);
        let level = up.cross(DVec3::Z).normalize();
        let globe = sphere(DVec3::ZERO, 6_400_000.0);
        let density = |tree: &TileTree, h, forward, ground| {
            d.frame_error(tree, TreeFrame::Ecef, at(h), forward, ground)
                .map(|e| e.density)
        };

        // A region root: the camera's height above the ellipsoid, against the
        // region's heights (here full strength to 100 m, none from 400 m).
        let region = root_only(DMat4::IDENTITY, globe, Some((0.0, 400.0)));
        assert!(close(density(&region, 50.0, level, 0.0).unwrap(), 2.0e-4));
        assert!(close(density(&region, 400.0, level, 0.0).unwrap(), 0.0));
        assert!(close(density(&region, 50.0, -up, 0.0).unwrap(), 0.0));

        // Any other root: the height above the ground at the origin, against
        // 0..850 m, whatever the height above the ellipsoid.
        let boxed = root_only(DMat4::IDENTITY, globe, None);
        assert!(close(
            density(&boxed, 5000.0, level, 100.0).unwrap(),
            2.0e-4
        ));
        assert!(close(density(&boxed, 0.0, level, 850.0).unwrap(), 0.0));
        assert!(close(density(&boxed, 0.0, -up, 100.0).unwrap(), 0.0));

        assert_eq!(
            d.frame_error(&TileTree::default(), TreeFrame::Ecef, at(0.0), level, 0.0),
            None
        );
    }

    #[test]
    fn dynamic_density_in_a_local_tileset_uses_its_root_frame() {
        let d = DynamicSse::default();
        // A Z-up root box 100 m tall around its origin, placed Y-up in the tree.
        let local_box = WorldVolume::Obb {
            center: DVec3::ZERO,
            half_axes: [DVec3::X * 100.0, DVec3::Y * 100.0, DVec3::Z * 50.0],
        };
        let tree = root_only(ZUP_TO_BEVY, local_box.transformed(&ZUP_TO_BEVY), None);
        let density = |local_pos: DVec3, local_forward: DVec3| {
            d.frame_error(
                &tree,
                TreeFrame::Local,
                ZUP_TO_BEVY.transform_point3(local_pos),
                ZUP_TO_BEVY.transform_vector3(local_forward),
                0.0,
            )
            .unwrap()
            .density
        };
        // Heights −50..50, full strength to −25 and none from 50.
        assert!(close(
            density(DVec3::new(0.0, -200.0, -30.0), DVec3::Y),
            2.0e-4
        ));
        assert!(close(density(DVec3::new(0.0, -200.0, 50.0), DVec3::Y), 0.0));
        assert!(close(
            density(DVec3::new(0.0, -200.0, -30.0), DVec3::NEG_Z),
            0.0
        ));
        let sphere_tree = root_only(
            DMat4::IDENTITY,
            sphere(DVec3::new(0.0, 0.0, 10.0), 20.0),
            None,
        );
        let in_sphere = d
            .frame_error(
                &sphere_tree,
                TreeFrame::Local,
                DVec3::new(0.0, 0.0, 30.0),
                DVec3::X,
                0.0,
            )
            .unwrap();
        assert!(close(in_sphere.density, 0.0), "the top of the sphere");
    }
}
