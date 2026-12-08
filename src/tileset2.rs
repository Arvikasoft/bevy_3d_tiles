//! Experimental reader for the 3D Tiles 2.0 DRAFT tileset (feature
//! `tiles-2-draft`, off by default).
//!
//! A 2.0 tileset is a glTF 2.1 asset that requires the `3DTILES_tileset`
//! extension. This module parses one into the SAME [`TileTree`] the 1.1 path
//! builds, so selection, fetch and spawn need no change. Nothing outside this
//! module calls it yet: open, graft and selection still read 1.1 only.
//!
//! Both specs are drafts. The code follows them at these commits:
//! * CesiumGS/glTF branch `3d-tiles-2.0` at
//!   `e68efc9086f60743c331a2c757a1ffadcdb5d532`
//!   (`extensions/2.1/Vendor/3DTILES_tileset`, README and schemas).
//! * KhronosGroup/glTF branch `draft-2.1` at
//!   `8c87103ccc02975c9484c5d07d7ec031121468a2` (`files`, `externalAssets`,
//!   `shapes`, `node.boundingVolume`, node transforms).
//!
//! Scope:
//! * Local tilesets only. Their frame is glTF's (+Y up, metres), which is
//!   Bevy's, so content needs no axis rotation: `world_from_content` equals
//!   `world_from_tile`. Build with `world_from_tileset = IDENTITY` where the
//!   1.1 path uses [`ZUP_TO_BEVY`](crate::traversal::ZUP_TO_BEVY).
//! * `box` and `sphere` shapes; node `matrix` or `translation`/`rotation`/
//!   `scale`; bounding volume `translation`/`rotation`/`scale`.
//! * `refine` inherited from the parent; required on the root.
//! * Content through `node.externalAsset` → `externalAssets[].file` →
//!   `files[].uri`.
//!
//! Refused with an error that names the feature: `EXT_geospatial_crs`
//! (global tilesets), `EXT_georeference`, any other required extension
//! (region shapes need one), other shape types, embedded files
//! (`files[].bufferView` or a `data:` URI), GLB tilesets and external
//! tilesets named `*.tileset.gltf` / `*.tileset.glb` (any case). An external
//! tileset under another name is caught only after its fetch, by
//! [`classify`]. Also refused, as the spec forbids or requires them: more
//! than one scene, a missing root `3DTILES_tileset.geometricError`, a node
//! `mesh`. `files[].aliases` are ignored.
//!
//! Not done: unconditional refinement (a child whose geometric error is >=
//! its parent's is never rendered in 2.0). The tree here renders such a tile
//! like the 1.1 path does. The content bounding volume is ignored, as in 1.1.

use bevy::math::{DMat4, DQuat, DVec3};
use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::content::memmem;
use crate::schema::Refine;
use crate::traversal::{TileNode, TileTree, WorldVolume};

/// What a fetched byte buffer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A 3D Tiles 2.0 tileset: glTF 2.x (x >= 1) that requires `3DTILES_tileset`.
    /// JSON or GLB version 2. Only JSON parses (see [`parse`]).
    Tileset2,
    /// A 3D Tiles 1.x `tileset.json`.
    Tileset1,
    /// Anything else: tile content.
    Content,
}

/// Tell a 2.0 tileset, a 1.1 tileset and tile content apart, by content.
/// A GLB whose container version is not 2 is reported as content.
pub fn classify(bytes: &[u8]) -> Kind {
    let glb = bytes.starts_with(b"glTF");
    let json = if glb {
        if bytes.get(4..8) != Some(&2u32.to_le_bytes()[..]) {
            return Kind::Content;
        }
        match crate::prepare::split_glb(bytes) {
            Ok((json, _)) => json,
            Err(_) => return Kind::Content,
        }
    } else {
        bytes
    };
    // The substring check keeps content off the JSON parse.
    if memmem(json, b"3DTILES_tileset")
        && serde_json::from_slice::<Head>(json).is_ok_and(|h| h.is_tileset2())
    {
        Kind::Tileset2
    } else if !glb && crate::looks_like_external_tileset(bytes) {
        Kind::Tileset1
    } else {
        Kind::Content
    }
}

/// Parse a 2.0 tileset in glTF JSON form (`*.tileset.gltf`).
pub fn parse(bytes: &[u8]) -> Result<Doc, String> {
    if bytes.starts_with(b"glTF") {
        return Err("GLB tilesets (.tileset.glb) are not supported: use JSON .tileset.gltf".into());
    }
    let head: Head =
        serde_json::from_slice(bytes).map_err(|e| format!("not a glTF document: {e}"))?;
    if !head.is_tileset2() {
        return Err(
            "not a 3D Tiles 2.0 tileset: needs asset.version 2.1 or later and \
             3DTILES_tileset in extensionsRequired"
                .into(),
        );
    }
    let doc: Doc =
        serde_json::from_slice(bytes).map_err(|e| format!("3D Tiles 2.0 tileset: {e}"))?;
    if let Some(ext) = doc
        .extensions_required
        .iter()
        .find(|e| *e != "3DTILES_tileset")
    {
        return Err(format!("required extension {ext} is not supported"));
    }
    if doc.extensions.geospatial_crs.is_some() {
        return Err(
            "EXT_geospatial_crs (a global tileset) is not supported: local frame only".into(),
        );
    }
    match &doc.extensions.tileset {
        Some(t) if t.geometric_error >= 0.0 => {}
        _ => {
            return Err(
                "the root 3DTILES_tileset.geometricError is required and must be >= 0".into(),
            );
        }
    }
    if doc.scenes.len() != 1 {
        return Err(format!(
            "a 3D Tiles 2.0 tileset holds exactly one scene, this one holds {}",
            doc.scenes.len()
        ));
    }
    Ok(doc)
}

/// Flatten a parsed 2.0 tileset into a [`TileTree`] in the local frame.
/// Nodes are pushed depth-first in `children` order, like the 1.1 build.
pub fn build_tree(doc: &Doc, world_from_tileset: DMat4) -> Result<TileTree, String> {
    let scene = doc.scene.unwrap_or(0);
    let roots = &doc
        .scenes
        .get(scene)
        .ok_or_else(|| format!("scene {scene} does not exist"))?
        .nodes;
    let &[root] = roots.as_slice() else {
        return Err(format!(
            "the scene must hold exactly one root node, it holds {}",
            roots.len()
        ));
    };
    let mut tree = TileTree::default();
    let mut seen = vec![false; doc.nodes.len()];
    let mut b = Builder {
        doc,
        tree: &mut tree,
        seen: &mut seen,
    };
    b.node(root, None, 0, None, world_from_tileset)?;
    Ok(tree)
}

/// Compare two trees built from the same tileset in its two formats.
/// Returns the differences, empty when the trees match: same shape, errors,
/// refine and content URIs, the same bounding sphere (within 1e-9), the same
/// `distance_to` and the same `world_from_content` on probe points.
/// `world_from_tile` is not compared: it is the graft frame, and a 1.1 tree
/// keeps its Z-up tileset axes in it.
pub fn compare_trees(a: &TileTree, b: &TileTree) -> Vec<String> {
    let mut diffs = Vec::new();
    if a.len() != b.len() {
        diffs.push(format!("node count {} != {}", a.len(), b.len()));
        return diffs;
    }
    let close = |x: f64, y: f64| (x - y).abs() <= 1e-9 * (1.0 + x.abs().max(y.abs()));
    let close3 = |x: DVec3, y: DVec3| close(x.x, y.x) && close(x.y, y.y) && close(x.z, y.z);
    let Some(root) = a.nodes.first() else {
        return diffs;
    };
    let (rc, rr) = root.volume.bounding_sphere();
    // A 5×5×5 grid over the root sphere, shared by every node.
    let mut grid = Vec::new();
    for i in -2..=2 {
        for j in -2..=2 {
            for k in -2..=2 {
                grid.push(rc + DVec3::new(i as f64, j as f64, k as f64) * (0.75 * rr));
            }
        }
    }
    for (i, (x, y)) in a.nodes.iter().zip(&b.nodes).enumerate() {
        let mut diff = |what: String| diffs.push(format!("node {i}: {what}"));
        if x.parent != y.parent {
            diff(format!("parent {:?} != {:?}", x.parent, y.parent));
        }
        if x.children != y.children {
            diff(format!("children {:?} != {:?}", x.children, y.children));
        }
        if x.depth != y.depth {
            diff(format!("depth {} != {}", x.depth, y.depth));
        }
        if !close(x.geometric_error, y.geometric_error) {
            diff(format!(
                "geometric_error {} != {}",
                x.geometric_error, y.geometric_error
            ));
        }
        if x.refine != y.refine {
            diff(format!("refine {:?} != {:?}", x.refine, y.refine));
        }
        if x.content_uri != y.content_uri {
            diff(format!(
                "content_uri {:?} != {:?}",
                x.content_uri, y.content_uri
            ));
        }
        let ((xc, xr), (yc, yr)) = (x.volume.bounding_sphere(), y.volume.bounding_sphere());
        if !close3(xc, yc) || !close(xr, yr) {
            diff(format!("bounding sphere {xc} r {xr} != {yc} r {yr}"));
        }
        // Probes near this node's own volume, then the shared grid.
        let near = [-1.5, -0.5, 0.5, 1.5]
            .into_iter()
            .flat_map(|f| [DVec3::X, DVec3::Y, DVec3::Z].map(|v| xc + v * (f * xr)));
        for p in near.chain(grid.iter().copied()) {
            let (dx, dy) = (x.volume.distance_to(p), y.volume.distance_to(p));
            if !close(dx, dy) {
                diff(format!("distance_to({p}) {dx} != {dy}"));
                break;
            }
            let (cx, cy) = (
                x.world_from_content.transform_point3(p),
                y.world_from_content.transform_point3(p),
            );
            if !close3(cx, cy) {
                diff(format!("world_from_content({p}) {cx} != {cy}"));
                break;
            }
        }
    }
    diffs
}

struct Builder<'a> {
    doc: &'a Doc,
    tree: &'a mut TileTree,
    seen: &'a mut [bool],
}

impl Builder<'_> {
    fn node(
        &mut self,
        i: usize,
        parent: Option<usize>,
        depth: u32,
        inherited: Option<Refine>,
        parent_world: DMat4,
    ) -> Result<usize, String> {
        let doc = self.doc;
        let node = doc
            .nodes
            .get(i)
            .ok_or_else(|| format!("node {i} does not exist"))?;
        if std::mem::replace(&mut self.seen[i], true) {
            return Err(format!(
                "node {i} is reached twice: the node graph is not a tree"
            ));
        }
        let ext = node
            .extensions
            .tileset
            .as_ref()
            .ok_or_else(|| format!("node {i} has no 3DTILES_tileset extension"))?;
        if node.extensions.georeference.is_some() {
            return Err(format!(
                "node {i}: EXT_georeference is not supported: local frame only"
            ));
        }
        if node.mesh.is_some() {
            return Err(format!(
                "node {i} has a mesh: a tileset node must not, content goes through externalAsset"
            ));
        }
        let local = match node.matrix {
            Some(_)
                if node.translation.is_some()
                    || node.rotation.is_some()
                    || node.scale.is_some() =>
            {
                return Err(format!(
                    "node {i} has both matrix and translation/rotation/scale"
                ));
            }
            Some(m) => DMat4::from_cols_array(&m),
            None => trs(node.translation, node.rotation, node.scale),
        };
        let world = parent_world * local;

        let bv = node
            .bounding_volume
            .as_ref()
            .ok_or_else(|| format!("node {i} has no boundingVolume"))?;
        let shape = doc
            .shapes
            .get(bv.shape)
            .ok_or_else(|| format!("node {i}: shape {} does not exist", bv.shape))?;
        // Shapes are centred at the origin of the bounding volume's frame;
        // the volume's TRS applies first, then the node's world transform.
        let unplaced = match shape.kind.as_str() {
            "box" => {
                let s = shape
                    .boxed
                    .as_ref()
                    .and_then(|b| b.size)
                    .unwrap_or([1.0; 3]);
                WorldVolume::Obb {
                    center: DVec3::ZERO,
                    // `size` is the full edge length.
                    half_axes: [
                        DVec3::X * (s[0] / 2.0),
                        DVec3::Y * (s[1] / 2.0),
                        DVec3::Z * (s[2] / 2.0),
                    ],
                }
            }
            "sphere" => WorldVolume::Sphere {
                center: DVec3::ZERO,
                radius: shape.sphere.as_ref().and_then(|s| s.radius).unwrap_or(0.5),
            },
            other => {
                return Err(format!(
                    "node {i}: shape type '{other}' is not supported (box and sphere only)"
                ));
            }
        };
        let volume = unplaced.transformed(&(world * trs(bv.translation, bv.rotation, bv.scale)));

        let refine = ext
            .refine
            .or(inherited)
            .ok_or("the root node has no 3DTILES_tileset.refine (required on the root)")?;
        let content_uri = node
            .external_asset
            .map(|a| content_uri(doc, a).map_err(|e| format!("node {i}: {e}")))
            .transpose()?;

        let idx = self.tree.nodes.len();
        self.tree.nodes.push(TileNode {
            parent,
            children: Vec::new(),
            depth,
            geometric_error: ext.geometric_error,
            refine,
            content_uri,
            volume,
            world_from_content: world,
            world_from_tile: world,
        });
        let mut children = Vec::with_capacity(node.children.len());
        for &c in &node.children {
            children.push(self.node(c, Some(idx), depth + 1, Some(refine), world)?);
        }
        self.tree.nodes[idx].children = children;
        Ok(idx)
    }
}

/// `T · R · S`, glTF's order. Rotation is a quaternion stored `[x, y, z, w]`.
fn trs(t: Option<[f64; 3]>, r: Option<[f64; 4]>, s: Option<[f64; 3]>) -> DMat4 {
    DMat4::from_scale_rotation_translation(
        DVec3::from_array(s.unwrap_or([1.0; 3])),
        DQuat::from_array(r.unwrap_or([0.0, 0.0, 0.0, 1.0])),
        DVec3::from_array(t.unwrap_or([0.0; 3])),
    )
}

fn content_uri(doc: &Doc, asset: usize) -> Result<String, String> {
    let file = doc
        .external_assets
        .get(asset)
        .ok_or_else(|| format!("externalAssets[{asset}] does not exist"))?
        .file;
    let f = doc
        .files
        .get(file)
        .ok_or_else(|| format!("files[{file}] does not exist"))?;
    let uri = f.uri.as_ref().ok_or_else(|| {
        format!("files[{file}].bufferView content (an embedded file) is not supported")
    })?;
    let lower = uri.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return Err(format!(
            "files[{file}] is a data: URI (an embedded file): not supported"
        ));
    }
    let path = lower.split(['?', '#']).next().unwrap_or(&lower);
    if path.ends_with(".tileset.gltf") || path.ends_with(".tileset.glb") {
        return Err(format!("external 2.0 tileset '{uri}' is not supported"));
    }
    Ok(uri.clone())
}

/// The fields that identify a 2.0 tileset.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Head {
    asset: Asset,
    #[serde(default)]
    extensions_required: Vec<String>,
}

#[derive(Deserialize)]
struct Asset {
    version: String,
}

impl Head {
    fn is_tileset2(&self) -> bool {
        let minor = self.asset.version.strip_prefix("2.");
        minor
            .and_then(|m| m.parse::<u32>().ok())
            .is_some_and(|m| m >= 1)
            && self
                .extensions_required
                .iter()
                .any(|e| e == "3DTILES_tileset")
    }
}

/// A parsed 2.0 tileset: the subset of glTF 2.1 this reader uses.
/// Unknown fields are ignored.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Doc {
    #[serde(default)]
    extensions_required: Vec<String>,
    #[serde(default)]
    extensions: RootExtensions,
    #[serde(default)]
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<Scene>,
    #[serde(default)]
    nodes: Vec<Node>,
    #[serde(default)]
    shapes: Vec<Shape>,
    #[serde(default)]
    files: Vec<File>,
    #[serde(default)]
    external_assets: Vec<ExternalAsset>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RootExtensions {
    #[serde(rename = "EXT_geospatial_crs", default)]
    geospatial_crs: Option<IgnoredAny>,
    #[serde(rename = "3DTILES_tileset", default)]
    tileset: Option<RootTileset>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RootTileset {
    geometric_error: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct Scene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Node {
    #[serde(default)]
    children: Vec<usize>,
    #[serde(default)]
    matrix: Option<[f64; 16]>,
    #[serde(default)]
    translation: Option<[f64; 3]>,
    #[serde(default)]
    rotation: Option<[f64; 4]>,
    #[serde(default)]
    scale: Option<[f64; 3]>,
    #[serde(default)]
    bounding_volume: Option<BoundingVolume>,
    #[serde(default)]
    external_asset: Option<usize>,
    #[serde(default)]
    mesh: Option<IgnoredAny>,
    #[serde(default)]
    extensions: NodeExtensions,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct NodeExtensions {
    #[serde(rename = "3DTILES_tileset", default)]
    tileset: Option<NodeTileset>,
    #[serde(rename = "EXT_georeference", default)]
    georeference: Option<IgnoredAny>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct NodeTileset {
    geometric_error: f64,
    #[serde(default)]
    refine: Option<Refine>,
}

#[derive(Debug, Clone, Deserialize)]
struct BoundingVolume {
    shape: usize,
    #[serde(default)]
    translation: Option<[f64; 3]>,
    #[serde(default)]
    rotation: Option<[f64; 4]>,
    #[serde(default)]
    scale: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Deserialize)]
struct Shape {
    #[serde(rename = "type")]
    kind: String,
    #[serde(rename = "box", default)]
    boxed: Option<BoxShape>,
    #[serde(default)]
    sphere: Option<SphereShape>,
}

#[derive(Debug, Clone, Deserialize)]
struct BoxShape {
    #[serde(default)]
    size: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Deserialize)]
struct SphereShape {
    #[serde(default)]
    radius: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct File {
    #[serde(default)]
    uri: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ExternalAsset {
    file: usize,
}

/// The box edge (metres) that `floor_flat_boxes` gives a flat 1.1 box. A glTF 2.1
/// box size must be > 0 (`shape.box.schema.json`, `exclusiveMinimum: 0`),
/// while a 1.1 box may have a zero half-axis (a flat tile).
pub const BOX_SIZE_FLOOR: f64 = 1e-3;

/// Give every 1.1 box half-axis shorter than `BOX_SIZE_FLOOR / 2` that length,
/// so a 1.1 tree compares equal to its 2.0 form.
/// A zero half-axis takes the direction of the cross product of the other two.
pub fn floor_flat_boxes(tile: &mut crate::schema::Tile) {
    if let Some(b) = tile.bounding_volume.obb.as_mut() {
        let half = BOX_SIZE_FLOOR / 2.0;
        let axis = |b: &[f64; 12], k: usize| DVec3::from_slice(&b[3 + 3 * k..6 + 3 * k]);
        for k in 0..3 {
            let a = axis(b, k);
            if a.length() >= half {
                continue;
            }
            let dir = a
                .try_normalize()
                .or_else(|| {
                    axis(b, (k + 1) % 3)
                        .cross(axis(b, (k + 2) % 3))
                        .try_normalize()
                })
                .unwrap_or(DVec3::AXES[k]);
            b[3 + 3 * k..6 + 3 * k].copy_from_slice(&(dir * half).to_array());
        }
    }
    for child in &mut tile.children {
        floor_flat_boxes(child);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema;
    use crate::traversal::{TreeFrame, ZUP_TO_BEVY};

    const DIR: &str = "assets/fixtures/tiles3d-demo";

    fn read(name: &str) -> Vec<u8> {
        std::fs::read(format!("{DIR}/{name}")).expect(name)
    }

    #[test]
    fn gltf_tileset_builds_same_tree_as_tileset_json() {
        let v1 = schema::parse_tileset(&read("tileset.json")).expect("parse 1.1");
        let a = TileTree::build(&v1, ZUP_TO_BEVY, TreeFrame::Local).expect("build 1.1");
        let v2 = parse(&read("root.tileset.gltf")).expect("parse 2.0");
        let b = build_tree(&v2, DMat4::IDENTITY).expect("build 2.0");
        assert_eq!(b.len(), 21, "1 root + 4 children + 16 leaves");
        let diffs = compare_trees(&a, &b);
        assert!(diffs.is_empty(), "{diffs:#?}");
        // The NE subtree (+3 m up) lands 3 m above its 1.1 origin in Bevy.
        let ne = b
            .nodes
            .iter()
            .find(|n| n.content_uri.as_deref() == Some("content/c_ne.glb"))
            .unwrap();
        assert_eq!(
            ne.world_from_content.w_axis.truncate(),
            DVec3::new(0.0, 3.0, 0.0)
        );
    }

    #[test]
    fn compare_trees_reports_a_mirrored_axis() {
        // A guard on the guard: a 2.0 tree built with the 1.1 axis map must not pass.
        let v1 = schema::parse_tileset(&read("tileset.json")).expect("parse 1.1");
        let a = TileTree::build(&v1, ZUP_TO_BEVY, TreeFrame::Local).expect("build 1.1");
        let v2 = parse(&read("root.tileset.gltf")).expect("parse 2.0");
        let b = build_tree(&v2, ZUP_TO_BEVY).expect("build 2.0");
        assert!(!compare_trees(&a, &b).is_empty());
    }

    #[test]
    fn classify_tells_tilesets_and_content_apart() {
        assert_eq!(classify(&read("root.tileset.gltf")), Kind::Tileset2);
        assert_eq!(classify(&read("tileset.json")), Kind::Tileset1);
        assert_eq!(classify(&read("content/l_ne0.glb")), Kind::Content);
        assert_eq!(classify(br#"{"asset":{"version":"2.0"}}"#), Kind::Content);
        // glTF 2.0 cannot carry a 2.0 tileset; 2.1 without the extension is content.
        let v20 = br#"{"asset":{"version":"2.0"},"extensionsRequired":["3DTILES_tileset"]}"#;
        assert_eq!(classify(v20), Kind::Content);
        assert_eq!(classify(br#"{"asset":{"version":"2.1"}}"#), Kind::Content);
        // The same tileset JSON wrapped in a GLB version 2 container.
        let json = read("root.tileset.gltf");
        let pad = (4 - json.len() % 4) % 4;
        let len = (json.len() + pad) as u32;
        let mut glb = b"glTF".to_vec();
        glb.extend(2u32.to_le_bytes());
        glb.extend((12 + 8 + len).to_le_bytes());
        glb.extend(len.to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(&json);
        glb.extend(std::iter::repeat_n(b' ', pad));
        assert_eq!(classify(&glb), Kind::Tileset2);
        assert!(parse(&glb).unwrap_err().contains("GLB tilesets"));
    }

    /// A tree with different extents on all three axes, a rotated child, an
    /// off-centre translation, a matrix node and a rotated, non-uniformly
    /// scaled bounding volume. Every expected number is
    /// worked out by hand in the comments, so a mirrored axis, a half versus
    /// full box size, a wrong quaternion order or a wrong multiply order fails.
    const ASYM: &str = r#"{
        "asset": { "version": "2.1" },
        "extensionsUsed": ["3DTILES_tileset"],
        "extensionsRequired": ["3DTILES_tileset"],
        "extensions": { "3DTILES_tileset": { "geometricError": 100 } },
        "scene": 0,
        "scenes": [{ "nodes": [1] }],
        "shapes": [
            { "type": "box", "box": { "size": [2, 4, 6] } },
            { "type": "sphere", "sphere": { "radius": 1 } },
            { "type": "sphere" },
            { "type": "box", "box": { "size": [4, 2, 6] } }
        ],
        "files": [
            { "uri": "a.glb", "mimeType": "model/gltf-binary" },
            { "uri": "sub/b.glb", "mimeType": "model/gltf-binary" },
            { "uri": "c.glb", "mimeType": "model/gltf-binary" }
        ],
        "externalAssets": [{ "file": 0 }, { "file": 1 }, { "file": 2 }],
        "nodes": [
            {
                "extensions": { "3DTILES_tileset": { "geometricError": 0 } },
                "matrix": [2,0,0,0, 0,2,0,0, 0,0,2,0, 0,-4,0,1],
                "boundingVolume": { "shape": 1, "translation": [0, 1, 0], "scale": [1, 3, 2] },
                "externalAsset": 1
            },
            {
                "extensions": { "3DTILES_tileset": { "geometricError": 8, "refine": "ADD" } },
                "translation": [1, 2, 3],
                "boundingVolume": { "shape": 0, "translation": [0.5, 0, 0] },
                "externalAsset": 0,
                "children": [3, 0, 4]
            },
            {
                "extensions": { "3DTILES_tileset": { "geometricError": 0 } },
                "boundingVolume": { "shape": 2 },
                "externalAsset": 2
            },
            {
                "extensions": { "3DTILES_tileset": { "geometricError": 2, "refine": "REPLACE" } },
                "translation": [0, 0, 5],
                "rotation": [0, 0.7071067811865476, 0, 0.7071067811865476],
                "boundingVolume": { "shape": 0, "translation": [1, 0, 0] },
                "children": [2]
            },
            {
                "extensions": { "3DTILES_tileset": { "geometricError": 1 } },
                "translation": [10, 0, 0],
                "rotation": [0, 0, 0.7071067811865476, 0.7071067811865476],
                "boundingVolume": {
                    "shape": 3,
                    "translation": [1, 0, 0],
                    "rotation": [0.7071067811865476, 0, 0, 0.7071067811865476],
                    "scale": [1, 2, 1]
                }
            }
        ]
    }"#;

    #[test]
    fn asymmetric_tree_matches_hand_numbers() {
        let t =
            build_tree(&parse(ASYM.as_bytes()).expect("parse"), DMat4::IDENTITY).expect("build");
        let near = |a: DVec3, b: DVec3| (a - b).length() < 1e-9;
        let feq = |a: f64, b: f64| (a - b).abs() < 1e-9;

        // Depth-first order: root (file node 1), child 3, grandchild 2, child 0, child 4.
        let shape: Vec<_> = t
            .nodes
            .iter()
            .map(|n| (n.parent, n.children.clone(), n.depth))
            .collect();
        assert_eq!(
            shape,
            vec![
                (None, vec![1, 3, 4], 0),
                (Some(0), vec![2], 1),
                (Some(1), vec![], 2),
                (Some(0), vec![], 1),
                (Some(0), vec![], 1),
            ]
        );
        let errors: Vec<_> = t.nodes.iter().map(|n| n.geometric_error).collect();
        assert_eq!(errors, [8.0, 2.0, 0.0, 0.0, 1.0]);
        let refine: Vec<_> = t.nodes.iter().map(|n| n.refine).collect();
        // The grandchild inherits REPLACE from its parent, the matrix child ADD from the root.
        assert_eq!(
            refine,
            [
                Refine::Add,
                Refine::Replace,
                Refine::Replace,
                Refine::Add,
                Refine::Add
            ]
        );
        let uris: Vec<_> = t.nodes.iter().map(|n| n.content_uri.as_deref()).collect();
        assert_eq!(
            uris,
            [Some("a.glb"), None, Some("c.glb"), Some("sub/b.glb"), None]
        );

        // Root: world = T(1,2,3). Box size [2,4,6] → half extents 1, 2, 3 along x, y, z,
        // centred at (1,2,3) + (0.5,0,0) = (1.5,2,3).
        let root = &t.nodes[0];
        let (c, r) = root.volume.bounding_sphere();
        assert!(near(c, DVec3::new(1.5, 2.0, 3.0)), "{c}");
        assert!(feq(r, 14f64.sqrt()), "{r}"); // √(1² + 2² + 3²)
        assert!(feq(
            root.volume.distance_to(DVec3::new(2.75, 2.0, 3.0)),
            0.25
        )); // x face at 2.5
        assert!(feq(root.volume.distance_to(DVec3::new(1.5, 4.5, 3.0)), 0.5)); // y face at 4
        assert!(feq(
            root.volume.distance_to(DVec3::new(1.5, 2.0, 6.75)),
            0.75
        )); // z face at 6
        assert!(feq(
            root.volume.distance_to(DVec3::new(1.5, 2.0, -0.25)),
            0.25
        )); // −z face at 0
        assert!(near(
            root.world_from_content.transform_point3(DVec3::ZERO),
            DVec3::new(1.0, 2.0, 3.0)
        ));

        // Child: world = T(1,2,3) · T(0,0,5) · Ry(+90°). Ry(+90°) maps x → −z,
        // y → y, z → +x. Origin (1,2,8). The box centre (1,0,0) maps to
        // (1,2,8) + (0,0,−1) = (1,2,7). Half extents in world: x 3, y 2, z 1.
        let child = &t.nodes[1];
        let (c, r) = child.volume.bounding_sphere();
        assert!(near(c, DVec3::new(1.0, 2.0, 7.0)), "{c}");
        assert!(feq(r, 14f64.sqrt()));
        assert!(feq(
            child.volume.distance_to(DVec3::new(5.0, 2.0, 7.0)),
            1.0
        )); // x face at 4
        assert!(feq(
            child.volume.distance_to(DVec3::new(1.0, 4.5, 7.0)),
            0.5
        )); // y face at 4
        assert!(feq(
            child.volume.distance_to(DVec3::new(1.0, 2.0, 8.5)),
            0.5
        )); // z face at 8
        let wc = child.world_from_content;
        assert!(near(
            wc.transform_point3(DVec3::X),
            DVec3::new(1.0, 2.0, 7.0)
        ));
        assert!(near(
            wc.transform_point3(DVec3::Z),
            DVec3::new(2.0, 2.0, 8.0)
        ));
        assert!(near(
            wc.transform_point3(DVec3::Y),
            DVec3::new(1.0, 3.0, 8.0)
        ));

        // Grandchild: no transform of its own, so the child's world. The
        // sphere shape has no parameters, so the default radius 0.5.
        let gc = &t.nodes[2];
        let (c, r) = gc.volume.bounding_sphere();
        assert!(near(c, DVec3::new(1.0, 2.0, 8.0)) && feq(r, 0.5), "{c} {r}");
        assert!(near(
            gc.world_from_content.transform_point3(DVec3::X),
            DVec3::new(1.0, 2.0, 7.0)
        ));

        // Matrix child: world = T(1,2,3) · (2 × scale, translation (0,−4,0)).
        // Sphere centre (0,1,0) → (0,2,0) + (0,−4,0) = (0,−2,0) → (1,0,3).
        // Radius 1 × the largest scale of world · S(1,3,2) = 2 × 3 = 6.
        let mc = &t.nodes[3];
        let (c, r) = mc.volume.bounding_sphere();
        assert!(near(c, DVec3::new(1.0, 0.0, 3.0)) && feq(r, 6.0), "{c} {r}");
        assert!(near(
            mc.world_from_content.transform_point3(DVec3::ONE),
            DVec3::new(3.0, 0.0, 5.0)
        ));

        // Rotated volume child: world = T(1,2,3) · T(10,0,0) · Rz(+90°), so
        // T(11,2,3) · Rz(+90°). Rz(+90°) maps x → y, y → −x, z → z.
        // Volume = T(1,0,0) · Rx(+90°) · S(1,2,1) on box size [4,2,6]:
        // half extents (2,1,3); S → (2,2,3); Rx(+90°) maps y → z, z → −y, so
        // x 2, y 3, z 2, centred at (1,0,0). Then Rz(+90°): centre (0,1,0),
        // half extents x 3, y 2, z 2. Then + (11,2,3): centre (11,3,3),
        // box x [8,14], y [1,5], z [1,5], radius √(9+4+4) = √17.
        // Without the volume rotation the half extents are x 2, y 2, z 3.
        let rv = &t.nodes[4];
        let (c, r) = rv.volume.bounding_sphere();
        assert!(near(c, DVec3::new(11.0, 3.0, 3.0)), "{c}");
        assert!(feq(r, 17f64.sqrt()), "{r}");
        let d = |x, y, z| rv.volume.distance_to(DVec3::new(x, y, z));
        assert!(feq(d(14.5, 3.0, 3.0), 0.5), "x face at 14");
        assert!(feq(d(7.75, 3.0, 3.0), 0.25), "-x face at 8");
        assert!(feq(d(11.0, 5.25, 3.0), 0.25), "y face at 5");
        assert!(feq(d(11.0, 3.0, 5.75), 0.75), "z face at 5");
        assert!(feq(d(11.0, 3.0, 0.5), 0.5), "-z face at 1");
        let wc = rv.world_from_content;
        assert!(near(
            wc.transform_point3(DVec3::Y),
            DVec3::new(10.0, 2.0, 3.0)
        ));
    }

    #[test]
    fn out_of_scope_features_are_refused_by_name() {
        let refused = |from: &str, to: &str, feature: &str| {
            let json = ASYM.replacen(from, to, 1);
            assert_ne!(json, ASYM, "{from} not found");
            let err = parse(json.as_bytes())
                .and_then(|d| build_tree(&d, DMat4::IDENTITY))
                .expect_err(feature);
            assert!(err.contains(feature), "{feature}: {err}");
        };
        refused(
            r#""extensions": { "3DTILES_tileset": { "geometricError": 100 } }"#,
            r#""extensions": { "3DTILES_tileset": { "geometricError": 100 },
                "EXT_geospatial_crs": { "format": "wkid" } }"#,
            "EXT_geospatial_crs",
        );
        refused(
            r#""extensionsRequired": ["3DTILES_tileset"]"#,
            r#""extensionsRequired": ["3DTILES_tileset", "3DTILES_shape_ellipsoid_region"]"#,
            "3DTILES_shape_ellipsoid_region",
        );
        refused(
            r#"{ "type": "sphere" }"#,
            r#"{ "type": "ellipsoid region" }"#,
            "ellipsoid region",
        );
        refused(
            r#"{ "uri": "c.glb", "mimeType": "model/gltf-binary" }"#,
            r#"{ "bufferView": 0, "mimeType": "model/gltf-binary" }"#,
            "bufferView",
        );
        refused(
            r#""uri": "c.glb""#,
            r#""uri": "c.tileset.gltf""#,
            "external 2.0 tileset",
        );
        refused(
            r#""refine": "REPLACE" } }"#,
            r#""refine": "REPLACE" },
                "EXT_georeference": { "longitude": 0, "latitude": 0 } }"#,
            "EXT_georeference",
        );
        refused(r#", "refine": "ADD""#, "", "refine");
        refused(r#""children": [2]"#, r#""children": [1]"#, "not a tree");
        refused(
            r#""uri": "c.glb""#,
            r#""uri": "data:model/gltf-binary;base64,AAAA""#,
            "data: URI",
        );
        refused(
            r#""uri": "c.glb""#,
            r#""uri": "C.TILESET.GLTF""#,
            "external 2.0 tileset",
        );
        refused(
            r#""boundingVolume": { "shape": 2 },"#,
            r#""boundingVolume": { "shape": 2 }, "mesh": 0,"#,
            "mesh",
        );
        refused(
            r#""scenes": [{ "nodes": [1] }]"#,
            r#""scenes": [{ "nodes": [1] }, { "nodes": [1] }]"#,
            "exactly one scene",
        );
        refused(
            r#""extensions": { "3DTILES_tileset": { "geometricError": 100 } },"#,
            "",
            "geometricError",
        );
    }

    #[test]
    fn flat_box_compares_equal_after_the_floor() {
        // 1.1: a flat box (zero z half-axis). 2.0: the same box under
        // (x, y, z) -> (x, z, -y), its flat edge floored to 1e-3.
        let v1 = br#"{"asset":{"version":"1.1"},"geometricError":10,"root":{
            "boundingVolume":{"box":[1,2,3, 4,0,0, 0,5,0, 0,0,0]},
            "geometricError":1,"refine":"REPLACE","content":{"uri":"a.glb"}}}"#;
        let v2 = br#"{"asset":{"version":"2.1"},
            "extensionsUsed":["3DTILES_tileset"],"extensionsRequired":["3DTILES_tileset"],
            "extensions":{"3DTILES_tileset":{"geometricError":10}},
            "scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"extensions":{"3DTILES_tileset":{"geometricError":1,"refine":"REPLACE"}},
                "boundingVolume":{"shape":0,"translation":[1,3,-2]},"externalAsset":0}],
            "shapes":[{"type":"box","box":{"size":[8,0.001,10]}}],
            "files":[{"uri":"a.glb"}],"externalAssets":[{"file":0}]}"#;
        let b = build_tree(&parse(v2).unwrap(), DMat4::IDENTITY).unwrap();
        let mut t = schema::parse_tileset(v1).unwrap();
        let raw = TileTree::build(&t, ZUP_TO_BEVY, TreeFrame::Local).unwrap();
        assert!(!compare_trees(&raw, &b).is_empty(), "the floor must matter");
        floor_flat_boxes(&mut t.root);
        let obb = t.root.bounding_volume.obb.unwrap();
        assert_eq!(obb[3..], [4.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5e-4]);
        let a = TileTree::build(&t, ZUP_TO_BEVY, TreeFrame::Local).unwrap();
        let diffs = compare_trees(&a, &b);
        assert!(diffs.is_empty(), "{diffs:#?}");
    }
}
