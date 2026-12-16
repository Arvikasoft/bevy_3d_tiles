//! Off-thread geometry extraction — the extracted route of a host prepare hook.
//!
//! [`crate::prepare_tile`] stops at "plain glTF bytes": the consumer still pays
//! a `gltf::Gltf::from_slice` parse plus a per-primitive attribute collect on
//! its own thread (measured 2026-07-30 on bevy 0.19: 6-9 ms per tile on the
//! wasm main thread, worst 137 ms). This module moves both. It reads the SAME
//! parsed document `prepare_tile` already holds — no second parse anywhere —
//! and emits plain typed vertex buffers, leaving the consumer only
//! `Mesh::insert_attribute` + the GPU upload, which cannot move.
//!
//! It is deliberately narrow. [`extract_tile_meshes`] **declines** (`Ok(None)`)
//! anything it cannot reproduce byte-identically to the consumer's own
//! `gltf`-crate decode — non-triangle content, integer/quantized attributes, a
//! surviving required extension, any document the `gltf` crate would reject —
//! and a declined tile takes the prepared route (prepared GLB back, decoded
//! inline) and renders exactly as it did before. Identical geometry through
//! every route, or no route at all.
//!
//! Textured content extracts too (since prepare 0.3): the base-colour texture
//! of every material rides [`ExtractedMeshes::textures`] still ENCODED, the
//! bytes copied once out of the BIN chunk. The consumer decodes them exactly
//! as its inline route does, or a host decodes them itself and hands over an
//! opaque [`TileImage::Host`] token instead.

use serde_json::Value;

use crate::{DecodeError, bounds_of, read_accessor};

/// Node-graph recursion cap. Tile bytes are untrusted network input and a
/// cyclic `children` chain would otherwise recurse until the (Worker) stack
/// dies; a tile this deep declines and decodes inline instead.
const MAX_NODE_DEPTH: usize = 256;

/// Column-major 4×4, the glTF `matrix` layout (and `Mat4::from_cols_array`).
type Mat4 = [f32; 16];

const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// Which optional work the off-thread extraction does. Each field is a switch a
/// host can turn off without losing the tile: the work then happens where it
/// did before. `Copy`, passed by value. [`Default`] turns both on.
///
/// `#[non_exhaustive]` so a later switch is not a breaking change: start from
/// [`Default`] and set the fields (`let mut o = ExtractOptions::default();
/// o.textures = false;`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ExtractOptions {
    /// Extract textured content, carrying base-colour textures in
    /// [`ExtractedMeshes::textures`]. Off = any image or texture declines the
    /// tile to the prepared route, as before prepare 0.3.
    pub textures: bool,
    /// Fill every primitive that has no `NORMAL` with
    /// [`crate::compute_normals`], so the consumer never computes normals.
    /// Off = the consumer computes them, as before prepare 0.3.
    pub normals: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            textures: true,
            normals: true,
        }
    }
}

/// A glTF sampler wrap mode. Absent = [`TextureWrap::Repeat`], the glTF default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextureWrap {
    /// glTF `10497`.
    #[default]
    Repeat,
    /// glTF `33071`.
    ClampToEdge,
    /// glTF `33648`.
    MirroredRepeat,
}

impl TextureWrap {
    /// A sampler's `wrapS`/`wrapT`. `None` = an invalid value (the `gltf` crate
    /// rejects the document).
    fn of(v: &Value) -> Option<Self> {
        match v {
            Value::Null => Some(Self::Repeat),
            v => match v.as_u64()? {
                10497 => Some(Self::Repeat),
                33071 => Some(Self::ClampToEdge),
                33648 => Some(Self::MirroredRepeat),
                _ => None,
            },
        }
    }
}

/// The pixels of one extracted texture. `#[non_exhaustive]`: a consumer
/// declines (or fails the tile on) a kind it does not know.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TileImage {
    /// Encoded bytes as stored in the tile (`image/png`, `image/jpeg` or
    /// `image/ktx2`); the consumer decodes them.
    Encoded { mime: String, bytes: Vec<u8> },
    /// Decoded by the host and held outside this crate; `token` is the host's
    /// name for it, `width`×`height` its size in texels.
    Host { token: u64, width: u32, height: u32 },
}

/// One base-colour texture of an extracted tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedTexture {
    pub image: TileImage,
    pub wrap_s: TextureWrap,
    pub wrap_t: TextureWrap,
}

/// glTF 2.0 `material.alphaMode` + `material.alphaCutoff`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum TileAlphaMode {
    /// Alpha is ignored; rendered output is fully opaque (glTF default).
    #[default]
    Opaque,
    /// Rendered output is either fully opaque or fully transparent depending on
    /// `alpha >= cutoff` (glTF default cutoff `0.5`).
    Mask(f32),
    /// Alpha value is used to composite the source and destination areas.
    Blend,
}

/// Material inputs of one glTF material, in exactly the set the consumer's
/// inline decode reads (`decode_material`): factors, flags and the base-colour
/// texture.
///
/// [`Default`] is the **glTF** default material (metallic 1.0 — NOT the
/// consumer's `DecodedMaterial::default()`), because that is what a primitive
/// with no `material` decodes to through the `gltf` crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedMaterial {
    /// Linear RGBA `pbrMetallicRoughness.baseColorFactor`.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub double_sided: bool,
    /// `KHR_materials_unlit` present on this material.
    pub unlit: bool,
    /// glTF `alphaMode` / `alphaCutoff`.
    pub alpha_mode: TileAlphaMode,
    /// Index into [`ExtractedMeshes::textures`]; `None` = untextured.
    pub base_color_texture: Option<u32>,
}

impl Default for ExtractedMaterial {
    fn default() -> Self {
        Self {
            base_color: [1.0; 4],
            metallic: 1.0,
            roughness: 1.0,
            double_sided: false,
            unlit: false,
            alpha_mode: TileAlphaMode::Opaque,
            base_color_texture: None,
        }
    }
}

/// One TRIANGLES primitive, flattened out of the node graph: plain typed
/// vertex buffers plus the identity a consumer needs to rebuild a mesh and
/// attach feature picking.
///
/// Every buffer is a `Vec` of a POD array type, so an off-thread transport can
/// write them as byte ranges (offset + length) into one transferable and read
/// them back without touching the values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedPrimitive {
    /// Node-chain transform flattened to the tile's own (glTF Y-up) frame —
    /// `root × … × node`, composed in f32 in the same order and with the same
    /// operand association the `gltf` crate and `glam` use, so it is
    /// bit-identical to what the inline route computes.
    pub transform: Mat4,
    /// glTF mesh index — with `prim_ix`, the key of the `EXT_mesh_features`
    /// side-band ([`crate::PreparedFeatures::vertex_ids`]).
    pub mesh_ix: u64,
    /// Primitive index within its mesh.
    pub prim_ix: u64,
    /// Index into [`ExtractedMeshes::materials`]; `None` = the glTF default
    /// material ([`ExtractedMaterial::default`]).
    pub material: Option<usize>,
    pub positions: Vec<[f32; 3]>,
    /// `None` = the tile omitted NORMAL and [`ExtractOptions::normals`] was
    /// off; the consumer computes them, exactly as it does inline. With it on,
    /// [`crate::compute_normals`] filled them (bevy's normals, bit for bit).
    pub normals: Option<Vec<[f32; 3]>>,
    /// `TEXCOORD_0`.
    pub uvs: Option<Vec<[f32; 2]>>,
    /// `COLOR_0`, always RGBA.
    pub colors: Option<Vec<[f32; 4]>>,
    /// Widened to u32 (from the accessor's u8/u16/u32) like the `gltf`
    /// crate's `into_u32`; `None` = non-indexed. A FEATURE primitive is never
    /// non-indexed: [`ExtractedPrimitive::set_feature_ids`] synthesizes `0..n`.
    pub indices: Option<Vec<u32>>,
    /// `EXT_mesh_features` ids per vertex in the `ATTRIBUTE_UV_1` layout
    /// `[fid, 0]`, padded to the vertex count ([`crate::feature_tables`]).
    /// `None` = no feature ids on this primitive. A hook that builds this
    /// struct itself may leave it `None` and send
    /// [`crate::PreparedFeatures::vertex_ids`] instead (the 0.2 shape): the
    /// consumer then derives the tables itself.
    pub feature_uv1: Option<Vec<[f32; 2]>>,
    /// Feature id of each triangle, in index order: a pick hit's triangle
    /// ordinal indexes it directly. Built with `feature_uv1`.
    pub feature_of_triangle: Option<Vec<u32>>,
    /// Axis-aligned position bounds `[min, max]` ([`crate::bounds_of`]);
    /// `None` = no positions.
    pub bounds: Option<[[f32; 3]; 2]>,
}

impl ExtractedPrimitive {
    /// Attach this primitive's `EXT_mesh_features` ids (raw per-vertex
    /// `_FEATURE_ID_0` values): a non-indexed primitive first gets U32 indices
    /// `0..n` (hiding a feature rewrites index ranges, so every feature
    /// primitive is indexed; the triangles do not change), then both tables
    /// come from [`crate::feature_tables`]. Every decode route calls this, so
    /// they cannot disagree.
    pub fn set_feature_ids(&mut self, per_vertex: &[f32]) {
        let n = self.positions.len();
        // Whole triangles only (`n` is a multiple of 3 in valid content); a
        // trailing partial triangle draws nothing either way.
        let indices = self
            .indices
            .get_or_insert_with(|| (0..(n - n % 3) as u32).collect());
        let (uv1, by_triangle) = crate::feature_tables(per_vertex, indices, n);
        self.feature_uv1 = Some(uv1);
        self.feature_of_triangle = Some(by_triangle);
    }
}

/// The geometry of one tile, extracted off-thread: every TRIANGLES primitive
/// of the default scene in traversal order (a node's own primitives before its
/// children's — the inline route's order), plus the document's materials.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedMeshes {
    pub primitives: Vec<ExtractedPrimitive>,
    pub materials: Vec<ExtractedMaterial>,
    /// The base-colour textures [`ExtractedMaterial::base_color_texture`]
    /// indexes, one per glTF texture the materials use. A hook that builds
    /// this struct by hand may leave it empty for an untextured tile.
    pub textures: Vec<ExtractedTexture>,
}

/// Extract every renderable primitive of an ALREADY-PARSED, already-prepared
/// tile document (post-meshopt/basisu/RTC rewrite — [`crate::prepare_tile`]'s
/// document, mid-flight) into plain typed buffers.
///
/// * `Ok(Some(_))` — the consumer builds meshes straight from the buffers and
///   never parses the glTF at all.
/// * `Ok(None)` — **declined**: content this cannot reproduce byte-identically
///   (a surviving `extensionsRequired` other than `KHR_materials_unlit`,
///   non-TRIANGLES primitives, sparse or non-`FLOAT` vertex attributes, an
///   index past the vertex count, a node graph deeper than
///   [`MAX_NODE_DEPTH`], a texture setup the `gltf` crate
///   rejects or the consumer cannot decode, any image or texture at all with
///   [`ExtractOptions::textures`] off). Not an error — the caller falls back to
///   the glTF-bytes route.
/// * `Err(_)` — the document is malformed (an attribute accessor that does not
///   read). The caller falls back too; the inline decode surfaces it with full
///   diagnostics.
///
/// The reason for a decline reaches a host through
/// [`crate::PreparedTile::extract_declined`].
///
/// Normals are NOT filled here (feature ids may still add indices);
/// [`crate::prepare_tile_extracting_with`] does that last.
pub fn extract_tile_meshes(
    json: &Value,
    bin: Option<&[u8]>,
    opts: ExtractOptions,
) -> Result<Option<ExtractedMeshes>, DecodeError> {
    Ok(extract_tile_meshes_why(json, bin, opts)?.ok())
}

/// [`extract_tile_meshes`] with the reason of a decline: `Ok(Err(why))`, `why`
/// a short phrase naming the first rule the document failed (diagnostic text).
pub(crate) fn extract_tile_meshes_why(
    json: &Value,
    bin: Option<&[u8]>,
    opts: ExtractOptions,
) -> Result<Result<ExtractedMeshes, String>, DecodeError> {
    match extract(json, bin, opts) {
        Ok(m) => Ok(Ok(m)),
        Err(Stop::Decline(why)) => Ok(Err(why.to_owned())),
        Err(Stop::Required(name)) => Ok(Err(format!("extensionsRequired: {name}"))),
        Err(Stop::Fail(e)) => Err(e),
    }
}

/// How extraction stops early: a decline with its reason, a surviving
/// required extension (by name), or a malformed document.
#[derive(Debug)]
enum Stop {
    Decline(&'static str),
    Required(String),
    Fail(DecodeError),
}
use Stop::Decline;

impl From<DecodeError> for Stop {
    fn from(e: DecodeError) -> Self {
        Self::Fail(e)
    }
}

impl From<String> for Stop {
    fn from(e: String) -> Self {
        Self::Fail(e.into())
    }
}

fn extract(
    json: &Value,
    bin: Option<&[u8]>,
    opts: ExtractOptions,
) -> Result<ExtractedMeshes, Stop> {
    // A surviving required extension is something no pass here handled, and
    // the `gltf` crate would reject it. Except `KHR_materials_unlit`: the
    // consumer's `gltf` enables it, both routes read it the same way, and a
    // photorealistic layer requires it on every tile.
    if let Some(ext) = json["extensionsRequired"]
        .as_array()
        .and_then(|a| a.iter().find(|e| *e != "KHR_materials_unlit"))
    {
        let name = ext.as_str().unwrap_or("an entry that is not a string");
        return Err(Stop::Required(name.to_owned()));
    }
    let non_empty = |key: &str| json[key].as_array().is_some_and(|a| !a.is_empty());
    if !opts.textures && (non_empty("images") || non_empty("textures")) {
        return Err(Decline("textures off (ExtractOptions::textures)"));
    }
    if !textures_valid(json) {
        return Err(Decline("a texture setup the gltf crate rejects"));
    }

    let (materials, textures) = extract_materials(json, bin)?;
    let mut out = ExtractedMeshes {
        primitives: Vec::new(),
        materials,
        textures,
    };

    // Default scene, resolved exactly like `Document::default_scene()` then
    // `.or(scenes().next())`: the `scene` index if present, else scene 0.
    let scene_ix = opt_index(&json["scene"]).ok_or(Decline("scene: not an integer"))?;
    // To serde `scenes` is a `Vec<Scene>` and `scene` an `Index`, and
    // `Scene::nodes` carries NO `#[serde(default)]` — it is required. So only
    // two shapes here legally draw nothing: a document with neither `scenes`
    // nor `scene` (the empty content tile) and a scene whose `nodes` is empty.
    // Every other shape errors the inline route, and returning an empty tile
    // instead would render a blank where the tile should have failed.
    let Value::Array(scenes) = &json["scenes"] else {
        return if json["scenes"].is_null() && scene_ix.is_none() {
            Ok(out)
        } else {
            Err(Decline("scenes: not an array, or a scene named with none"))
        };
    };
    let Some(scene) = scenes.get(scene_ix.unwrap_or(0) as usize) else {
        // An empty `scenes` list has no scene 0 to default to, which is legal;
        // an explicit `scene` naming nothing is an out-of-range `Index`.
        return match scene_ix {
            None => Ok(out),
            Some(_) => Err(Decline("scene: index out of range")),
        };
    };
    let roots = scene["nodes"]
        .as_array()
        .ok_or(Decline("scene: nodes missing or not an array"))?;
    for root in roots {
        let ix = root
            .as_u64()
            .ok_or(Decline("scene: a root node index is not an integer"))?;
        extract_node(json, bin, ix as usize, IDENTITY, 0, &mut out.primitives)?;
    }
    // An out-of-range `material` index fails the `gltf` crate's
    // `validate_minimally`, i.e. the inline route errors the whole tile.
    // Substituting the default material here would RENDER it, in the wrong
    // colour — the one divergence the fallback lattice must never have.
    if out
        .primitives
        .iter()
        .any(|p| p.material.is_some_and(|ix| ix >= out.materials.len()))
    {
        return Err(Decline("primitive: material index out of range"));
    }
    Ok(out)
}

/// An OPTIONAL JSON index. `None` = **decline**: present but not an unsigned
/// integer is malformed, the `gltf` crate rejects the document, and falling
/// through as "absent" would render the tile differently from the inline
/// route instead of erroring with it. `Some(None)` = absent, `Some(Some(ix))`
/// = read.
fn opt_index(v: &Value) -> Option<Option<u64>> {
    match v {
        Value::Null => Some(None),
        v => v.as_u64().map(Some),
    }
}

/// [`opt_index`] for a float, resolving to `default` when absent.
fn opt_f32(v: &Value, default: f32) -> Option<f32> {
    match v {
        Value::Null => Some(default),
        v => v.as_f64().map(|x| x as f32),
    }
}

/// The texture setup of the whole document — every texture, image, sampler
/// and material texture slot — checked the way `gltf::Gltf::from_slice`
/// checks it (gltf-json 1.4 `Root::validate` + serde). The inline route errors
/// the whole tile on any of these, so extraction must decline on every one,
/// whether or not the slot is one it reads. `false` = decline.
fn textures_valid(json: &Value) -> bool {
    fn list<'v>(json: &'v Value, key: &str) -> Option<&'v [Value]> {
        match &json[key] {
            Value::Null => Some(&[][..]),
            Value::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    let (Some(textures), Some(images), Some(samplers), Some(materials)) = (
        list(json, "textures"),
        list(json, "images"),
        list(json, "samplers"),
        list(json, "materials"),
    ) else {
        return false;
    };
    let views = json["bufferViews"].as_array().map_or(0, Vec::len);
    let below = |v: &Value, n: usize| v.as_u64().is_some_and(|i| i < n as u64);
    let opt_below = |v: &Value, n: usize| v.is_null() || below(v, n);
    let opt_str = |v: &Value| v.is_null() || v.is_string();
    let opt_in =
        |v: &Value, set: &[u64]| v.is_null() || v.as_u64().is_some_and(|x| set.contains(&x));
    const WRAPS: &[u64] = &[33071, 33648, 10497];
    // A textureInfo: absent, or an object with an in-range integer `index` and
    // an integer `texCoord` when present.
    let info = |v: &Value| {
        v.is_null()
            || (v.is_object()
                && below(&v["index"], textures.len())
                && (v["texCoord"].is_null()
                    || v["texCoord"].as_u64().is_some_and(|t| t <= u32::MAX as u64)))
    };
    textures.iter().all(|t| {
        // gltf-json reports a missing `source` as `Missing`.
        t.is_object()
            && below(&t["source"], images.len())
            && opt_below(&t["sampler"], samplers.len())
    }) && images.iter().all(|i| {
        i.is_object()
            && opt_below(&i["bufferView"], views)
            && opt_str(&i["uri"])
            // gltf's `Image::source()` unwraps the mime type of a view image.
            && if i["bufferView"].is_null() {
                opt_str(&i["mimeType"])
            } else {
                i["mimeType"].is_string()
            }
    }) && samplers.iter().all(|s| {
        s.is_object()
            && opt_in(&s["magFilter"], &[9728, 9729])
            && opt_in(&s["minFilter"], &[9728, 9729, 9984, 9985, 9986, 9987])
            && opt_in(&s["wrapS"], WRAPS)
            && opt_in(&s["wrapT"], WRAPS)
    }) && materials.iter().all(|m| {
        let pbr = &m["pbrMetallicRoughness"];
        m.is_object()
            && info(&pbr["baseColorTexture"])
            && info(&pbr["metallicRoughnessTexture"])
            && info(&m["normalTexture"])
            && info(&m["occlusionTexture"])
            && info(&m["emissiveTexture"])
    })
}

/// Every material of the document, in index order, plus the base-colour
/// textures they use (one entry per glTF texture). A decline is a material
/// shape this cannot reproduce. Runs after [`textures_valid`].
fn extract_materials(
    json: &Value,
    bin: Option<&[u8]>,
) -> Result<(Vec<ExtractedMaterial>, Vec<ExtractedTexture>), Stop> {
    let Some(materials) = json["materials"].as_array() else {
        // Absent is "no materials"; present-but-not-an-array fails serde, so it
        // declines rather than rendering everything with the default material.
        return if json["materials"].is_null() {
            Ok(Default::default())
        } else {
            Err(Decline("materials: not an array"))
        };
    };
    let mut out = Vec::with_capacity(materials.len());
    let mut textures = Vec::new();
    // glTF texture index → index into `textures`, so two materials sharing a
    // texture share one copy of its bytes.
    let mut seen = std::collections::HashMap::new();
    for m in materials {
        let pbr = &m["pbrMetallicRoughness"];
        // The same set the consumer's `decode_material` reads: factors, flags
        // and the base-colour texture. The other texture slots are validated
        // (`textures_valid`) but, like inline, never read.
        let mut mat = ExtractedMaterial {
            double_sided: m["doubleSided"].as_bool().unwrap_or(false),
            unlit: !m["extensions"]["KHR_materials_unlit"].is_null(),
            ..ExtractedMaterial::default()
        };
        if let Some(c) = pbr["baseColorFactor"].as_array() {
            let v: Vec<f32> = c
                .iter()
                .filter_map(|x| x.as_f64())
                .map(|x| x as f32)
                .collect();
            mat.base_color = <[f32; 4]>::try_from(v)
                .map_err(|_| Decline("material: baseColorFactor is not 4 numbers"))?;
        }
        mat.metallic = opt_f32(&pbr["metallicFactor"], mat.metallic)
            .ok_or(Decline("material: metallicFactor is not a number"))?;
        mat.roughness = opt_f32(&pbr["roughnessFactor"], mat.roughness)
            .ok_or(Decline("material: roughnessFactor is not a number"))?;
        mat.alpha_mode = if m["alphaMode"].is_null() {
            TileAlphaMode::Opaque
        } else {
            match m["alphaMode"].as_str() {
                Some("OPAQUE") => TileAlphaMode::Opaque,
                Some("MASK") => {
                    let cutoff = opt_f32(&m["alphaCutoff"], 0.5)
                        .ok_or(Decline("material: alphaCutoff is not a number"))?;
                    TileAlphaMode::Mask(cutoff)
                }
                Some("BLEND") => TileAlphaMode::Blend,
                _ => return Err(Decline("material: invalid alphaMode")),
            }
        };
        if let Some(tex) = pbr["baseColorTexture"]["index"].as_u64() {
            let ix = match seen.get(&tex) {
                Some(&ix) => ix,
                None => {
                    textures.push(base_color_texture(json, bin, tex as usize)?);
                    let ix = textures.len() as u32 - 1;
                    seen.insert(tex, ix);
                    ix
                }
            };
            mat.base_color_texture = Some(ix);
        }
        out.push(mat);
    }
    Ok((out, textures))
}

/// One base-colour texture, encoded bytes copied out of the BIN chunk. It
/// declines where the inline decode errors (a URI image, a buffer outside the
/// BIN chunk, a MIME type it cannot decode), so the tile takes the prepared
/// route and inline reproduces that error.
fn base_color_texture(
    json: &Value,
    bin: Option<&[u8]>,
    tex: usize,
) -> Result<ExtractedTexture, Stop> {
    let texture = &json["textures"][tex];
    let source = texture["source"]
        .as_u64()
        .ok_or(Decline("base colour texture: no source"))?;
    let image = &json["images"][source as usize];
    let view = image["bufferView"]
        .as_u64()
        .ok_or(Decline("base colour image: a URI, not a bufferView"))? as usize;
    let mime = image["mimeType"]
        .as_str()
        .ok_or(Decline("base colour image: no mimeType"))?;
    if !matches!(mime, "image/png" | "image/jpeg" | "image/ktx2") {
        return Err(Decline("base colour image: not png, jpeg or ktx2"));
    }
    if !json["buffers"][0]["uri"].is_null() {
        return Err(Decline("buffer 0: an external uri"));
    }
    let bytes = crate::buffer_view_slice(json, bin, view)
        .map_err(|_| Decline("base colour image: bufferView outside the BIN chunk"))?
        .to_vec();
    let sampler = match texture["sampler"].as_u64() {
        Some(s) => &json["samplers"][s as usize],
        None => &Value::Null,
    };
    Ok(ExtractedTexture {
        image: TileImage::Encoded {
            mime: mime.to_string(),
            bytes,
        },
        wrap_s: TextureWrap::of(&sampler["wrapS"]).ok_or(Decline("sampler: invalid wrapS"))?,
        wrap_t: TextureWrap::of(&sampler["wrapT"]).ok_or(Decline("sampler: invalid wrapT"))?,
    })
}

/// Walk one node: its own mesh primitives first, then its children — the
/// inline route's order, which is the order the consumer spawns entities in.
fn extract_node(
    json: &Value,
    bin: Option<&[u8]>,
    node_ix: usize,
    parent: Mat4,
    depth: usize,
    out: &mut Vec<ExtractedPrimitive>,
) -> Result<(), Stop> {
    if depth > MAX_NODE_DEPTH {
        return Err(Decline("node graph deeper than 256 levels"));
    }
    let node = &json["nodes"][node_ix];
    if node.is_null() {
        // The gltf crate rejects the file.
        return Err(Decline("node: dangling index"));
    }
    let local = node_matrix(node).ok_or(Decline("node: malformed matrix or TRS"))?;
    let global = mat4_mul(&parent, &local);

    let mesh = opt_index(&node["mesh"]).ok_or(Decline("node: mesh index not an integer"))?;
    if let Some(mesh_ix) = mesh {
        let prims = json["meshes"][mesh_ix as usize]["primitives"]
            .as_array()
            .ok_or(Decline("mesh: missing, or no primitives array"))?;
        for (prim_ix, prim) in prims.iter().enumerate() {
            // Non-TRIANGLES content (POINTS/LINES, and the splat/point
            // renderers behind them) is the consumer's business.
            // Absent `mode` is glTF's default 4/TRIANGLES; present-but-not-an-
            // integer declines rather than defaulting to 4 (see `opt_index`).
            match opt_index(&prim["mode"]) {
                Some(None) | Some(Some(4)) => {}
                _ => return Err(Decline("primitive: mode is not TRIANGLES")),
            }
            out.push(extract_primitive(
                json,
                bin,
                prim,
                global,
                mesh_ix,
                prim_ix as u64,
            )?);
        }
    }

    // `children` is an `Option<Vec<Index<Node>>>`: absent is legal, present-but-
    // not-an-array fails serde. Ignoring it would drop the whole subtree and
    // render a partial scene where the inline route errors.
    if !node["children"].is_null() {
        let children = node["children"]
            .as_array()
            .ok_or(Decline("node: children not an array"))?;
        for child in children {
            let ix = child
                .as_u64()
                .ok_or(Decline("node: a child index is not an integer"))?;
            extract_node(json, bin, ix as usize, global, depth + 1, out)?;
        }
    }
    Ok(())
}

/// Decline reasons of one vertex attribute: `[integer components, any other
/// shape]`. Core glTF allows normalized integer `TEXCOORD_n`/`COLOR_n`
/// without any extension, so that case has its own reason.
type AttrWhy = [&'static str; 2];
const POSITION_WHY: AttrWhy = [
    "POSITION: integer (quantized) components",
    "POSITION: not a plain FLOAT VEC3 accessor",
];
const NORMAL_WHY: AttrWhy = [
    "NORMAL: integer (quantized) components",
    "NORMAL: not a plain FLOAT VEC3 accessor",
];
const TEXCOORD_WHY: AttrWhy = [
    "TEXCOORD_0: integer (normalized) components",
    "TEXCOORD_0: not a plain FLOAT VEC2 accessor",
];
const COLOR_WHY: AttrWhy = [
    "COLOR_0: integer (normalized) components",
    "COLOR_0: not a plain FLOAT VEC4 accessor",
];

/// One TRIANGLES primitive → typed buffers.
fn extract_primitive(
    json: &Value,
    bin: Option<&[u8]>,
    prim: &Value,
    transform: Mat4,
    mesh_ix: u64,
    prim_ix: u64,
) -> Result<ExtractedPrimitive, Stop> {
    let attrs = &prim["attributes"];
    // A primitive whose geometry hangs off an extension (Draco) has no plain
    // POSITION accessor to read.
    let pos_ix = attrs["POSITION"]
        .as_u64()
        .ok_or(Decline("POSITION: missing (geometry in an extension)"))?;
    let positions = float_attribute::<3>(json, bin, pos_ix as usize, "VEC3", POSITION_WHY)?;

    // Optional attributes. Present-but-unreadable DECLINES — it must never
    // fall through as absent: a missing NORMAL means "smooth-compute", which
    // is a different mesh from one whose normals we simply failed to read.
    let normals = optional_float::<3>(json, bin, attrs, "NORMAL", "VEC3", NORMAL_WHY)?;
    let uvs = optional_float::<2>(json, bin, attrs, "TEXCOORD_0", "VEC2", TEXCOORD_WHY)?;
    let colors = optional_float::<4>(json, bin, attrs, "COLOR_0", "VEC4", COLOR_WHY)?;
    let indices = match &prim["indices"] {
        Value::Null => None,
        v => {
            let ix = v
                .as_u64()
                .ok_or(Decline("indices: accessor index not an integer"))?;
            Some(
                read_indices(json, bin, ix as usize)?
                    .ok_or(Decline("indices: not a plain u8/u16/u32 SCALAR accessor"))?,
            )
        }
    };

    // bevy's `compute_normals` panics on an index past the vertex count, and
    // the inline route runs it on the frame thread; never extract (or compute
    // normals off-thread for) what the inline route cannot draw.
    if indices
        .as_ref()
        .is_some_and(|ix| ix.iter().any(|&i| i as usize >= positions.len()))
    {
        return Err(Decline("indices: an index past the vertex count"));
    }

    let material =
        opt_index(&prim["material"]).ok_or(Decline("primitive: material index not an integer"))?;

    Ok(ExtractedPrimitive {
        transform,
        mesh_ix,
        prim_ix,
        material: material.map(|i| i as usize),
        bounds: bounds_of(&positions),
        positions,
        normals,
        uvs,
        colors,
        indices,
        // Filled by `prepare_tile_inner` once the feature table is read.
        feature_uv1: None,
        feature_of_triangle: None,
    })
}

/// An OPTIONAL `FLOAT` vertex attribute: `Ok(None)` = absent.
fn optional_float<const N: usize>(
    json: &Value,
    bin: Option<&[u8]>,
    attrs: &Value,
    name: &str,
    dims: &str,
    why: AttrWhy,
) -> Result<Option<Vec<[f32; N]>>, Stop> {
    match &attrs[name] {
        Value::Null => Ok(None),
        v => {
            let ix = v.as_u64().ok_or(Decline(why[1]))?;
            float_attribute::<N>(json, bin, ix as usize, dims, why).map(Some)
        }
    }
}

/// Read a `FLOAT` vertex attribute. Any other component type (normalized
/// u8/u16, quantized) or a sparse accessor declines: it is a conversion whose
/// rounding would have to match the `gltf` crate's exactly, and "close
/// enough" is not a thing this seam can offer.
fn float_attribute<const N: usize>(
    json: &Value,
    bin: Option<&[u8]>,
    acc_ix: usize,
    dims: &str,
    why: AttrWhy,
) -> Result<Vec<[f32; N]>, Stop> {
    let acc = &json["accessors"][acc_ix];
    match acc["componentType"].as_u64() {
        Some(5126) => {}
        // BYTE, UNSIGNED_BYTE, SHORT, UNSIGNED_SHORT.
        Some(5120..=5123) => return Err(Decline(why[0])),
        _ => return Err(Decline(why[1])),
    }
    if acc["type"].as_str() != Some(dims) || !acc["sparse"].is_null() {
        return Err(Decline(why[1]));
    }
    Ok(read_accessor::<N>(json, bin, acc_ix)?)
}

/// Read an index accessor widened to u32 (u8/u16/u32 — the same set the `gltf`
/// crate's `ReadIndices::into_u32` accepts). `Ok(None)` = decline.
fn read_indices(
    json: &Value,
    bin: Option<&[u8]>,
    acc_ix: usize,
) -> Result<Option<Vec<u32>>, DecodeError> {
    let acc = &json["accessors"][acc_ix];
    if acc["type"].as_str() != Some("SCALAR") || !acc["sparse"].is_null() {
        return Ok(None);
    }
    let width = match acc["componentType"].as_u64() {
        Some(5121) => 1usize,
        Some(5123) => 2,
        Some(5125) => 4,
        _ => return Ok(None),
    };
    let count = acc["count"]
        .as_u64()
        .ok_or("index accessor without count")? as usize;
    let bv_ix = acc["bufferView"]
        .as_u64()
        .ok_or("index accessor without bufferView")? as usize;
    let bv = &json["bufferViews"][bv_ix];
    if bv["buffer"].as_u64() != Some(0) {
        return Err("index bufferView must reference buffer 0 (BIN chunk)".into());
    }
    let bin = bin.ok_or("index accessor references the BIN chunk but the GLB has none")?;
    let bv_offset = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let bv_len = bv["byteLength"]
        .as_u64()
        .ok_or("index bufferView without byteLength")? as usize;
    let stride = bv["byteStride"]
        .as_u64()
        .map(|s| s as usize)
        .unwrap_or(width);
    let acc_offset = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let view = bin
        .get(bv_offset..bv_offset + bv_len)
        .ok_or("index bufferView out of BIN bounds")?;

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = acc_offset + i * stride;
        let bytes = view
            .get(at..at + width)
            .ok_or_else(|| format!("index accessor {acc_ix} element {i} out of bounds"))?;
        out.push(match width {
            1 => u32::from(bytes[0]),
            2 => u32::from(u16::from_le_bytes(bytes.try_into().unwrap())),
            _ => u32::from_le_bytes(bytes.try_into().unwrap()),
        });
    }
    Ok(Some(out))
}

// ── f32 transform math ───────────────────────────────────────────────────────
//
// Hand-rolled (this crate has no math dependency and must not grow one), but
// NOT freely written: every operation below mirrors the `gltf` crate's
// `Transform::matrix()` and `glam`'s `Mat4 * Mat4` operand order and
// association, because the consumer's inline route composes tile transforms
// with exactly those.
//
// The agreement is to within an ulp, NOT bit-for-bit on every backend. Two
// known sources: (1) JSON numbers arrive through `serde_json` as f64 and are
// narrowed here, where the `gltf` crate parses them straight to f32, so a
// decimal within half an ulp of an f32 boundary double-rounds differently;
// (2) glam's SCALAR backend fuses its `mul_add` chain where the plain
// `a*x + b*y + …` below does not, so a target with FMA can differ in the last
// bit (glam's wasm32 simd128 backend — where this actually ships — is not
// fused and agrees). A tile takes ONE route end to end, so the worst case is
// an ulp-scale seam between an extracted tile and a declined neighbour: far
// below the RTC/planetary-rebase scale anything renders at.

/// `a * b`, column-major.
fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0f32; 16];
    for col in 0..4 {
        let (x, y, z, w) = (b[col * 4], b[col * 4 + 1], b[col * 4 + 2], b[col * 4 + 3]);
        for row in 0..4 {
            out[col * 4 + row] = a[row] * x + a[4 + row] * y + a[8 + row] * z + a[12 + row] * w;
        }
    }
    out
}

/// A node's local transform: `matrix` verbatim, else `T × R × S` from
/// translation/rotation/scale (glTF defaults when absent). `None` = decline —
/// a malformed `matrix`/TRS is a placement the inline route would never draw
/// (the `gltf` crate fails the file), so guessing one renders the tile in the
/// wrong place instead of erroring with it.
fn node_matrix(node: &Value) -> Option<Mat4> {
    // Present-but-not-an-array must decline too, not fall through to the TRS
    // branch: `Node::matrix` is an `Option<[f32; 16]>`, so `"matrix": 5` fails
    // serde and the inline route never draws the node, where composing TRS from
    // three absent keys would place it at the ORIGIN and draw it.
    if !node["matrix"].is_null() {
        let m = node["matrix"].as_array()?;
        if m.len() != 16 {
            return None;
        }
        let mut out = [0f32; 16];
        for (o, v) in out.iter_mut().zip(m) {
            *o = v.as_f64()? as f32;
        }
        return Some(out);
    }
    let t = read_floats::<3>(node, "translation", [0.0; 3])?;
    let r = read_floats::<4>(node, "rotation", [0.0, 0.0, 0.0, 1.0])?;
    let s = read_floats::<3>(node, "scale", [1.0; 3])?;

    let mut translation = IDENTITY;
    translation[12..15].copy_from_slice(&t);
    let mut scale = IDENTITY;
    scale[0] = s[0];
    scale[5] = s[1];
    scale[10] = s[2];
    Some(mat4_mul(
        &mat4_mul(&translation, &quaternion_matrix(r)),
        &scale,
    ))
}

/// Rotation matrix of an xyzw quaternion, term for term as the `gltf` crate
/// builds it.
fn quaternion_matrix([x, y, z, s]: [f32; 4]) -> Mat4 {
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx2, xy2, xz2) = (x2 * x, x2 * y, x2 * z);
    let (yy2, yz2, zz2) = (y2 * y, y2 * z, z2 * z);
    let (sx2, sy2, sz2) = (x2 * s, y2 * s, z2 * s);
    [
        1.0 - yy2 - zz2,
        xy2 + sz2,
        xz2 - sy2,
        0.0,
        xy2 - sz2,
        1.0 - xx2 - zz2,
        yz2 + sx2,
        0.0,
        xz2 + sy2,
        yz2 - sx2,
        1.0 - xx2 - yy2,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

/// A fixed-width float array property, `default` when absent. `None` =
/// decline (wrong length, or a non-numeric element) — same reasoning as
/// [`node_matrix`]: silently returning the default is a wrong placement.
fn read_floats<const N: usize>(node: &Value, key: &str, default: [f32; N]) -> Option<[f32; N]> {
    let Some(arr) = node[key].as_array() else {
        return node[key].is_null().then_some(default);
    };
    if arr.len() != N {
        return None;
    }
    let mut out = default;
    for (o, v) in out.iter_mut().zip(arr) {
        *o = v.as_f64()? as f32;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The identity every route starts from must survive composition exactly.
    #[test]
    fn identity_composition_is_exact() {
        let m = node_matrix(&serde_json::json!({ "translation": [10.0, 0.0, 0.0] })).unwrap();
        assert_eq!(mat4_mul(&IDENTITY, &m), m);
        let mut want = IDENTITY;
        want[12] = 10.0;
        assert_eq!(m, want);
    }

    /// A 90° rotation about Y, composed with a translation and a scale, in the
    /// `gltf` crate's order — guards the operand order, not the formula: a
    /// `S × R × T` mix-up still round-trips the axes but puts the translation
    /// through the rotation.
    #[test]
    fn trs_composes_translate_rotate_scale() {
        let m = node_matrix(&serde_json::json!({
            "translation": [1.0, 2.0, 3.0],
            "rotation": [0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2],
            "scale": [2.0, 2.0, 2.0],
        }))
        .unwrap();
        // Translation column is untouched by R and S in T×R×S.
        assert_eq!(&m[12..15], &[1.0, 2.0, 3.0]);
        // +X maps to -Z, scaled by 2.
        assert!(
            (m[0] - 0.0).abs() < 1e-6 && (m[2] + 2.0).abs() < 1e-6,
            "{m:?}"
        );
    }

    /// `ExtractOptions::textures` off is the 0.2 rule: any image or texture
    /// declines. On, the same (texture-less, scene-less) document extracts.
    #[test]
    fn textures_off_declines_textured_documents() {
        let json = serde_json::json!({
            "images": [{ "mimeType": "image/png", "bufferView": 0 }],
            "bufferViews": [{ "buffer": 0, "byteLength": 4 }],
        });
        let off = ExtractOptions {
            textures: false,
            ..Default::default()
        };
        assert!(extract_tile_meshes(&json, None, off).unwrap().is_none());
        assert!(
            extract_tile_meshes(&json, None, ExtractOptions::default())
                .unwrap()
                .is_some()
        );
    }

    /// `KHR_materials_unlit` may stay required: the consumer's `gltf` enables
    /// it and both routes read it the same way (a photorealistic layer requires
    /// it on every tile). Any other surviving required extension still declines.
    #[test]
    fn required_unlit_extracts() {
        let bin = vec![0u8; 36];
        let mut json = doc(serde_json::json!({ "attributes": { "POSITION": 0 }, "material": 0 }));
        json["extensionsUsed"] = serde_json::json!(["KHR_materials_unlit"]);
        json["extensionsRequired"] = serde_json::json!(["KHR_materials_unlit"]);
        json["materials"] = serde_json::json!([{ "extensions": { "KHR_materials_unlit": {} } }]);
        let out = extract_tile_meshes(&json, Some(&bin), ExtractOptions::default())
            .unwrap()
            .expect("a required KHR_materials_unlit extracts");
        assert!(out.materials[0].unlit);
        json["extensionsRequired"] =
            serde_json::json!(["KHR_materials_unlit", "KHR_texture_transform"]);
        assert!(
            extract_tile_meshes(&json, Some(&bin), ExtractOptions::default())
                .unwrap()
                .is_none()
        );
    }

    /// Each decline names its rule, so a host can say why a layer stays on
    /// the main thread: a surviving required extension by name, normalized
    /// integer UVs (legal core glTF), a non-TRIANGLES mode. Every reason here
    /// is checked against a control that extracts.
    #[test]
    fn declines_name_their_rule() {
        let why = |json: &Value, bin: &[u8]| {
            extract_tile_meshes_why(json, Some(bin), ExtractOptions::default())
                .unwrap()
                .err()
        };
        let bin = vec![0u8; 36];
        let ok = doc(serde_json::json!({ "attributes": { "POSITION": 0 } }));
        assert_eq!(why(&ok, &bin).as_deref(), None, "control extracts");

        let mut required = ok.clone();
        required["extensionsRequired"] =
            serde_json::json!(["KHR_materials_unlit", "KHR_texture_transform"]);
        assert_eq!(
            why(&required, &bin).as_deref(),
            Some("extensionsRequired: KHR_texture_transform")
        );
        required["extensionsRequired"] = serde_json::json!(["KHR_something_new"]);
        assert_eq!(
            why(&required, &bin).as_deref(),
            Some("extensionsRequired: KHR_something_new")
        );

        // Accessor 1 is UNSIGNED_SHORT; made VEC2 it is a normalized UV set.
        let mut uv16 = doc(serde_json::json!({ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } }));
        uv16["accessors"][1]["type"] = serde_json::json!("VEC2");
        uv16["accessors"][1]["normalized"] = serde_json::json!(true);
        assert_eq!(
            why(&uv16, &bin).as_deref(),
            Some("TEXCOORD_0: integer (normalized) components")
        );
        let mut uv_sparse = uv16.clone();
        uv_sparse["accessors"][1]["componentType"] = serde_json::json!(5126);
        uv_sparse["accessors"][1]["sparse"] = serde_json::json!({ "count": 0 });
        assert_eq!(
            why(&uv_sparse, &bin).as_deref(),
            Some("TEXCOORD_0: not a plain FLOAT VEC2 accessor")
        );

        let points = doc(serde_json::json!({ "mode": 0, "attributes": { "POSITION": 0 } }));
        assert_eq!(
            why(&points, &bin).as_deref(),
            Some("primitive: mode is not TRIANGLES")
        );

        let off = ExtractOptions {
            textures: false,
            ..Default::default()
        };
        let mut textured = ok.clone();
        textured["images"] = serde_json::json!([{ "mimeType": "image/png", "bufferView": 0 }]);
        assert_eq!(
            extract_tile_meshes_why(&textured, Some(&bin), off)
                .unwrap()
                .err()
                .as_deref(),
            Some("textures off (ExtractOptions::textures)")
        );
    }

    #[test]
    fn declines_surviving_required_extension() {
        let json = serde_json::json!({ "extensionsRequired": ["KHR_something_new"] });
        assert!(
            extract_tile_meshes(&json, None, ExtractOptions::default())
                .unwrap()
                .is_none()
        );
    }

    /// An index past the vertex count declines (bevy's `compute_normals`
    /// panics on it inline); the same primitive with in-range indices extracts.
    #[test]
    fn out_of_range_index_declines_extraction() {
        let mut bin = vec![0u8; 36];
        for i in [0u16, 1, 3] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        bin.extend_from_slice(&[0, 0]);
        let mut json = doc(serde_json::json!({ "attributes": { "POSITION": 0 }, "indices": 1 }));
        json["accessors"][1] = serde_json::json!({ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" });
        json["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({ "buffer": 0, "byteOffset": 36, "byteLength": 6 }));
        let opts = ExtractOptions::default();
        assert!(
            extract_tile_meshes(&json, Some(&bin), opts)
                .unwrap()
                .is_none(),
            "index 3 of 3 vertices"
        );
        bin[40..42].copy_from_slice(&2u16.to_le_bytes());
        let out = extract_tile_meshes(&json, Some(&bin), opts)
            .unwrap()
            .expect("in-range indices extract");
        assert_eq!(out.primitives[0].indices.as_deref(), Some(&[0, 1, 2][..]));
    }

    /// A document with no scene is legal and renders nothing — it must not be
    /// mistaken for a decline (that would send every empty tile on a pointless
    /// second decode).
    #[test]
    fn empty_document_extracts_to_no_primitives() {
        let out = extract_tile_meshes(&serde_json::json!({}), None, ExtractOptions::default())
            .unwrap()
            .expect("accepted");
        assert!(out.primitives.is_empty() && out.materials.is_empty());
    }

    /// A minimal one-triangle document, parameterised by the bits the decline
    /// lattice turns on.
    fn doc(prim: serde_json::Value) -> Value {
        serde_json::json!({
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [prim] }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                          { "bufferView": 0, "componentType": 5123, "count": 3, "type": "VEC3" }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
        })
    }

    /// POINTS/LINES content belongs to the consumer's own renderers, and a
    /// non-`FLOAT` attribute would need the `gltf` crate's exact normalization
    /// rounding — both decline rather than guess.
    #[test]
    fn declines_non_triangle_and_non_float_attributes() {
        let bin = vec![0u8; 36];
        let points = doc(serde_json::json!({ "mode": 0, "attributes": { "POSITION": 0 } }));
        assert!(
            extract_tile_meshes(&points, Some(&bin), ExtractOptions::default())
                .unwrap()
                .is_none(),
            "POINTS declines"
        );
        let quantized = doc(serde_json::json!({ "attributes": { "POSITION": 1 } }));
        assert!(
            extract_tile_meshes(&quantized, Some(&bin), ExtractOptions::default())
                .unwrap()
                .is_none(),
            "u16 POSITION declines"
        );
        // The same document with a FLOAT position and the default mode is the
        // control: it must NOT decline, or the two asserts above prove nothing.
        let ok = doc(serde_json::json!({ "attributes": { "POSITION": 0 } }));
        let out = extract_tile_meshes(&ok, Some(&bin), ExtractOptions::default())
            .unwrap()
            .expect("plain triangles extract");
        assert_eq!(out.primitives.len(), 1);
        assert_eq!(out.primitives[0].positions.len(), 3);
    }

    /// Malformed shapes the `gltf` crate REJECTS (so the inline route errors
    /// the tile) must decline here, never be guessed into a tile that renders
    /// with the wrong material, the wrong placement, or as the wrong topology.
    #[test]
    fn malformed_shapes_decline_instead_of_guessing() {
        let bin = vec![0u8; 36];
        let prim = serde_json::json!({ "attributes": { "POSITION": 0 } });
        for (what, mut json) in [
            (
                "material index out of range",
                doc(serde_json::json!({
                    "attributes": { "POSITION": 0 }, "material": 7,
                })),
            ),
            (
                "non-integer mode",
                doc(serde_json::json!({
                    "attributes": { "POSITION": 0 }, "mode": "TRIANGLES",
                })),
            ),
            (
                "non-integer material",
                doc(serde_json::json!({
                    "attributes": { "POSITION": 0 }, "material": "red",
                })),
            ),
        ] {
            json["materials"] = serde_json::json!([{}]);
            assert!(
                extract_tile_meshes(&json, Some(&bin), ExtractOptions::default())
                    .unwrap()
                    .is_none(),
                "{what} must decline"
            );
        }
        // Node-level shapes: a 15-element `matrix` and a 3-element `rotation`
        // both used to fall through to a silently DIFFERENT transform.
        for (what, node) in [
            (
                "15-element matrix",
                serde_json::json!({ "mesh": 0, "matrix": vec![0.0f32; 15] }),
            ),
            (
                "3-element rotation",
                serde_json::json!({ "mesh": 0, "rotation": [0.0, 0.0, 1.0] }),
            ),
            (
                "non-numeric translation",
                serde_json::json!({ "mesh": 0, "translation": ["a", 0, 0] }),
            ),
            ("non-integer mesh", serde_json::json!({ "mesh": "cube" })),
            // Not an array at all: this used to fall through to the TRS branch
            // and place the node at the origin.
            (
                "non-array matrix",
                serde_json::json!({ "mesh": 0, "matrix": 5 }),
            ),
            (
                "non-array children",
                serde_json::json!({ "mesh": 0, "children": 3 }),
            ),
        ] {
            let mut json = doc(prim.clone());
            json["nodes"] = serde_json::json!([node]);
            assert!(
                extract_tile_meshes(&json, Some(&bin), ExtractOptions::default())
                    .unwrap()
                    .is_none(),
                "{what} must decline"
            );
        }
        // Document-level shapes. `scene` is an `Index`, `scenes` a `Vec<Scene>`,
        // `materials` a `Vec<Material>`, and `Scene::nodes` is REQUIRED — each
        // of these errors the inline route, so succeeding with an empty tile
        // would render a blank instead of failing.
        for (what, json) in [
            ("non-integer scene", serde_json::json!({ "scene": "main" })),
            (
                "out-of-range scene",
                serde_json::json!({ "scene": 5, "scenes": [{ "nodes": [] }] }),
            ),
            (
                "scene named with no scenes",
                serde_json::json!({ "scene": 0 }),
            ),
            ("non-array scenes", serde_json::json!({ "scenes": 3 })),
            (
                "scene without `nodes`",
                serde_json::json!({ "scenes": [{}] }),
            ),
            ("non-array materials", serde_json::json!({ "materials": 3 })),
        ] {
            assert!(
                extract_tile_meshes(&json, None, ExtractOptions::default())
                    .unwrap()
                    .is_none(),
                "{what} must decline"
            );
        }
        // Controls for the two shapes that legally draw nothing — without these
        // the loop above would pass on a function that declined everything.
        for (what, json) in [
            ("empty `scenes` list", serde_json::json!({ "scenes": [] })),
            (
                "scene with an empty `nodes`",
                serde_json::json!({ "scenes": [{ "nodes": [] }] }),
            ),
        ] {
            assert!(
                extract_tile_meshes(&json, None, ExtractOptions::default())
                    .unwrap()
                    .is_some(),
                "{what} must still extract"
            );
        }
    }

    #[test]
    fn material_defaults_are_the_gltf_defaults() {
        let json = serde_json::json!({ "materials": [{}, {
            "doubleSided": true,
            "extensions": { "KHR_materials_unlit": {} },
            "pbrMetallicRoughness": { "baseColorFactor": [0.5, 0.25, 0.0, 1.0], "metallicFactor": 0.0 },
        }] });
        let (mats, _) = extract_materials(&json, None).expect("materials");
        assert_eq!(mats[0], ExtractedMaterial::default());
        assert_eq!(mats[0].metallic, 1.0, "glTF default metallic is 1.0");
        assert_eq!(mats[1].base_color, [0.5, 0.25, 0.0, 1.0]);
        assert!(mats[1].double_sided && mats[1].unlit);
        assert_eq!((mats[1].metallic, mats[1].roughness), (0.0, 1.0));
        assert_eq!(mats[0].alpha_mode, TileAlphaMode::Opaque);
        assert_eq!(mats[1].alpha_mode, TileAlphaMode::Opaque);
    }

    #[test]
    fn extract_materials_reads_alpha_mode_and_cutoff() {
        let json = serde_json::json!({
            "materials": [
                { "alphaMode": "OPAQUE" },
                { "alphaMode": "MASK" },
                { "alphaMode": "MASK", "alphaCutoff": 0.25 },
                { "alphaMode": "BLEND", "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.8, 0.8, 0.0] } }
            ]
        });
        let (mats, _) = extract_materials(&json, None).expect("materials");
        assert_eq!(mats[0].alpha_mode, TileAlphaMode::Opaque);
        assert_eq!(mats[1].alpha_mode, TileAlphaMode::Mask(0.5));
        assert_eq!(mats[2].alpha_mode, TileAlphaMode::Mask(0.25));
        assert_eq!(mats[3].alpha_mode, TileAlphaMode::Blend);
        assert_eq!(mats[3].base_color, [0.8, 0.8, 0.8, 0.0]);
    }
}
