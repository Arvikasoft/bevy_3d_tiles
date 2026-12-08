//! Compare a 3D Tiles 1.1 tileset with its 3D Tiles 2.0 draft conversion.
//!
//! ```bash
//! cargo run --example tiles2_compare --features tiles-2-draft -- <dir>...
//! ```
//!
//! Each directory holds `tileset.json` and `root.tileset.gltf` for the same
//! tree. Both are built into tile trees (1.1 with the Z-up to Bevy map and
//! the 2.0 box size floor, 2.0 with the identity) and compared by
//! `tileset2::compare_trees`. Prints PASS or the first differences per
//! directory. Exits 1 on any difference.

use std::path::Path;
use std::process::ExitCode;

use bevy::math::DMat4;
use bevy_3d_tiles::schema::parse_tileset;
use bevy_3d_tiles::tileset2;
use bevy_3d_tiles::traversal::{TileTree, TreeFrame, ZUP_TO_BEVY};

fn compare(dir: &Path) -> Result<usize, Vec<String>> {
    let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| vec![format!("{name}: {e}")]);
    let mut v1 =
        parse_tileset(&read("tileset.json")?).map_err(|e| vec![format!("tileset.json: {e}")])?;
    tileset2::floor_flat_boxes(&mut v1.root);
    let a = TileTree::build(&v1, ZUP_TO_BEVY, TreeFrame::Local).map_err(|e| vec![e])?;
    let v2 = tileset2::parse(&read("root.tileset.gltf")?).map_err(|e| vec![e])?;
    let b = tileset2::build_tree(&v2, DMat4::IDENTITY).map_err(|e| vec![e])?;
    let diffs = tileset2::compare_trees(&a, &b);
    if diffs.is_empty() {
        Ok(a.len())
    } else {
        Err(diffs)
    }
}

fn main() -> ExitCode {
    let dirs: Vec<String> = std::env::args().skip(1).collect();
    if dirs.is_empty() {
        eprintln!("usage: tiles2_compare <dir>...");
        return ExitCode::from(2);
    }
    let mut failed = false;
    for dir in &dirs {
        match compare(Path::new(dir)) {
            Ok(n) => println!("PASS {dir} ({n} nodes)"),
            Err(diffs) => {
                failed = true;
                println!("FAIL {dir} ({} differences)", diffs.len());
                for d in diffs.iter().take(10) {
                    println!("  {d}");
                }
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
