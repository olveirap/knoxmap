//! From a cell source (`.kcell`) to the lot files, and back for checking.

use crate::bmp::GreyImage;
use crate::cell::{CHUNK, CHUNKS, SIDE};
use crate::chunkdata::ChunkData;
use crate::header::{Header, Room, CHUNK_VALUES};
use crate::kcell::{KCell, MAGIC as KCELL_MAGIC};
use crate::pack::{Pack, MAGIC as PACK_MAGIC};
use crate::spawn;
use crate::{check_levels, put_u32, Reader};
use std::sync::OnceLock;

/// The world-wide settings in `source.txt`.
///
/// ```text
/// format = knoxlots-source 1
/// origin_x = 21000        # tile x of the world's west edge, in lot-file coordinates (70 * 300)
/// origin_y = 0
/// spawn_map = Worthville_ZombieSpawnMap.bmp    # optional, path relative to this file
/// field_a = 8             # optional; two header values that have always been 8
/// field_b = 8
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub origin_x: i64,
    pub origin_y: i64,
    pub spawn_map: Option<String>,
    pub field_a: u32,
    pub field_b: u32,
}

impl Default for Manifest {
    fn default() -> Self {
        Manifest { origin_x: 0, origin_y: 0, spawn_map: None, field_a: 8, field_b: 8 }
    }
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Manifest, String> {
        let mut m = Manifest::default();
        let mut format_seen = false;
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| format!("line {}: no '='", n + 1))?;
            let (k, v) = (k.trim(), v.trim());
            let num = |what: &str| v.parse::<i64>().map_err(|_| format!("line {}: {what} is not a number", n + 1));
            match k {
                "format" => {
                    if v != "knoxlots-source 1" {
                        return Err(format!("format \"{v}\" is not known"));
                    }
                    format_seen = true;
                }
                "origin_x" => m.origin_x = num("origin_x")?,
                "origin_y" => m.origin_y = num("origin_y")?,
                "spawn_map" => m.spawn_map = Some(v.to_string()),
                "field_a" => m.field_a = num("field_a")? as u32,
                "field_b" => m.field_b = num("field_b")? as u32,
                _ => return Err(format!("line {}: \"{k}\" is not a known setting", n + 1)),
            }
        }
        if !format_seen {
            return Err("the first setting must be: format = knoxlots-source 1".into());
        }
        Ok(m)
    }

    pub fn write(&self) -> String {
        let mut s = String::from("format = knoxlots-source 1\n");
        s += &format!("origin_x = {}\norigin_y = {}\n", self.origin_x, self.origin_y);
        if let Some(p) = &self.spawn_map {
            s += &format!("spawn_map = {p}\n");
        }
        s += &format!("field_a = {}\nfield_b = {}\n", self.field_a, self.field_b);
        s
    }
}

/// The three files of one cell.
pub struct CellFiles {
    pub header: Vec<u8>,
    pub pack: Vec<u8>,
    pub chunkdata: Vec<u8>,
}

/// Blank `chunkdata_*.bin` bytes, computed once and shared across every cell.
pub fn blank_chunkdata_bytes() -> &'static [u8] {
    static BLANK: OnceLock<Vec<u8>> = OnceLock::new();
    BLANK
        .get_or_init(|| ChunkData { head: [0, 1], grid: vec![0; 1024], blocks: vec![] }.write())
        .as_slice()
}

fn zombie_bytes_for(cell_x: u32, cell_y: u32, stored: Option<&[u8]>, m: &Manifest, spawn_map: Option<&GreyImage>) -> Vec<u8> {
    if let Some(z) = stored {
        return z.to_vec();
    }
    let Some(img) = spawn_map else { return vec![0; CHUNK_VALUES] };
    let grey = img.view();
    // The cell's west and north edges in tiles from the picture's corner. In
    // tiles, not chunks: a world origin is a whole number of 300-tile cells,
    // and an odd one is 4 tiles off the 8-tile chunk grid, so counting it in
    // chunks refused every map placed at an odd cell.
    let base_x = cell_x as i64 * 256 - m.origin_x;
    let base_y = cell_y as i64 * 256 - m.origin_y;
    let mut out = vec![0u8; CHUNK_VALUES];
    for cx in 0..CHUNKS {
        for cy in 0..CHUNKS {
            out[spawn::index(cx, cy)] = grey.chunk_intensity(
                base_x + (cx * spawn::CHUNK) as i64,
                base_y + (cy * spawn::CHUNK) as i64,
            );
        }
    }
    out
}

/// The zombie bytes for a cell: its own if it carries them, else from the spawn map,
/// else none.
pub fn zombie_bytes(k: &KCell, m: &Manifest, spawn_map: Option<&GreyImage>) -> Vec<u8> {
    zombie_bytes_for(k.cell_x, k.cell_y, k.zombie.as_deref(), m, spawn_map)
}

pub fn compile_cell(k: &KCell, m: &Manifest, spawn_map: Option<&GreyImage>) -> CellFiles {
    let (tiles, pack) = k.squares.to_pack_bytes();
    let header = Header {
        version: 1,
        tiles,
        field_a: m.field_a,
        field_b: m.field_b,
        min_z: k.min_z,
        max_z: k.min_z + k.squares.levels as i32 - 1,
        rooms: k.rooms.clone(),
        buildings: k.buildings.clone(),
        chunk_values: zombie_bytes(k, m, spawn_map),
    };
    CellFiles {
        header: header.write(),
        pack,
        chunkdata: blank_chunkdata_bytes().to_vec(),
    }
}

fn get_str(r: &mut Reader) -> Result<String, String> {
    let b = r.bytes(2)?;
    let n = u16::from_le_bytes([b[0], b[1]]) as usize;
    String::from_utf8(r.bytes(n)?.to_vec()).map_err(|_| "a name is not text".to_string())
}

/// Compile raw `.kcell` bytes straight into `.lotheader`, `.lotpack`, and `chunkdata`
/// using flat square buffers instead of allocating a `Vec<u32>` per square.
pub fn compile_kcell_bytes(
    data: &[u8],
    expected_xy: Option<(u32, u32)>,
    m: &Manifest,
    spawn_map: Option<&GreyImage>,
) -> Result<CellFiles, String> {
    const NONE: u32 = 0xFFFF_FFFF;
    let mut r = Reader::new(data);
    if r.bytes(4)? != KCELL_MAGIC {
        return Err("not a cell source file".into());
    }
    let version = r.u32()?;
    if version != 1 && version != 2 {
        return Err(format!("cell source version {version} is not known"));
    }
    let (cell_x, cell_y, min_z, levels) = (r.u32()?, r.u32()?, r.i32()?, r.u32()? as usize);
    if let Some((ex, ey)) = expected_xy {
        if (cell_x, cell_y) != (ex, ey) {
            return Err(format!("the file says it is cell {cell_x}_{cell_y}"));
        }
    }
    if levels == 0 || levels > 64 {
        return Err(format!("{levels} levels"));
    }
    check_levels(min_z, min_z + levels as i32 - 1)?;
    let n_names = r.u32()? as usize;
    let mut names = Vec::with_capacity(n_names.min(1 << 20));
    for _ in 0..n_names {
        names.push(get_str(&mut r)?);
    }
    let nr = r.u32()? as usize;
    let mut rooms = Vec::with_capacity(nr.min(1 << 20));
    for _ in 0..nr {
        let name = get_str(&mut r)?;
        let z = r.i32()?;
        let nrect = r.u32()? as usize;
        let mut rects = Vec::with_capacity(nrect.min(1 << 16));
        for _ in 0..nrect {
            rects.push([r.u32()?, r.u32()?, r.u32()?, r.u32()?]);
        }
        let nobj = r.u32()? as usize;
        let mut objects = Vec::with_capacity(nobj.min(1 << 16));
        for _ in 0..nobj {
            objects.push([r.u32()?, r.u32()?, r.u32()?]);
        }
        rooms.push(Room { name, z, rects, objects });
    }
    let nb = r.u32()? as usize;
    let mut buildings = Vec::with_capacity(nb.min(1 << 20));
    for _ in 0..nb {
        let k = r.u32()? as usize;
        let mut b = Vec::with_capacity(k.min(1 << 16));
        for _ in 0..k {
            let room = r.u32()?;
            if room as usize >= rooms.len() {
                return Err(format!("a building names room {room} of {}", rooms.len()));
            }
            b.push(room);
        }
        buildings.push(b);
    }
    let zombie: Option<&[u8]> = match r.bytes(1)?[0] {
        0 => None,
        1 => Some(r.bytes(CHUNK_VALUES)?),
        f => return Err(format!("zombie flag {f}")),
    };

    let total = levels * SIDE * SIDE;
    // 0 means empty; otherwise (payload_index + 1), where payload[idx] = n (1 + tiles.len()),
    // payload[idx + 1] = room, payload[idx + 2 .. idx + 1 + n] = tile indexes.
    let mut offsets = vec![0u32; total];
    let mut payload: Vec<u32> = Vec::with_capacity(r.left() / 4);
    let mut used = vec![false; names.len()];
    let mut at = 0usize;
    while at < total {
        let n = r.u32()?;
        if n == NONE {
            let c = r.u32()? as usize;
            if c == 0 || c > total - at {
                return Err(format!("a run of {c} empty squares at {at} of {total}"));
            }
            at += c;
        } else {
            let n_usize = n as usize;
            if n_usize == 0 || n_usize * 4 > r.left() {
                return Err("a square runs past the end of the file".into());
            }
            let start = payload.len() as u32;
            payload.push(n);
            let room = r.u32()?;
            payload.push(room);
            for _ in 1..n_usize {
                let t = r.u32()?;
                if t as usize >= names.len() {
                    return Err(format!("tile {t} is not in the table of {}", names.len()));
                }
                used[t as usize] = true;
                payload.push(t);
            }
            let (z, rest) = (at / (SIDE * SIDE), at % (SIDE * SIDE));
            let (y, x) = (rest / SIDE, rest % SIDE);
            offsets[(z * SIDE + x) * SIDE + y] = start + 1;
            at += 1;
        }
    }
    if r.left() != 0 {
        return Err(format!("{} bytes after the squares", r.left()));
    }

    let mut table: Vec<String> = (0..names.len())
        .filter(|&i| used[i])
        .map(|i| names[i].clone())
        .collect();
    table.sort();
    table.dedup();
    let mut number = vec![0u32; names.len()];
    for (i, name) in names.iter().enumerate() {
        if used[i] {
            number[i] = table.binary_search(name).expect("a used name is in the table") as u32;
        }
    }

    let num_chunks = CHUNKS * CHUNKS;
    let pack_start = 12 + 8 * num_chunks;
    let mut pack = Vec::with_capacity(pack_start + payload.len() * 4);
    pack.extend_from_slice(PACK_MAGIC);
    put_u32(&mut pack, 1);
    put_u32(&mut pack, num_chunks as u32);
    pack.resize(pack_start, 0);

    const SQUARES_PER_CHUNK_LEVEL: usize = CHUNK * CHUNK;
    for i in 0..num_chunks {
        let off = pack.len() as u64;
        let pos = 12 + i * 8;
        pack[pos..pos + 8].copy_from_slice(&off.to_le_bytes());
        let (cx, cy) = (i / CHUNKS, i % CHUNKS);
        let mut run = 0u32;
        for z in 0..levels {
            for r_sq in 0..SQUARES_PER_CHUNK_LEVEL {
                let (x, y) = (cx * CHUNK + r_sq / CHUNK, cy * CHUNK + r_sq % CHUNK);
                let sq_off = offsets[(z * SIDE + x) * SIDE + y];
                if sq_off == 0 {
                    run += 1;
                } else {
                    if run > 0 {
                        put_u32(&mut pack, NONE);
                        put_u32(&mut pack, run);
                        run = 0;
                    }
                    let idx = (sq_off - 1) as usize;
                    let n = payload[idx] as usize;
                    put_u32(&mut pack, n as u32);
                    put_u32(&mut pack, payload[idx + 1]);
                    for &t in &payload[idx + 2..idx + 1 + n] {
                        put_u32(&mut pack, number[t as usize]);
                    }
                }
            }
        }
        if run > 0 {
            put_u32(&mut pack, NONE);
            put_u32(&mut pack, run);
        }
    }

    let header = Header {
        version: 1,
        tiles: table,
        field_a: m.field_a,
        field_b: m.field_b,
        min_z,
        max_z: min_z + levels as i32 - 1,
        rooms,
        buildings,
        chunk_values: zombie_bytes_for(cell_x, cell_y, zombie, m, spawn_map),
    };
    Ok(CellFiles {
        header: header.write(),
        pack,
        chunkdata: blank_chunkdata_bytes().to_vec(),
    })
}

/// A cell source made from existing lot files (to check the compiler, or to move a
/// map made elsewhere). `keep_zombie` stores the header's bytes; without it they are
/// left for the spawn map.
pub fn export_cell(cell_x: u32, cell_y: u32, header: &Header, pack: &Pack, keep_zombie: bool) -> Result<KCell, String> {
    let levels = (header.max_z - header.min_z + 1) as usize;
    let squares = crate::cell::Cell::from_pack(&header.tiles, pack, levels)?;
    Ok(KCell {
        cell_x,
        cell_y,
        min_z: header.min_z,
        rooms: header.rooms.clone(),
        buildings: header.buildings.clone(),
        zombie: keep_zombie.then(|| header.chunk_values.clone()),
        squares,
    })
}
