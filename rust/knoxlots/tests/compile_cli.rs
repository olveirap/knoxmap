use knoxlots::cell::{Cell, Square};
use knoxlots::compile::{compile_cell, compile_kcell_bytes, Manifest};
use knoxlots::header::Room;
use knoxlots::kcell::KCell;
use knoxlots::sha256;
use std::fs;
use std::process::Command;

fn sample_cell(x: u32, y: u32, min_z: i32) -> KCell {
    let mut c = Cell::empty(2);
    // Intentionally unsorted and with an unused tile name.
    let wall = c.name_index("walls_exterior_house_01_0");
    let _unused = c.name_index("unused_tile_99");
    let grass = c.name_index("blends_natural_01_0");
    let floor = c.name_index("floors_interior_tilesandwood_01_0");
    for tx in 0..256 {
        for ty in 0..256 {
            if (tx + ty) % 3 != 0 {
                c.set(0, tx, ty, Some(Square { room: 0xFFFF_FFFF, tiles: vec![grass] }));
            }
        }
    }
    c.set(0, 10, 20, Some(Square { room: 0, tiles: vec![floor, wall] }));
    c.set(1, 255, 255, Some(Square { room: 0xFFFF_FFFF, tiles: vec![wall] }));
    KCell {
        cell_x: x,
        cell_y: y,
        min_z,
        rooms: vec![Room { name: "bedroom".into(), z: min_z, rects: vec![[10, 20, 1, 1]], objects: vec![[4, 1, 2]] }],
        buildings: vec![vec![0]],
        zombie: None,
        squares: c,
    }
}

#[test]
fn compile_kcell_bytes_matches_compile_cell_byte_for_byte() {
    for min_z in [0, -2] {
        let mut k = sample_cell(83, 2, min_z);
        for zombie in [None, Some(vec![7u8; 1024])] {
            k.zombie = zombie;
            let raw = k.write().unwrap();
            let expected = compile_cell(&k, &Manifest::default(), None);
            let fast = compile_kcell_bytes(&raw, Some((83, 2)), &Manifest::default(), None).unwrap();
            assert_eq!(fast.header, expected.header);
            assert_eq!(fast.pack, expected.pack);
            assert_eq!(fast.chunkdata, expected.chunkdata);
        }
    }
}

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256::hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256::hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256::hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn cli_compile_supports_progress_hashes_and_resume() {
    let exe = env!("CARGO_BIN_EXE_knoxlots");
    let ver = Command::new(exe).arg("compile-version").output().unwrap();
    assert!(ver.status.success());
    assert_eq!(String::from_utf8_lossy(&ver.stdout).trim(), "2");

    let base = std::env::temp_dir().join(format!("knoxlots_cli_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let out = base.join("lots");
    let hashes_path = base.join("hashes.json");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("source.txt"), Manifest::default().write()).unwrap();
    for (x, y) in [(1, 2), (3, 4)] {
        let bytes = sample_cell(x, y, 0).write().unwrap();
        fs::write(src.join(format!("cell_{x}_{y}.kcell")), bytes).unwrap();
    }

    let first = Command::new(exe)
        .args([
            "compile",
            src.to_str().unwrap(),
            out.to_str().unwrap(),
            "--threads",
            "2",
            "--progress",
            "--hashes",
            hashes_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(first.status.success(), "stderr: {}", String::from_utf8_lossy(&first.stderr));
    let stdout = String::from_utf8_lossy(&first.stdout);
    assert!(stdout.contains("progress 2/2"), "stdout was: {stdout}");

    let hashes_text = fs::read_to_string(&hashes_path).unwrap();
    for (x, y) in [(1, 2), (3, 4)] {
        for name in [
            format!("{x}_{y}.lotheader"),
            format!("world_{x}_{y}.lotpack"),
            format!("chunkdata_{x}_{y}.bin"),
        ] {
            let file_bytes = fs::read(out.join(&name)).unwrap();
            let expected_hash = sha256::hex(&file_bytes);
            assert!(
                hashes_text.contains(&format!("\"{name}\": \"{expected_hash}\"")),
                "missing or wrong hash for {name} in {hashes_text}"
            );
        }
    }

    // Remove one cell's outputs and write a sentinel into the other cell's lotheader
    // to prove --resume skips the completed cell and only recompiles the missing one.
    fs::remove_file(out.join("3_4.lotheader")).unwrap();
    fs::remove_file(out.join("world_3_4.lotpack")).unwrap();
    fs::remove_file(out.join("chunkdata_3_4.bin")).unwrap();
    let sentinel = b"SENTINEL_HEADER_KEPT";
    fs::write(out.join("1_2.lotheader"), sentinel).unwrap();

    let resumed = Command::new(exe)
        .args([
            "compile",
            src.to_str().unwrap(),
            out.to_str().unwrap(),
            "--threads",
            "2",
            "--resume",
            "--progress",
            "--hashes",
            hashes_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(resumed.status.success(), "stderr: {}", String::from_utf8_lossy(&resumed.stderr));
    assert_eq!(fs::read(out.join("1_2.lotheader")).unwrap(), sentinel);
    assert!(out.join("3_4.lotheader").exists());
    let resumed_hashes = fs::read_to_string(&hashes_path).unwrap();
    assert!(resumed_hashes.contains(&format!(
        "\"1_2.lotheader\": \"{}\"",
        sha256::hex(sentinel)
    )));
    assert!(resumed_hashes.contains("\"3_4.lotheader\":"));

    let _ = fs::remove_dir_all(&base);
}
