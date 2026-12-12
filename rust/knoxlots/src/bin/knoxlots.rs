//! knoxlots: work with Project Zomboid lot files.
//!
//!     knoxlots verify <lots folder>          read every file, write it back, compare bytes
//!     knoxlots rebuild <lots folder>         also rebuild each cell's pack and tile table
//!                                            from a plain grid of squares and compare
//!     knoxlots blank-chunkdata <in> <out>    copy a lots folder with every chunkdata blank
//!     knoxlots export <lots> <src> [--keep-zombie]   cell sources made from existing lot files
//!     knoxlots compile <src> <out> [--threads N]     lot files made from cell sources
//!     knoxlots compare <a> <b>               same .lotheader and .lotpack files in both folders?
//!
//! Exit status 0 when everything matched, 1 when something did not, 2 on bad usage.

#[path = "../worker/mod.rs"]
mod worker;
use knoxlots::cell::Cell;
use knoxlots::chunkdata::ChunkData;
use knoxlots::header::Header;
use knoxlots::compile::{blank_chunkdata_bytes, compile_kcell_bytes, export_cell, Manifest};
use knoxlots::pack::Pack;
use knoxlots::render::{render_lots, tile_list};
use knoxlots::sha256;
use std::{env, fs, io::Write, path::Path, path::PathBuf, process::ExitCode};

#[derive(Default)]
struct Tally {
    files: usize,
    same: usize,
    failures: Vec<String>,
}

impl Tally {
    fn note(&mut self, name: &str, ok: Result<bool, String>) {
        self.files += 1;
        match ok {
            Ok(true) => self.same += 1,
            Ok(false) => self.failures.push(format!("{name}: written back different")),
            Err(e) => self.failures.push(format!("{name}: {e}")),
        }
    }
}

fn files(dir: &str) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .collect();
    v.sort();
    Ok(v)
}

fn name_of(p: &Path) -> String {
    p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string()
}

/// Read a cell's header and pack, build the cell, and write them out again.
fn rebuild(head_bytes: &[u8], pack_bytes: &[u8]) -> Result<(bool, bool), String> {
    let h = Header::parse(head_bytes)?;
    let p = Pack::parse(pack_bytes)?;
    let levels = (h.max_z - h.min_z + 1) as usize;
    let cell = Cell::from_pack(&h.tiles, &p, levels)?;
    let (table, pack) = cell.to_pack();
    let mut h2 = h.clone();
    h2.tiles = table;
    Ok((pack.write() == pack_bytes, h2.write() == head_bytes))
}

fn verify(dir: &str, deep: bool) -> ExitCode {
    let entries = match files(dir) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let (mut heads, mut packs, mut datas, mut cells) =
        (Tally::default(), Tally::default(), Tally::default(), Tally::default());
    for path in &entries {
        let name = name_of(path);
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let Ok(bytes) = fs::read(path) else {
            eprintln!("{name}: could not be read");
            continue;
        };
        match ext {
            "lotheader" => {
                heads.note(&name, Header::parse(&bytes).map(|h| h.write() == bytes));
                if deep {
                    let pack_path = path.with_file_name(format!("world_{}.lotpack", name.trim_end_matches(".lotheader")));
                    match fs::read(&pack_path) {
                        Ok(pb) => match rebuild(&bytes, &pb) {
                            Ok((p, h)) => cells.note(&name, Ok(p && h)),
                            Err(e) => cells.note(&name, Err(e)),
                        },
                        Err(_) => cells.note(&name, Err("its lotpack is missing".into())),
                    }
                }
            }
            "lotpack" => packs.note(&name, Pack::parse(&bytes).map(|p| p.write() == bytes)),
            "bin" if name.starts_with("chunkdata_") => {
                datas.note(&name, ChunkData::parse(&bytes).map(|c| c.write() == bytes))
            }
            _ => {}
        }
    }
    let mut bad = heads.files == 0;
    let mut rows = vec![("lotheader", &heads), ("lotpack", &packs), ("chunkdata", &datas)];
    if deep {
        rows.push(("cell rebuilt from squares", &cells));
    }
    for (what, t) in rows {
        println!("{what:26} {} of {} identical", t.same, t.files);
        for f in t.failures.iter().take(3) {
            println!("    {f}");
        }
        bad |= !t.failures.is_empty();
    }
    if bad {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn blank(input: &str, output: &str) -> ExitCode {
    let entries = match files(input) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = fs::create_dir_all(output) {
        eprintln!("{output}: {e}");
        return ExitCode::from(2);
    }
    let blank = ChunkData { head: [0, 1], grid: vec![0; 1024], blocks: vec![] }.write();
    let (mut copied, mut blanked) = (0, 0);
    for path in entries.iter().filter(|p| p.is_file()) {
        let name = name_of(path);
        let dest = Path::new(output).join(&name);
        let res = if name.starts_with("chunkdata_") && name.ends_with(".bin") {
            blanked += 1;
            fs::write(&dest, &blank)
        } else {
            copied += 1;
            fs::copy(path, &dest).map(|_| ())
        };
        if let Err(e) = res {
            eprintln!("{name}: {e}");
            return ExitCode::FAILURE;
        }
    }
    println!("{copied} files copied, {blanked} chunkdata files made blank, into {output}");
    ExitCode::SUCCESS
}

fn cell_of(name: &str, prefix: &str, suffix: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    let (x, y) = rest.split_once('_')?;
    Some((x.parse().ok()?, y.parse().ok()?))
}

fn export(lots: &str, src: &str, keep_zombie: bool) -> ExitCode {
    let entries = match files(lots) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = fs::create_dir_all(src) {
        eprintln!("{src}: {e}");
        return ExitCode::from(2);
    }
    let (mut n, mut failed) = (0, 0);
    let mut field = (8, 8);
    for path in &entries {
        let name = name_of(path);
        let Some((x, y)) = cell_of(&name, "", ".lotheader") else {
            if name.ends_with(".lotheader") {
                // Cells are u32 here: a negative one cannot be exported, so say so.
                failed += 1;
                eprintln!("{name}: not a cell this tool can read (negative or malformed coordinates)");
            }
            continue;
        };
        let result = (|| -> Result<(), String> {
            let h = Header::parse(&fs::read(path).map_err(|e| e.to_string())?)?;
            field = (h.field_a, h.field_b);
            let pack_path = path.with_file_name(format!("world_{x}_{y}.lotpack"));
            let p = Pack::parse(&fs::read(&pack_path).map_err(|e| format!("{}: {e}", name_of(&pack_path)))?)?;
            let k = export_cell(x, y, &h, &p, keep_zombie)?;
            fs::write(Path::new(src).join(format!("cell_{x}_{y}.kcell")), k.write()?).map_err(|e| e.to_string())
        })();
        match result {
            Ok(()) => n += 1,
            Err(e) => {
                failed += 1;
                eprintln!("{name}: {e}");
            }
        }
    }
    let m = Manifest { origin_x: 21000, field_a: field.0, field_b: field.1, ..Manifest::default() };
    if let Err(e) = fs::write(Path::new(src).join("source.txt"), m.write()) {
        eprintln!("source.txt: {e}");
        return ExitCode::FAILURE;
    }
    let tail = if failed > 0 { format!(", {failed} failed") } else { String::new() };
    println!("{n} cell sources written to {src}{tail}");
    if failed > 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}

fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    let name = name_of(dest);
    let tmp = dest.with_file_name(format!(".{name}.tmp"));
    fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    fs::rename(&tmp, dest).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        e.to_string()
    })
}

fn non_empty_file(p: &Path) -> bool {
    fs::metadata(p).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

struct CompileOpts<'a> {
    threads: usize,
    resume: bool,
    progress: bool,
    hashes: Option<&'a str>,
}

fn compile(src: &str, out: &str, opts: CompileOpts<'_>) -> ExitCode {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;

    let manifest_path = Path::new(src).join("source.txt");
    let manifest = match fs::read_to_string(&manifest_path)
        .map_err(|e| format!("{}: {e}", manifest_path.display()))
        .and_then(|t| Manifest::parse(&t))
    {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let spawn = match &manifest.spawn_map {
        None => None,
        Some(rel) => match fs::read(Path::new(src).join(rel))
            .map_err(|e| format!("{rel}: {e}"))
            .and_then(|b| knoxlots::bmp::read_grey(&b))
        {
            Ok(img) => Some(img),
            Err(e) => {
                eprintln!("spawn map: {e}");
                return ExitCode::from(2);
            }
        },
    };
    let entries = match files(src) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let (cells, unreadable): (Vec<PathBuf>, Vec<PathBuf>) = entries
        .into_iter()
        .filter(|p| name_of(p).ends_with(".kcell"))
        .partition(|p| cell_of(&name_of(p), "cell_", ".kcell").is_some());
    if let Some(p) = unreadable.first() {
        eprintln!("{}: not a cell_<x>_<y>.kcell this tool can read (negative or malformed)", name_of(p));
        return ExitCode::from(2);
    }
    if cells.is_empty() {
        eprintln!("{src}: no cell_<x>_<y>.kcell files");
        return ExitCode::from(2);
    }
    if let Err(e) = fs::create_dir_all(out) {
        eprintln!("{out}: {e}");
        return ExitCode::from(2);
    }
    // Remove any orphaned temp files left by an interrupted run.
    if let Ok(existing) = fs::read_dir(out) {
        for entry in existing.flatten() {
            let n = name_of(&entry.path());
            if n.starts_with('.') && n.ends_with(".tmp") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    let total = cells.len();
    let done = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    let last_report_ms = AtomicU64::new(0);
    let errors = std::sync::Mutex::new(Vec::<String>::new());
    let hashes = opts.hashes.map(|_| std::sync::Mutex::new(Vec::<(String, String)>::with_capacity(total * 3)));
    let blank_chunk = blank_chunkdata_bytes();
    let blank_hash = opts.hashes.map(|_| sha256::hex(blank_chunk));

    std::thread::scope(|scope| {
        for _ in 0..opts.threads.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = cells.get(i) else { break };
                let name = name_of(path);
                let (x, y) = cell_of(&name, "cell_", ".kcell").expect("filtered above");
                let o = Path::new(out);
                let h_name = format!("{x}_{y}.lotheader");
                let p_name = format!("world_{x}_{y}.lotpack");
                let c_name = format!("chunkdata_{x}_{y}.bin");
                let h_path = o.join(&h_name);
                let p_path = o.join(&p_name);
                let c_path = o.join(&c_name);

                let res = (|| -> Result<Option<[(String, String); 3]>, String> {
                    if opts.resume
                        && non_empty_file(&h_path)
                        && non_empty_file(&p_path)
                        && non_empty_file(&c_path)
                    {
                        if hashes.is_some() {
                            let hh = sha256::hex(&fs::read(&h_path).map_err(|e| e.to_string())?);
                            let ph = sha256::hex(&fs::read(&p_path).map_err(|e| e.to_string())?);
                            let ch = sha256::hex(&fs::read(&c_path).map_err(|e| e.to_string())?);
                            return Ok(Some([(h_name, hh), (p_name, ph), (c_name, ch)]));
                        }
                        return Ok(None);
                    }
                    let raw = fs::read(path).map_err(|e| e.to_string())?;
                    let f = compile_kcell_bytes(&raw, Some((x, y)), &manifest, spawn.as_ref())?;
                    write_atomic(&h_path, &f.header)?;
                    write_atomic(&p_path, &f.pack)?;
                    write_atomic(&c_path, blank_chunk)?;
                    if let Some(ref bh) = blank_hash {
                        let hh = sha256::hex(&f.header);
                        let ph = sha256::hex(&f.pack);
                        Ok(Some([(h_name, hh), (p_name, ph), (c_name, bh.clone())]))
                    } else {
                        Ok(None)
                    }
                })();
                match res {
                    Ok(cell_hashes) => {
                        if let (Some(ref store), Some(items)) = (&hashes, cell_hashes) {
                            store.lock().unwrap().extend(items);
                        }
                        let cur = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if opts.progress {
                            let elapsed_ms = started.elapsed().as_millis() as u64;
                            let prev = last_report_ms.load(Ordering::Relaxed);
                            if (cur == total || elapsed_ms.saturating_sub(prev) >= 250)
                                && last_report_ms
                                    .compare_exchange(prev, elapsed_ms, Ordering::Relaxed, Ordering::Relaxed)
                                    .is_ok()
                            {
                                println!("progress {cur}/{total}");
                                let _ = std::io::stdout().flush();
                            }
                        }
                    }
                    Err(e) => errors.lock().unwrap().push(format!("{name}: {e}")),
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    let final_done = done.load(Ordering::Relaxed);
    if opts.progress {
        println!("progress {final_done}/{total}");
        let _ = std::io::stdout().flush();
    }
    if errors.is_empty() {
        if let (Some(h_out), Some(store)) = (opts.hashes, hashes) {
            let mut items = store.into_inner().unwrap();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            let mut json = String::with_capacity(items.len() * 96 + 4);
            json.push('{');
            for (idx, (k, v)) in items.iter().enumerate() {
                if idx > 0 {
                    json.push(',');
                }
                json.push_str(&format!("\"{k}\": \"{v}\""));
            }
            json.push('}');
            if let Err(e) = write_atomic(Path::new(h_out), json.as_bytes()) {
                eprintln!("{h_out}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    println!("{final_done} of {total} cells compiled into {out}");
    for e in errors.iter().take(5) {
        eprintln!("  {e}");
    }
    if errors.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn compare(a: &str, b: &str) -> ExitCode {
    let list = |d: &str| -> Result<Vec<String>, String> {
        Ok(files(d)?.iter().map(|p| name_of(p)).filter(|n| n.ends_with(".lotheader") || n.ends_with(".lotpack")).collect())
    };
    let (la, lb) = match (list(a), list(b)) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let (mut same, mut different, mut missing) = (0, Vec::new(), 0);
    for n in &la {
        match (fs::read(Path::new(a).join(n)), fs::read(Path::new(b).join(n))) {
            (Ok(x), Ok(y)) if x == y => same += 1,
            (Ok(_), Ok(_)) => different.push(n.clone()),
            _ => missing += 1,
        }
    }
    let extra = lb.iter().filter(|n| !la.contains(n)).count();
    println!("{same} of {} files identical, {} different, {missing} missing from b, {extra} only in b", la.len(), different.len());
    for n in different.iter().take(5) {
        println!("    differs: {n}");
    }
    if different.is_empty() && missing == 0 && extra == 0 && same > 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn cmd_tile_list(args: &[&str]) -> ExitCode {
    if args.len() != 7 {
        return ExitCode::from(2);
    }
    let Ok(ox) = args[1].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(oy) = args[2].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(x) = args[3].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(y) = args[4].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(w) = args[5].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(h) = args[6].parse::<i32>() else { return ExitCode::from(2) };
    match tile_list(Path::new(args[0]), ox, oy, x, y, w, h) {
        Ok(names) => {
            let stdout = std::io::stdout();
            let mut out = std::io::BufWriter::new(stdout.lock());
            for n in names {
                let _ = writeln!(out, "{n}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_render(args: &[&str]) -> ExitCode {
    if args.len() < 10 {
        return ExitCode::from(2);
    }
    let lots = Path::new(args[0]);
    let sprites = Path::new(args[1]);
    let out_raw = Path::new(args[2]);
    let Ok(ox) = args[3].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(oy) = args[4].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(x) = args[5].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(y) = args[6].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(w) = args[7].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(h) = args[8].parse::<i32>() else { return ExitCode::from(2) };
    let Ok(tw) = args[9].parse::<i32>() else { return ExitCode::from(2) };
    let mut max_level: Option<i32> = None;
    let mut skip_blends = false;
    let mut i = 10;
    while i < args.len() {
        match args[i] {
            "--max-level" if i + 1 < args.len() => {
                let Ok(ml) = args[i + 1].parse::<i32>() else { return ExitCode::from(2) };
                max_level = Some(ml);
                i += 2;
            }
            "--skip-blends" => {
                skip_blends = true;
                i += 1;
            }
            _ => return ExitCode::from(2),
        }
    }
    match render_lots(lots, sprites, out_raw, ox, oy, x, y, w, h, tw, max_level, skip_blends) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(3),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_compile(args: &[&str]) -> ExitCode {
    if args.len() < 2 {
        return ExitCode::from(2);
    }
    let (src, out) = (args[0], args[1]);
    let mut opts = CompileOpts {
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        resume: false,
        progress: false,
        hashes: None,
    };
    let mut i = 2;
    while i < args.len() {
        match args[i] {
            "--threads" if i + 1 < args.len() => {
                let Ok(n) = args[i + 1].parse() else { return ExitCode::from(2) };
                opts.threads = n;
                i += 2;
            }
            "--resume" => {
                opts.resume = true;
                i += 1;
            }
            "--progress" => {
                opts.progress = true;
                i += 1;
            }
            "--hashes" if i + 1 < args.len() => {
                opts.hashes = Some(args[i + 1]);
                i += 2;
            }
            _ => return ExitCode::from(2),
        }
    }
    compile(src, out, opts)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let strs: Vec<&str> = args.iter().map(String::as_str).collect();
    match strs.as_slice() {
        ["source-worker-version"] => { println!("1"); ExitCode::SUCCESS }
        ["compile-version"] => { println!("2"); ExitCode::SUCCESS }
        ["source-worker", job] => match worker::run(job) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => { eprintln!("{e}"); ExitCode::FAILURE }
        },
        ["verify", dir] => verify(dir, false),
        ["rebuild", dir] => verify(dir, true),
        ["blank-chunkdata", input, output] => blank(input, output),
        ["export", lots, src] => export(lots, src, false),
        ["export", lots, src, "--keep-zombie"] => export(lots, src, true),
        ["compile", rest @ ..] => cmd_compile(rest),
        ["compare", a, b] => compare(a, b),
        ["tile-list", rest @ ..] => cmd_tile_list(rest),
        ["render", rest @ ..] => cmd_render(rest),
        _ => {
            eprintln!("usage:\n  knoxlots verify <lots folder>\n  knoxlots rebuild <lots folder>\n  knoxlots blank-chunkdata <in> <out>\n  knoxlots export <lots> <src> [--keep-zombie]\n  knoxlots compile <src> <out> [--threads N] [--resume] [--progress] [--hashes <path>]\n  knoxlots compare <a> <b>\n  knoxlots tile-list <lots> <ox> <oy> <X> <Y> <W> <H>\n  knoxlots render <lots> <sprites.bin> <out.raw> <ox> <oy> <X> <Y> <W> <H> <TW> [--max-level L] [--skip-blends]");
            ExitCode::from(2)
        }
    }
}
