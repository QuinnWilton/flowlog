//! Compiles every program under `programs/` into a module of `OUT_DIR`
//! named after its file, which the library includes.

use std::fs;
use std::io;
use std::path::PathBuf;

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=programs");
    let mut programs: Vec<PathBuf> = fs::read_dir("programs")?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    programs.retain(|path| path.extension().is_some_and(|extension| extension == "dl"));
    programs.sort();
    for program in programs {
        flowlog_build::compile(program)?;
    }
    Ok(())
}
