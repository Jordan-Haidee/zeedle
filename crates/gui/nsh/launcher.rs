//! Development launcher. NSH builds its own native host and bundles the TSX app.
use std::{env, io, path::Path, process::Command};

fn main() -> io::Result<()> {
    let status = Command::new("nsh")
        .arg("run")
        .args(env::args_os().skip(1))
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/gui/nsh"))
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!("nsh run exited with {status}")));
    }
    Ok(())
}
