//! Extract the wire contract and bind the generated launcher by content.
use std::{env, path::PathBuf, process::Command};

fn main() {
    for path in ["Cargo.toml", "contract.py", "bootstrap.py"] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=PYTHON_SYS_EXECUTABLE");
    let python = PathBuf::from(
        env::var_os("PYTHON_SYS_EXECUTABLE")
            .expect("set PYTHON_SYS_EXECUTABLE to an absolute path"),
    );
    assert!(python.is_absolute());
    println!("cargo:rerun-if-changed={}", python.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("wire.rs");
    let status = Command::new(python)
        .args(["-I", "-S", "contract.py"])
        .arg(out)
        .status()
        .unwrap();
    assert!(status.success(), "cannot load the generated relay contract");
}
