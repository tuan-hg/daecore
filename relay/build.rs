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
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(python)
        .args(["-I", "-S", "contract.py"])
        .arg(out.join("wire.rs"))
        .status()
        .unwrap();
    assert!(status.success(), "cannot load the generated relay contract");
    #[cfg(windows)]
    link_windows_label(&out);
}

#[cfg(windows)]
fn link_windows_label(out: &std::path::Path) {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let sdk = find_msvc_tools::find_windows_sdk(&arch).expect("install the Windows SDK");
    let rc = sdk
        .path()
        .map(|dir| dir.join("rc.exe"))
        .find(|path| path.is_file())
        .expect("missing Windows SDK resource compiler");
    let status = Command::new(rc)
        .current_dir(out)
        .args(["/nologo", "/fo", "relay.res", "relay.rc"])
        .status()
        .expect("cannot start the Windows resource compiler");
    assert!(status.success(), "cannot compile the Windows relay label");
    println!(
        "cargo:rustc-link-arg-bin=daecore-relay={}",
        out.join("relay.res").display()
    );
}
