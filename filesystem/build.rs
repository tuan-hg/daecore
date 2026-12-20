//! Give the Windows worker its own name in Task Manager.

fn main() {
    #[cfg(windows)]
    label();
}

#[cfg(windows)]
fn label() {
    use std::{env, path::PathBuf, process::Command};

    println!("cargo:rerun-if-changed=src/windows.rc");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let sdk = find_msvc_tools::find_windows_sdk(&arch).expect("install the Windows SDK");
    let rc = sdk
        .path()
        .map(|dir| dir.join("rc.exe"))
        .find(|path| path.is_file())
        .expect("missing Windows SDK resource compiler");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("checker.res");
    let status = Command::new(rc)
        .args(["/nologo", "/fo"])
        .arg(&output)
        .arg("src/windows.rc")
        .status()
        .expect("cannot start the Windows resource compiler");
    assert!(status.success(), "cannot compile the file checker label");
    println!(
        "cargo:rustc-link-arg-bin=daecore-file-check={}",
        output.display()
    );
}
