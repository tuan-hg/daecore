//! Unix directory metadata and opaque path bytes.

use crate::observe::Identity;
use std::{
    ffi::{CString, OsString},
    fs, io,
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        fs::MetadataExt,
    },
    path::{Path, PathBuf},
};

pub fn decode(raw: &[u8]) -> Option<PathBuf> {
    (!raw.contains(&0)).then(|| PathBuf::from(OsString::from_vec(raw.to_vec())))
}

pub fn encode(path: &Path) -> Vec<u8> {
    path.as_os_str().as_bytes().to_vec()
}

pub fn device(path: &Path) -> io::Result<u64> {
    Ok(fs::metadata(path)?.dev())
}

pub fn identity(path: &Path) -> io::Result<Identity> {
    let info = fs::metadata(path)?;
    if !info.is_dir() {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    Ok(Identity {
        device: info.dev(),
        file: info.ino().into(),
        // CPython 3.14 exposes st_birthtime_ns only on Windows.
        birth: 0,
        volume: String::new(),
    })
}

pub fn traversable(path: &Path) -> io::Result<()> {
    let name = CString::new(path.as_os_str().as_bytes())?;
    if unsafe { libc::access(name.as_ptr(), libc::R_OK | libc::X_OK) } != 0 {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(())
}

pub fn resolve(path: &Path) -> io::Result<PathBuf> {
    fs::canonicalize(path)
}

pub fn by_id(_: &Identity) -> Option<PathBuf> {
    None
}
