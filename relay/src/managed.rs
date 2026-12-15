//! Bind one pipe to the program the OS actually started. Resolving the
//! command again can find a different app during an update.
use crate::{custody::managed_file, http::hex, installation::file_hash, wire::DIGEST};
use aws_lc_rs::digest::{SHA256, digest};
use serde_json::Value;
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

pub struct Entry {
    pub python: PathBuf,
    pub python_sha256: String,
    pub launcher: PathBuf,
    pub pin: File,
}

pub fn load(root: &Path) -> Option<Entry> {
    let image = mapped_image(root)?;
    let name = image.parent()?.file_name()?.to_str()?;
    if name.len() != 64 || !name.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let directory = root.join(name);
    let program = directory.join(if cfg!(windows) {
        "daecore-relay.exe"
    } else {
        "daecore-relay"
    });
    if image != program {
        return None;
    }
    let (_parents, pin) = managed_file(&directory.join("install.json"))?;
    pin.try_lock_shared().ok()?;
    let mut bytes = Vec::new();
    (&pin).take(65537).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 65536 || hex(digest(&SHA256, &bytes).as_ref()) != name {
        return None;
    }
    let config: Value = serde_json::from_slice(&bytes).ok()?;
    if config["helper"].as_str()? != DIGEST {
        return None;
    }
    for (path, key) in [
        (program, "program"),
        (directory.join("THIRD-PARTY.txt"), "notices"),
        (directory.join("mcp_relay.py"), "helper"),
    ] {
        let (_held, mut file) = managed_file(&path)?;
        if file.metadata().ok()?.len() > 128 * 1024 * 1024
            || file_hash(&mut file)? != config[key].as_str()?
        {
            return None;
        }
    }
    Some(Entry {
        python: PathBuf::from(config["python"].as_str()?),
        python_sha256: config["python_sha256"].as_str()?.to_owned(),
        launcher: directory.join("mcp_relay.py"),
        pin,
    })
}

#[cfg(not(any(windows, target_os = "macos")))]
fn mapped_image(_: &Path) -> Option<PathBuf> {
    std::env::current_exe().ok()
}

#[cfg(target_os = "macos")]
fn mapped_image(_: &Path) -> Option<PathBuf> {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
    let mut bytes = [0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the buffer is writable for its full reported length. Ask
    // the kernel for the running process, never re-resolve the host link.
    let len = unsafe {
        libc::proc_pidpath(
            libc::getpid(),
            bytes.as_mut_ptr().cast(),
            bytes.len() as u32,
        )
    };
    if len <= 0 || len as usize >= bytes.len() {
        return None;
    }
    Some(OsStr::from_bytes(&bytes[..len as usize]).into())
}

#[cfg(windows)]
fn mapped_image(root: &Path) -> Option<PathBuf> {
    use std::{
        ffi::OsString,
        os::windows::ffi::OsStringExt,
        path::{Component, Prefix},
    };
    use windows_sys::Win32::{
        Storage::FileSystem::QueryDosDeviceW,
        System::{ProcessStatus::K32GetMappedFileNameW, Threading::GetCurrentProcess},
    };
    let Component::Prefix(prefix) = root.components().next()? else {
        return None;
    };
    let Prefix::Disk(drive) = prefix.kind() else {
        return None;
    };
    let disk = [drive as u16, b':' as u16, 0];
    let mut device = vec![0u16; 32768];
    let mut path = vec![0u16; 32768];
    // SAFETY: disk is terminated. Both buffers remain live and their
    // sizes are in UTF-16 units. This address is in the running image.
    let (count, len) = unsafe {
        (
            QueryDosDeviceW(disk.as_ptr(), device.as_mut_ptr(), device.len() as u32),
            K32GetMappedFileNameW(
                GetCurrentProcess(),
                mapped_image as *const () as *const _,
                path.as_mut_ptr(),
                path.len() as u32,
            ),
        )
    };
    if count == 0 || len == 0 || len as usize >= path.len() {
        return None;
    }
    let first = device.iter().position(|c| *c == 0)?;
    let rest = path[..len as usize].strip_prefix(&device[..first])?;
    if rest.first().copied()? != b'\\' as u16 {
        return None;
    }
    Some(OsString::from_wide(&[&disk[..2], rest].concat()).into())
}
