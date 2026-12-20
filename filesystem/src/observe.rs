//! Distinguish an unavailable volume from a confirmed absence.

use crate::platform;
use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Debug, Eq, PartialEq)]
pub struct Identity {
    pub device: u64,
    pub file: u128,
    pub birth: u64,
    pub volume: String,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Workspace,
    Folder,
}

pub enum Observation {
    Present(PathBuf, Identity),
    Moved(PathBuf, Identity),
    Failed(PathBuf, io::Error),
    Replaced(Identity),
    Missing,
    Unverified,
}

fn disappeared(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

fn listed(path: &Path) -> io::Result<bool> {
    Ok(fs::read_dir(path)?.next().transpose()?.is_some())
}

fn readable(path: &Path) -> io::Result<PathBuf> {
    platform::traversable(path)?;
    listed(path)?;
    platform::resolve(path)
}

fn same_directory(path: &Path, wanted: &Identity) -> bool {
    platform::identity(path).is_ok_and(|found| found == *wanted)
}

fn moved(root: &Path, wanted: &Identity) -> Option<PathBuf> {
    if wanted.file == 0 || wanted.birth == 0 {
        return None;
    }
    if let Some(path) = platform::by_id(wanted)
        && same_directory(&path, wanted)
    {
        return Some(path);
    }
    let siblings = fs::read_dir(root.parent()?).ok()?;
    for item in siblings.take(256) {
        let entry = item.ok()?;
        if entry.file_type().is_ok_and(|kind| kind.is_dir())
            && same_directory(&entry.path(), wanted)
        {
            return Some(entry.path());
        }
    }
    None
}

fn storage_proof(parent: &Path, info: fs::Metadata, known: Option<&Identity>) -> Observation {
    let proof = match known {
        Some(id) if info.is_dir() => platform::device(parent).map(|device| device == id.device),
        Some(_) => Ok(false),
        None => listed(parent),
    };
    match proof {
        Ok(true) => Observation::Missing,
        Ok(false) => Observation::Unverified,
        Err(e) => Observation::Failed(parent.into(), e),
    }
}

fn storage(root: &Path, known: Option<&Identity>) -> Observation {
    for parent in root.ancestors().skip(1) {
        match fs::metadata(parent) {
            Ok(info) => return storage_proof(parent, info, known),
            Err(e) if e.kind() != io::ErrorKind::NotFound => {
                return Observation::Failed(parent.into(), e);
            }
            Err(_) => (),
        }
        // A broken link can hide an offline mount for a never-seen folder.
        if known.is_none() && fs::symlink_metadata(parent).is_ok() {
            return Observation::Unverified;
        }
    }
    Observation::Unverified
}

fn missing(root: &Path, id: &Identity) -> Observation {
    if !id.volume.is_empty() {
        let volume = Path::new(&id.volume);
        match platform::device(volume) {
            Ok(device) if device != id.device => return Observation::Unverified,
            Err(e) => return Observation::Failed(volume.into(), e),
            _ => (),
        }
    }
    storage(root, Some(id))
}

fn current(root: &Path, known: Option<&Identity>, mode: Mode) -> io::Result<Observation> {
    let actual = platform::identity(root)?;
    if mode == Mode::Workspace && known.is_some_and(|id| *id != actual) {
        return Ok(Observation::Replaced(actual));
    }
    Ok(Observation::Present(readable(root)?, actual))
}

pub fn inspect(root: &Path, known: Option<Identity>, mode: Mode) -> io::Result<Observation> {
    let replacement = match current(root, known.as_ref(), mode) {
        Ok(Observation::Replaced(id)) => Some(id),
        Err(e) if disappeared(&e) => None,
        other => return other,
    };
    let Some(id) = known else {
        return Ok(match mode {
            Mode::Workspace => Observation::Unverified,
            Mode::Folder => storage(root, None),
        });
    };
    if mode == Mode::Workspace
        && let Some(path) = moved(root, &id)
    {
        return Ok(match readable(&path) {
            Ok(path) => Observation::Moved(path, id),
            Err(e) => Observation::Failed(path, e),
        });
    }
    Ok(match replacement {
        Some(other) => Observation::Replaced(other),
        None => missing(root, &id),
    })
}
