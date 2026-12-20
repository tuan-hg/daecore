//! Resolve Windows directory handles without blocking renames or narrowing file IDs.

use crate::observe::Identity;
use std::{
    ffi::OsString,
    fs::{File, OpenOptions},
    io,
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{MetadataExt, OpenOptionsExt},
        io::{AsRawHandle, FromRawHandle},
    },
    path::{Path, PathBuf},
    ptr::null,
};
use windows_sys::Win32::{
    Foundation::INVALID_HANDLE_VALUE,
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, ExtendedFileIdType, FILE_FLAG_BACKUP_SEMANTICS, FILE_ID_128,
        FILE_ID_DESCRIPTOR, FILE_ID_DESCRIPTOR_0, FILE_ID_INFO, FILE_READ_ATTRIBUTES,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, FileIdInfo, FileIdType,
        GetFileInformationByHandle, GetFileInformationByHandleEx, GetFinalPathNameByHandleW,
        OpenFileById,
    },
};

const SHARE: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

pub fn decode(raw: &[u8]) -> Option<PathBuf> {
    if !raw.len().is_multiple_of(2) {
        return None;
    }
    let wide: Vec<_> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    (!wide.contains(&0)).then(|| PathBuf::from(OsString::from_wide(&wide)))
}

pub fn encode(path: &Path) -> Vec<u8> {
    path.as_os_str()
        .encode_wide()
        .flat_map(u16::to_le_bytes)
        .collect()
}

fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(SHARE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

fn numbers(handle: &File) -> io::Result<(u64, u128)> {
    let mut info = FILE_ID_INFO::default();
    let ok = unsafe {
        GetFileInformationByHandleEx(
            handle.as_raw_handle(),
            FileIdInfo,
            (&mut info as *mut FILE_ID_INFO).cast(),
            size_of::<FILE_ID_INFO>() as u32,
        )
    };
    let file = u128::from_le_bytes(info.FileId.Identifier);
    if ok != 0 && file != 0 {
        return Ok((info.VolumeSerialNumber, file));
    }
    // CPython falls back to the handle index when FileIdInfo is unavailable or zero.
    let mut basic = BY_HANDLE_FILE_INFORMATION::default();
    if unsafe { GetFileInformationByHandle(handle.as_raw_handle(), &mut basic) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let device = if ok == 0 {
        basic.dwVolumeSerialNumber.into()
    } else {
        info.VolumeSerialNumber
    };
    let index = (u128::from(basic.nFileIndexHigh) << 32) | u128::from(basic.nFileIndexLow);
    Ok((device, index))
}

pub fn device(path: &Path) -> io::Result<u64> {
    Ok(numbers(&open(path)?)?.0)
}

fn final_name(handle: &File, guid: bool) -> io::Result<Vec<u16>> {
    let mut buf = vec![0; 32768];
    let count = unsafe {
        GetFinalPathNameByHandleW(
            handle.as_raw_handle(),
            buf.as_mut_ptr(),
            buf.len() as u32,
            guid.into(),
        )
    } as usize;
    if count == 0 {
        return Err(io::Error::last_os_error());
    }
    if count >= buf.len() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    buf.truncate(count);
    Ok(buf)
}

fn volume(handle: &File) -> io::Result<String> {
    let name = match final_name(handle, true) {
        Ok(name) => name,
        Err(e) if matches!(e.raw_os_error(), Some(1 | 3 | 50 | 87)) => final_name(handle, false)?,
        Err(e) => return Err(e),
    };
    if !name.starts_with(&wide(r"\\?\Volume{")) {
        return Ok(String::new());
    }
    let end = name
        .iter()
        .position(|&unit| unit == b'}' as u16)
        .ok_or(io::ErrorKind::InvalidData)?;
    let prefix = name.get(..end + 2).ok_or(io::ErrorKind::InvalidData)?;
    String::from_utf16(prefix).map_err(|_| io::ErrorKind::InvalidData.into())
}

pub fn identity(path: &Path) -> io::Result<Identity> {
    let handle = open(path)?;
    let info = handle.metadata()?;
    if !info.is_dir() {
        return Err(io::ErrorKind::NotADirectory.into());
    }
    let (device, file) = numbers(&handle)?;
    let birth = info
        .creation_time()
        .checked_sub(116_444_736_000_000_000)
        .and_then(|ticks| ticks.checked_mul(100))
        .ok_or(io::ErrorKind::InvalidData)?;
    Ok(Identity {
        device,
        file,
        birth,
        volume: volume(&handle)?,
    })
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

fn spelling(name: &[u16], extended: bool) -> PathBuf {
    let prefix = wide(r"\\?\");
    if extended || !name.starts_with(&prefix) {
        return OsString::from_wide(name).into();
    }
    if let Some(rest) = name.strip_prefix(wide(r"\\?\UNC\").as_slice()) {
        return OsString::from_wide(&[wide(r"\\"), rest.to_vec()].concat()).into();
    }
    OsString::from_wide(&name[prefix.len()..]).into()
}

pub fn resolve(path: &Path) -> io::Result<PathBuf> {
    let extended = path
        .as_os_str()
        .encode_wide()
        .take(4)
        .eq(r"\\?\".encode_utf16());
    Ok(spelling(&final_name(&open(path)?, false)?, extended))
}

pub fn traversable(path: &Path) -> io::Result<()> {
    // On Windows the directory listing is the access check.
    std::fs::metadata(path).map(|_| ())
}

pub fn by_id(id: &Identity) -> Option<PathBuf> {
    if id.volume.is_empty() {
        return None;
    }
    let volume = open(Path::new(&id.volume)).ok()?;
    let descriptor = FILE_ID_DESCRIPTOR {
        dwSize: size_of::<FILE_ID_DESCRIPTOR>() as u32,
        Type: if id.file <= u64::MAX.into() {
            FileIdType
        } else {
            ExtendedFileIdType
        },
        Anonymous: FILE_ID_DESCRIPTOR_0 {
            ExtendedFileId: FILE_ID_128 {
                Identifier: id.file.to_le_bytes(),
            },
        },
    };
    let raw = unsafe {
        OpenFileById(
            volume.as_raw_handle(),
            &descriptor,
            FILE_READ_ATTRIBUTES,
            SHARE,
            null(),
            FILE_FLAG_BACKUP_SEMANTICS,
        )
    };
    if raw == INVALID_HANDLE_VALUE {
        return None;
    }
    let handle = unsafe { File::from_raw_handle(raw) };
    Some(spelling(&final_name(&handle, false).ok()?, false))
}
