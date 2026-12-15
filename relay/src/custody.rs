//! Keep the path anchored until the complete private record has been read.
//! The Python source of the policy is relay_support/custody.py.
use serde_json::Value;
use std::{fs::File, io::Read, path::Path};

// Installation files have content pins, unlike live service records. Share
// the no-link directory walk, but permit system Python on Unix. Keep all
// handles until the child has finished with the files.
pub fn installation_file(path: &Path) -> Option<(Vec<File>, File)> {
    if !path.is_absolute() {
        return None;
    }
    platform::installation_file(path, false)
}

// The old host command is a second name for the managed Python on Unix
// and for some signed Windows builds. No other installation file can use it.
pub fn interpreter_file(path: &Path, root: Option<&Path>) -> Option<(Vec<File>, File)> {
    if !path.is_absolute() {
        return None;
    }
    let paired = root.is_some_and(|root| private_interpreter(path, root) == Some(true));
    platform::installation_file(path, paired)
}

fn private_interpreter(path: &Path, root: &Path) -> Option<bool> {
    if !root.ends_with("relay/native") {
        return None;
    }
    let private = root.parent()?.parent()?.join("python");
    let folder = if cfg!(windows) {
        path.parent()?
    } else {
        let bin = path.parent()?;
        if bin.file_name()? != "bin" || !path.file_name()?.to_str()?.starts_with("python") {
            return None;
        }
        bin.parent()?
    };
    let version = folder.file_name()?.to_str()?.strip_prefix("cpython-")?;
    let (number, platform) = version.split_once('-')?;
    Some(
        folder.parent()? == private
            && number.split('.').count() == 3
            && platform.split('-').count() == 3,
    )
}

// The managed manifest introduces the interpreter and its digest, so it
// cannot rely on the owner reported by that interpreter for admission.
pub fn managed_file(path: &Path) -> Option<(Vec<File>, File)> {
    let (held, file) = installation_file(path)?;
    #[cfg(windows)]
    platform::require_owned(&held, &file)?;
    Some((held, file))
}

// The location record can be absent. An alias or unreadable record must
// never mean "keep using the last home".
pub fn pointer(path: &Path) -> std::io::Result<File> {
    let mut options = File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || !platform::single(&file, &meta) || meta.len() > 65536 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

pub fn read(path: &Path, plan: &Value) -> Option<Vec<u8>> {
    if !path.is_absolute() {
        return None;
    }
    let (_held, mut file) = platform::open(path, plan)?;
    let before = file.metadata().ok()?;
    if !before.is_file() || before.len() > 128 * 1024 || !platform::single(&file, &before) {
        return None;
    }
    let mut bytes = vec![0; before.len() as usize];
    file.read_exact(&mut bytes).ok()?;
    let after = file.metadata().ok()?;
    (after.len() == before.len()
        && before.modified().ok()? == after.modified().ok()?
        && platform::single(&file, &after))
    .then_some(bytes)
}

#[cfg(unix)]
mod platform {
    use super::*;
    use std::{
        ffi::CString,
        os::unix::{
            ffi::OsStrExt,
            fs::MetadataExt,
            io::{AsRawFd, FromRawFd},
        },
    };

    pub fn single(_: &File, m: &std::fs::Metadata) -> bool {
        m.nlink() == 1 && m.uid() == unsafe { libc::getuid() } && m.mode() & 0o022 == 0
    }

    fn anchored(path: &Path, system_allowed: bool) -> Option<(Vec<File>, File)> {
        let uid = unsafe { libc::getuid() };
        let mut held = vec![File::open("/").ok()?];
        for part in path.parent()?.components().skip(1) {
            let parent = held.last()?;
            let m = parent.metadata().ok()?;
            if (m.uid() != 0 && m.uid() != uid) || (m.mode() & 0o022 != 0 && m.mode() & 0o1000 == 0)
            {
                return None;
            }
            if !matches!(part, std::path::Component::Normal(_)) {
                return None;
            }
            held.push(child(parent, part.as_os_str(), libc::O_DIRECTORY)?)
        }
        let parent = held.last()?;
        let m = parent.metadata().ok()?;
        if (m.uid() != uid && !(system_allowed && m.uid() == 0)) || m.mode() & 0o022 != 0 {
            return None;
        }
        let file = child(parent, path.file_name()?, libc::O_NONBLOCK)?;
        Some((held, file))
    }
    pub fn open(path: &Path, _: &Value) -> Option<(Vec<File>, File)> {
        anchored(path, false)
    }
    pub fn installation_file(path: &Path, paired: bool) -> Option<(Vec<File>, File)> {
        let (held, file) = anchored(path, true)?;
        let m = file.metadata().ok()?;
        if !m.is_file()
            || m.mode() & 0o022 != 0
            || (m.uid() != 0 && m.uid() != unsafe { libc::getuid() })
        {
            return None;
        }
        if m.nlink() != 1 {
            if !paired || m.nlink() != 2 || m.uid() != unsafe { libc::getuid() } {
                return None;
            }
            let alias = child(held.last()?, "daecore-relay".as_ref(), libc::O_NONBLOCK)?;
            let other = alias.metadata().ok()?;
            if other.nlink() != 2 || (m.dev(), m.ino()) != (other.dev(), other.ino()) {
                return None;
            }
        }
        Some((held, file))
    }
    fn child(parent: &File, name: &std::ffi::OsStr, flags: i32) -> Option<File> {
        let name = CString::new(name.as_bytes()).ok()?;
        // SAFETY: the parent and NUL-terminated name outlive openat. Transfer the new fd once.
        let fd = unsafe {
            libc::openat(
                parent.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | flags,
            )
        };
        (fd >= 0).then(|| unsafe { File::from_raw_fd(fd) })
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::{
        ffi::c_void,
        os::windows::{
            fs::{MetadataExt, OpenOptionsExt},
            io::AsRawHandle,
        },
        ptr::null_mut,
    };
    use windows_sys::Win32::{
        Foundation::LocalFree,
        Security::{
            ACL,
            Authorization::{GetSecurityInfo, SE_FILE_OBJECT},
            GetAce,
        },
        Storage::FileSystem::{
            BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
            FILE_FLAG_OPEN_REPARSE_POINT, GetFileInformationByHandle,
        },
    };

    fn link_count(file: &File) -> Option<u32> {
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // SAFETY: info is writable and the file owns this handle.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        (ok != 0).then_some(info.nNumberOfLinks)
    }
    pub fn single(file: &File, m: &std::fs::Metadata) -> bool {
        link_count(file) == Some(1) && m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
    }
    pub fn require_owned(held: &[File], file: &File) -> Option<()> {
        use std::os::windows::io::{FromRawHandle, OwnedHandle};
        use windows_sys::Win32::{
            Security::{GetLengthSid, GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser},
            System::Threading::{GetCurrentProcess, OpenProcessToken},
        };
        let mut raw = null_mut();
        // SAFETY: the token is closed exactly once. Aligned storage contains
        // TOKEN_USER and the SID it references until we copy it to a string.
        let user = unsafe {
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw) == 0 {
                return None;
            }
            let token = OwnedHandle::from_raw_handle(raw);
            let mut data = [0usize; 32];
            let mut len = 0;
            if GetTokenInformation(
                token.as_raw_handle(),
                TokenUser,
                data.as_mut_ptr().cast(),
                size_of_val(&data) as u32,
                &mut len,
            ) == 0
            {
                return None;
            }
            let id = (*data.as_ptr().cast::<TOKEN_USER>()).User.Sid;
            sid(std::slice::from_raw_parts(
                id.cast(),
                GetLengthSid(id) as usize,
            ))?
        };
        for entry in [held.last()?, file] {
            let (owner, grants) = security(entry)?;
            trusted(&owner, &grants, &user)?;
        }
        Some(())
    }
    fn directories(path: &Path) -> Option<Vec<File>> {
        let home = path.parent()?;
        let mut held = vec![];
        for directory in home.ancestors().collect::<Vec<_>>().into_iter().rev() {
            let access = 0x20 | if directory == home { 0x20000 } else { 0 };
            let file = File::options()
                .read(true)
                .access_mode(access)
                .share_mode(3)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
                .open(directory)
                .ok()?;
            let info = directory.symlink_metadata().ok()?;
            if !info.is_dir() || info.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return None;
            }
            held.push(file);
        }
        Some(held)
    }
    fn file_identity(file: &File) -> Option<(u64, [u8; 16])> {
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
        };
        let mut info = FILE_ID_INFO::default();
        // SAFETY: the output size and type match FileIdInfo and the handle stays open.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(),
                FileIdInfo,
                (&raw mut info).cast(),
                size_of::<FILE_ID_INFO>() as u32,
            )
        };
        (ok != 0).then_some((info.VolumeSerialNumber, info.FileId.Identifier))
    }
    fn regular(path: &Path) -> Option<File> {
        let file = File::options()
            .read(true)
            .share_mode(1)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .ok()?;
        let m = file.metadata().ok()?;
        (m.is_file() && m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0).then_some(file)
    }
    pub fn installation_file(path: &Path, paired: bool) -> Option<(Vec<File>, File)> {
        let mut held = directories(path)?;
        let file = regular(path)?;
        match link_count(&file)? {
            1 => (),
            2 if paired => {
                let alias = regular(&path.with_file_name("daecore-relay.exe"))?;
                if link_count(&alias)? != 2 || file_identity(&alias)? != file_identity(&file)? {
                    return None;
                }
                held.push(alias);
            }
            _ => return None,
        }
        Some((held, file))
    }
    pub fn open(path: &Path, plan: &Value) -> Option<(Vec<File>, File)> {
        let held = directories(path)?;
        let (owner, grants) = security(held.last()?)?;
        let user = plan["owner"].as_str()?;
        let publisher = if owner == user {
            user
        } else {
            plan["profile"].as_str()?
        };
        trusted(&owner, &grants, publisher)?;
        let file = File::options()
            .read(true)
            .access_mode(0x80020000)
            .share_mode(1)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .ok()?;
        let (owner, grants) = security(&file)?;
        trusted(&owner, &grants, publisher)?;
        Some((held, file))
    }
    fn trusted(owner: &str, grants: &[String], publisher: &str) -> Option<()> {
        let owners = [publisher, "S-1-5-18", "S-1-5-32-544"];
        (owners.contains(&owner)
            && grants.iter().all(|sid| {
                owners.contains(&sid.as_str()) || matches!(sid.as_str(), "S-1-3-0" | "S-1-3-4")
            }))
        .then_some(())
    }

    struct Descriptor(*mut c_void);
    impl Drop for Descriptor {
        fn drop(&mut self) {
            unsafe {
                LocalFree(self.0);
            }
        }
    }

    fn security(file: &File) -> Option<(String, Vec<String>)> {
        let (mut owner, mut acl, mut sd) = (null_mut(), null_mut::<ACL>(), null_mut());
        // SAFETY: GetSecurityInfo returns an OS-owned, self-relative security
        // descriptor. Keep its allocation until all borrowed SIDs are copied.
        unsafe {
            if GetSecurityInfo(
                file.as_raw_handle(),
                SE_FILE_OBJECT,
                5,
                &mut owner,
                null_mut(),
                &mut acl,
                null_mut(),
                &mut sd,
            ) != 0
            {
                return None;
            }
            let _descriptor = Descriptor(sd);
            if owner.is_null() || acl.is_null() {
                return None;
            }
            let len = windows_sys::Win32::Security::GetLengthSid(owner) as usize;
            let owner = sid(std::slice::from_raw_parts(owner.cast::<u8>(), len))?;
            let mut grants = vec![];
            for i in 0..(*acl).AceCount {
                let mut ace = null_mut();
                if GetAce(acl, i.into(), &mut ace) == 0 || ace.is_null() {
                    return None;
                }
                let header = std::ptr::read_unaligned(
                    ace.cast::<windows_sys::Win32::Security::ACE_HEADER>(),
                );
                if header.AceFlags & 8 != 0 || matches!(header.AceType, 1 | 6 | 10 | 12) {
                    continue;
                }
                let data = std::slice::from_raw_parts(ace.cast::<u8>(), header.AceSize.into());
                if let Some(writer) = write_grant(header.AceType, data)? {
                    grants.push(writer);
                }
            }
            Some((owner, grants))
        }
    }
    fn write_grant(kind: u8, data: &[u8]) -> Option<Option<String>> {
        let offset = match kind {
            0 | 9 => 8,
            5 | 11 => 12 + 16 * (data.get(8)? & 3).count_ones() as usize,
            _ => return None,
        };
        let mask = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?);
        if mask & (0x40000000 | 0x10000000 | 0xD0046) == 0 {
            return Some(None);
        }
        Some(Some(sid(data.get(offset..)?)?))
    }
    fn sid(data: &[u8]) -> Option<String> {
        if *data.first()? != 1 {
            return None;
        }
        let mut authority = 0u64;
        for byte in data.get(2..8)? {
            authority = (authority << 8) | u64::from(*byte);
        }
        let mut text = format!("S-1-{authority}");
        for chunk in data
            .get(8..8 + 4 * usize::from(data[1]))?
            .as_chunks::<4>()
            .0
        {
            text.push_str(&format!("-{}", u32::from_le_bytes(*chunk)));
        }
        Some(text)
    }
}
