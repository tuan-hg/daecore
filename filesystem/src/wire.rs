//! Length-prefixed frames carry ASCII fields followed by native path bytes.

use crate::{
    observe::{self, Identity, Mode, Observation},
    platform,
};
use std::{
    io::{self, Read, Write},
    path::PathBuf,
};

const LIMIT: usize = 66_560;

pub struct Request {
    key: String,
    mode: Mode,
    identity: Option<Identity>,
    root: PathBuf,
}

pub fn read(input: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut length = [0; 4];
    if input.read(&mut length[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut length[1..])?;
    let size = u32::from_le_bytes(length) as usize;
    if !(1..=LIMIT).contains(&size) {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut data = vec![0; size];
    input.read_exact(&mut data)?;
    Ok(Some(data))
}

pub fn write(data: &[u8]) -> io::Result<()> {
    if data.len() > LIMIT {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut output = io::stdout().lock();
    output.write_all(&(data.len() as u32).to_le_bytes())?;
    output.write_all(data)?;
    output.flush()
}

fn valid_volume(volume: &str) -> bool {
    if volume.is_empty() {
        return true;
    }
    let Some(guid) = volume
        .strip_prefix(r"\\?\Volume{")
        .and_then(|rest| rest.strip_suffix(r"}\"))
    else {
        return false;
    };
    guid.len() == 36
        && guid.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

fn identity(text: &str) -> Option<Identity> {
    let mut parts = text.split(',');
    let device = parts.next()?.parse().ok()?;
    let file = parts.next()?.parse().ok()?;
    let birth = parts.next()?.parse().ok()?;
    let volume = parts.next()?;
    if !valid_volume(volume) || parts.next().is_some() {
        return None;
    }
    Some(Identity {
        device,
        file,
        birth,
        volume: volume.to_owned(),
    })
}

pub fn parse(data: &[u8]) -> Option<Request> {
    let mut parts = data.splitn(5, |&byte| byte == b'\t');
    if parts.next()? != b"DCF1" {
        return None;
    }
    let nonce = std::str::from_utf8(parts.next()?).ok()?;
    if nonce.len() != 32 || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let tag = std::str::from_utf8(parts.next()?).ok()?;
    let mode = match tag {
        "workspace" => Mode::Workspace,
        "folder" => Mode::Folder,
        _ => return None,
    };
    let token = std::str::from_utf8(parts.next()?).ok()?;
    let prior = if token.is_empty() {
        None
    } else {
        Some(identity(token)?)
    };
    let root = platform::decode(parts.next()?)?;
    if !root.is_absolute() {
        return None;
    }
    Some(Request {
        key: format!("DCF1\t{nonce}\t{tag}"),
        mode,
        identity: prior,
        root,
    })
}

fn token(id: Identity) -> String {
    format!("{},{},{},{}", id.device, id.file, id.birth, id.volume)
}

pub fn reply(request: Request) -> io::Result<()> {
    let result = observe::inspect(&request.root, request.identity, request.mode);
    let (state, value, path) = match result {
        Ok(Observation::Present(path, id)) => ("present", token(id), platform::encode(&path)),
        Ok(Observation::Moved(path, id)) => ("moved", token(id), platform::encode(&path)),
        Ok(Observation::Failed(path, error)) => (
            "error",
            error.raw_os_error().unwrap_or(0).to_string(),
            platform::encode(&path),
        ),
        Ok(Observation::Replaced(id)) => ("replaced", token(id), vec![]),
        Ok(Observation::Missing) => ("missing", String::new(), vec![]),
        Ok(Observation::Unverified) => ("unverified", String::new(), vec![]),
        Err(error) => (
            "error",
            error.raw_os_error().unwrap_or(0).to_string(),
            vec![],
        ),
    };
    let mut frame = format!("{}\t{state}\t{value}\t", request.key).into_bytes();
    frame.extend(path);
    write(&frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_width_file_id_is_exact() {
        let value = format!("11,{},22,", u128::MAX);
        assert_eq!(token(identity(&value).unwrap()), value);
        assert!(identity("1,2,3,other").is_none());
    }

    #[test]
    fn path_bytes_do_not_delimit_fields() {
        let path = std::env::current_dir().unwrap().join("a\tb\nc");
        let mut frame = b"DCF1\t0123456789abcdef0123456789abcdef\tfolder\t\t".to_vec();
        frame.extend(platform::encode(&path));
        let request = parse(&frame).unwrap();
        assert_eq!(request.root, path);
        assert!(request.mode == Mode::Folder);
        frame[3] = b'2';
        assert!(parse(&frame).is_none());
    }

    #[test]
    fn reject_incomplete_and_oversized_input() {
        for bytes in [&[1, 0, 0][..], &[1, 0, 0, 0], &[255; 4], &[0; 4]] {
            assert!(read(&mut &bytes[..]).is_err());
        }
        assert!(parse(b"DCF0\tinvalid").is_none());
    }
}
