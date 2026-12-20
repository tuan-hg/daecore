//! Observe one directory at a time while the parent holds the input pipe open.

mod observe;
#[cfg(unix)]
#[path = "unix.rs"]
mod platform;
#[cfg(windows)]
#[path = "windows.rs"]
mod platform;
mod wire;

use std::{io, process, sync::mpsc, thread};

fn main() -> io::Result<()> {
    if std::env::args_os().len() != 1 {
        process::exit(2);
    }
    let (send, receive) = mpsc::sync_channel::<wire::Request>(1);
    thread::spawn(move || {
        for request in receive {
            if wire::reply(request).is_err() {
                process::exit(1);
            }
        }
    });
    wire::write(b"DCF1\tready")?;
    // EOF must end the process even if a drive has hung the filesystem thread.
    let mut input = io::stdin().lock();
    while let Some(frame) = wire::read(&mut input)? {
        let request = wire::parse(&frame).ok_or(io::ErrorKind::InvalidData)?;
        send.try_send(request)
            .map_err(|_| io::ErrorKind::InvalidData)?;
    }
    Ok(())
}
