// MCP inherits pipes from the host. A console subsystem also starts a
// separate conhost.exe on Windows, even with CREATE_NO_WINDOW.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod wire {
    include!(concat!(env!("OUT_DIR"), "/wire.rs"));
}
mod custody;
mod http;
mod installation;
mod launch;
mod managed;
mod peer;
mod tls;

mod lifetime;
mod protocol;
mod pump;
use std::{process::ExitCode, sync::Arc};

fn main() -> ExitCode {
    launch::watch_parent();
    let Some(launch) = launch::Launch::load().map(Arc::new) else {
        return ExitCode::from(2);
    };
    launch.cold();
    let Some(pump) = pump::Pump::new(launch) else {
        return ExitCode::from(2);
    };
    if lifetime::serve(pump).is_none() {
        eprintln!("Daecore could not attach this session. Reconnect the MCP server.");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}
