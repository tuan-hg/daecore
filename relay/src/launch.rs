//! The helper owns location, configuration, repair and process election. Only
//! Rust holds host stdio. No host frames, credentials or tickets enter argv.
use crate::{custody, http::hex, wire::*};
use aws_lc_rs::digest::{SHA256, digest};
use serde_json::Value;
use std::{
    env,
    io::{Read, Write},
    net::{TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, RwLock},
    thread,
    time::{Duration, Instant},
};

fn helper(op: &str, timeout: Duration) -> Option<Value> {
    let mut command = Command::new(PYTHON);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command
        .args([
            "-I",
            "-S",
            "-c",
            include_str!("../bootstrap.py"),
            BUNDLE,
            DIGEST,
            op,
            &timeout.as_secs_f64().to_string(),
            PACKED_DIGEST,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .ok()?;
    let packed = include_bytes!(concat!(env!("OUT_DIR"), "/launcher.bin"));
    let sent = child.stdin.take()?.write_all(packed);
    let result = child.wait_with_output().ok()?;
    if sent.is_err() || !result.status.success() {
        return None;
    }
    serde_json::from_slice(&result.stdout).ok()
}

pub struct Launch {
    plan: RwLock<Arc<Value>>,
    starting: Mutex<()>,
    pub explicit: bool,
    pub timeout: Duration,
    pub budget: Duration,
    pub workspace: Value,
    pub client: Option<String>,
}

#[derive(Clone, PartialEq)]
pub struct Peer {
    pub host: String,
    pub port: u16,
    pub route: String,
    pub pin: String,
    pub token: Option<String>,
    pub pid: Option<u64>,
    pub generation: Value,
    pub running: bool,
}

fn stamp(path: &Path) -> Option<Value> {
    match custody::pointer(path) {
        Ok(f) => {
            let mut b = vec![];
            f.take(65537).read_to_end(&mut b).ok()?;
            if b.len() > 65536 {
                return None;
            }
            Some(Value::String(hex(digest(&SHA256, &b).as_ref())))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(Value::Null),
        _ => None,
    }
}
fn address(p: &Value) -> Option<(&str, u16)> {
    Some((p["host"].as_str()?, p["port"].as_u64()?.try_into().ok()?))
}
fn present(path: &Path) -> bool {
    !matches!(path.try_exists(), Ok(false))
}

impl Launch {
    pub fn load() -> Option<Self> {
        let p = helper("plan", Duration::ZERO)?;
        let duration = |key: &str| Duration::try_from_secs_f64(p[key].as_f64()?.min(86400.)).ok();
        let updating = p["updating"] == true;
        let this = Self {
            explicit: p["explicit"].as_bool()?,
            timeout: duration("timeout")?,
            budget: duration("budget")?,
            workspace: p["workspace"].clone(),
            client: env::var("DAECORE_CLIENT_NAME")
                .ok()
                .map(|n| n.trim().to_owned())
                .filter(|n| !n.is_empty()),
            plan: RwLock::new(Arc::new(p)),
            starting: Mutex::new(()),
        };
        if !this.enabled() {
            eprintln!("{TURNED_OFF_NOTICE}.");
        } else if updating {
            eprintln!("Daecore is updating; some tools may be unavailable.");
        } else if this.explicit && !this.alive() {
            eprintln!("Nothing answers at the configured Daecore address.");
            return None;
        }
        Some(this)
    }

    fn current(&self) -> Option<Arc<Value>> {
        let plan = self.plan.read().ok()?.clone();
        if let Some(path) = plan["pointer"].as_str()
            && stamp(Path::new(path))? != plan["stamp"]
        {
            let new = Arc::new(helper("plan", Duration::ZERO)?);
            *self.plan.write().ok()? = new.clone();
            return Some(new);
        }
        Some(plan)
    }
    pub fn alive(&self) -> bool {
        let Some(p) = self.current() else {
            return false;
        };
        address(&p)
            .and_then(|a| a.to_socket_addrs().ok())
            .is_some_and(|mut list| {
                list.any(|a| TcpStream::connect_timeout(&a, Duration::from_millis(400)).is_ok())
            })
    }
    fn disabled(p: &Value) -> bool {
        let Some(home) = p["home"].as_str().map(Path::new) else {
            return true;
        };
        present(&home.join(SENTINEL_FILENAME))
            || present(&home.join(SET_ASIDE_MARKER_NAME))
            || p["project"].as_str().is_some_and(|s| present(Path::new(s)))
    }
    pub fn enabled(&self) -> bool {
        self.current().is_some_and(|p| !Self::disabled(&p))
    }
    pub fn updating(&self) -> bool {
        let Some(p) = self.current() else { return true };
        if p["home"]
            .as_str()
            .is_some_and(|s| !present(&Path::new(s).join(UPDATE_LOCK_NAME)))
        {
            return false;
        }
        // The persistent lock's existence alone does not establish ownership.
        helper("plan", Duration::ZERO).is_none_or(|p| p["updating"] != false)
    }
    pub fn peer(&self) -> Option<Peer> {
        let plan = self.current()?;
        let (host, port) = address(&plan)?;
        let home = PathBuf::from(plan["home"].as_str()?);
        let raw = custody::read(&home.join(PIDFILE_NAME), &plan)?;
        let fields: Value = serde_json::from_slice(&raw).ok()?;
        let norm = |h: &str| {
            h.trim()
                .trim_matches(['[', ']'])
                .trim_end_matches('.')
                .to_lowercase()
        };
        if fields["schema"] != PIDFILE_SCHEMA
            || norm(fields["host"].as_str()?) != norm(host)
            || fields["port"]
                .as_u64()
                .or_else(|| fields["port"].as_str()?.parse().ok())?
                != u64::from(port)
            || plan["tls"] != true
        {
            return None;
        }
        let pin = fields["tls_certificate"].as_str()?;
        if pin.is_empty() || pin.len() > 8192 {
            return None;
        }
        let state = fields["state"]
            .as_str()
            .filter(|v| !v.is_empty())
            .unwrap_or(PIDFILE_STATE_RUNNING);
        let pid = fields["pid"]
            .as_u64()
            .or_else(|| fields["pid"].as_str()?.parse().ok())
            .filter(|pid| *pid != 0);
        let running = state == PIDFILE_STATE_RUNNING;
        let token = fields["attach_token"]
            .as_str()
            .filter(|s| {
                s.is_ascii()
                    && !s.is_empty()
                    && pid.is_some()
                    && (running || state == PIDFILE_STATE_DRAINING)
            })
            .map(str::to_owned);
        if token.is_none() && !self.explicit {
            return None;
        }
        let generation = serde_json::json!([
            host,
            port,
            pid,
            fields["started_at"],
            fields["runtime_fingerprint"]
        ]);
        Some(Peer {
            host: host.into(),
            port,
            pin: pin.into(),
            token,
            pid,
            running,
            generation,
            route: plan["route"].as_str()?.into(),
        })
    }

    pub fn start(&self, budget: Duration) -> bool {
        if self.explicit || !self.enabled() || budget.is_zero() {
            return false;
        }
        let Ok(_guard) = self.starting.try_lock() else {
            return false;
        };
        helper("start", budget).is_some_and(|v| v == true)
    }
    pub fn cold(self: &Arc<Self>) {
        if self.explicit || !self.enabled() || self.peer().is_some() && self.alive() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let launch = self.clone();
        let _ = thread::Builder::new().spawn(move || {
            let _ = tx.send(launch.start(launch.timeout));
        });
        let _ = rx.recv_timeout(Duration::from_secs(HANDSHAKE_START_WAIT_SEC));
    }
    pub fn recover(&self, deadline: Instant, draining: bool, init: bool) -> bool {
        if !self.enabled() || self.updating() {
            return false;
        }
        if draining && !init {
            let end = deadline.min(Instant::now() + self.timeout.min(Duration::from_secs(30)));
            while Instant::now() < end && self.alive() {
                thread::sleep(Duration::from_millis(200))
            }
        }
        self.alive()
            || (!init
                && self.start(
                    self.timeout
                        .min(deadline.saturating_duration_since(Instant::now())),
                ))
    }
}

#[cfg(unix)]
pub fn watch_parent() {
    let parent = unsafe { libc::getppid() };
    let _ = thread::Builder::new().spawn(move || {
        loop {
            thread::sleep(Duration::from_secs(5));
            if unsafe { libc::getppid() } != parent {
                std::process::exit(0)
            }
        }
    });
}

#[cfg(windows)]
pub fn watch_parent() {
    use windows_sys::Win32::{
        Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
        System::{
            Diagnostics::ToolHelp::*,
            Threading::{INFINITE, OpenProcess, WaitForSingleObject},
        },
    };
    // SAFETY: the snapshot is closed after enumeration. A SYNCHRONIZE handle
    // keeps the parent identity pinned even if Windows recycles its PID.
    let parent = unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut e = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut ok = Process32FirstW(snapshot, &mut e);
        while ok != 0 && e.th32ProcessID != std::process::id() {
            ok = Process32NextW(snapshot, &mut e)
        }
        CloseHandle(snapshot);
        if ok == 0 {
            return;
        }
        OpenProcess(0x00100000, 0, e.th32ParentProcessID)
    };
    if parent.is_null() {
        return;
    }
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    let process = unsafe { OwnedHandle::from_raw_handle(parent) };
    let _ = thread::Builder::new().spawn(move || {
        if unsafe { WaitForSingleObject(process.as_raw_handle(), INFINITE) } == 0 {
            std::process::exit(0)
        }
    });
}
