//! The helper owns location, configuration, repair and process election. Only
//! Rust holds host stdio. No host frames, credentials or tickets enter argv.
use crate::{
    custody,
    http::hex,
    installation::Installation,
    peer::{Peer, address},
    wire::*,
};
use aws_lc_rs::digest::{SHA256, digest};
use serde_json::Value;
use std::{
    env,
    io::Read,
    net::{TcpStream, ToSocketAddrs},
    path::Path,
    sync::{Arc, Mutex, RwLock},
    thread,
    time::{Duration, Instant},
};

pub struct Launch {
    installation: Installation,
    plan: RwLock<Arc<Value>>,
    starting: Mutex<()>,
    pub explicit: bool,
    pub console: bool,
    pub timeout: Duration,
    pub budget: Duration,
    pub workspace: Value,
    pub client: Option<String>,
    /// Set for a program. It asks for its tools once and ignores the notice that tells an agent app they are there.
    pub program: bool,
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
fn present(path: &Path) -> bool {
    !matches!(path.try_exists(), Ok(false))
}

impl Launch {
    pub fn load() -> Option<Self> {
        let Some((installation, p)) = Installation::from_host() else {
            eprintln!("Daecore could not verify the relay installation. Run daecore doctor.");
            return None;
        };
        let duration = |key: &str| Duration::try_from_secs_f64(p[key].as_f64()?.min(86400.)).ok();
        let updating = p["updating"] == true;
        let console = installation.console.is_some();
        let timeout = duration("timeout")?;
        let this = Self {
            installation,
            console,
            explicit: p["explicit"].as_bool()?,
            timeout: if console {
                timeout.min(Duration::from_secs(300))
            } else {
                timeout
            },
            budget: duration("budget")?,
            workspace: p["workspace"].clone(),
            client: env::var("DAECORE_CLIENT_NAME")
                .ok()
                .map(|n| n.trim().to_owned())
                .filter(|n| !n.is_empty()),
            // A value the service would refuse still means a program, which then hears that nothing started.
            program: env::var("DAECORE_PROGRAM")
                .is_ok_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false")),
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
            let new = Arc::new(self.installation.plan()?);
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
        self.installation
            .plan()
            .is_none_or(|p| p["updating"] != false)
    }
    pub fn peer(&self) -> Option<Peer> {
        Peer::published(&*self.current()?, self.explicit)
    }

    fn may_start(&self) -> bool {
        !self.explicit && self.enabled()
    }

    // None means another sender owns startup or no start was allowed.
    // A quiet connection must not spend its three retries waiting for a peer.
    pub fn start(&self, budget: Duration) -> Option<bool> {
        if !self.may_start() || budget.is_zero() {
            return None;
        }
        let _guard = self.starting.try_lock().ok()?;
        Some(self.installation.start(budget))
    }
    fn serves(&self) -> bool {
        self.peer().is_some() && self.alive()
    }
    pub fn cold(self: &Arc<Self>) {
        if self.console || !self.may_start() || self.serves() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let launch = self.clone();
        let _ = thread::Builder::new().spawn(move || {
            let _ = tx.send(launch.start(launch.timeout));
        });
        let _ = rx.recv_timeout(Duration::from_secs(HANDSHAKE_START_WAIT_SEC));
    }
    pub fn recover(&self, deadline: Instant, draining: bool, wait: bool) -> bool {
        if !self.enabled() || self.updating() {
            return false;
        }
        if !wait {
            return self.alive();
        }
        if draining {
            self.wait_until_drained(deadline)
        }
        let end = self.patience(deadline);
        while self.other_start_ended(end) {
            if self.alive() {
                return true;
            }
            let left = end.saturating_duration_since(Instant::now());
            if let Some(started) = self.start(left) {
                return started;
            }
            if left.is_zero() || !self.may_start() {
                return false;
            }
        }
        false
    }

    /// When a request that arrives now stops waiting for a service.
    pub fn patience(&self, deadline: Instant) -> Instant {
        deadline.min(Instant::now() + self.timeout)
    }

    /// Pause while an update runs. Its old service first refuses every request, and then none answers for a while.
    pub fn sits_out_update(&self, end: Instant) -> bool {
        if Instant::now() >= end || !self.enabled() || !self.updating() {
            return false;
        }
        thread::sleep(Duration::from_secs(1));
        true
    }

    fn wait_until_drained(&self, deadline: Instant) {
        let end = deadline.min(Instant::now() + self.timeout.min(Duration::from_secs(30)));
        while Instant::now() < end && self.alive() {
            thread::sleep(Duration::from_millis(200))
        }
    }

    // This connection's lease keeper may already be starting the service.
    // A call waits for that start: failing beside it would tell the host to
    // retry a service that is seconds away. The start ends once the service
    // has proved itself, which a port that merely listens has not.
    fn other_start_ended(&self, end: Instant) -> bool {
        while self.starting.try_lock().is_err() {
            if Instant::now() >= end {
                return false;
            }
            thread::sleep(Duration::from_millis(100));
        }
        true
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

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;
    use std::{net::TcpListener, sync::MutexGuard};

    fn plan(port: u16) -> Arc<Value> {
        let home = env::temp_dir().join("daecore-relay-no-such-home");
        Arc::new(json!({"home": home, "host": "127.0.0.1", "port": port}))
    }

    // Nothing answers on port 0, and the missing helper makes every start fail.
    pub fn stopped_service() -> Launch {
        Launch {
            installation: Installation::missing(),
            plan: RwLock::new(plan(0)),
            starting: Mutex::new(()),
            explicit: false,
            console: false,
            timeout: Duration::from_secs(60),
            budget: Duration::from_secs(60),
            workspace: Value::Null,
            client: None,
            program: false,
        }
    }

    /// Hold the start this connection's lease keeper would be running.
    pub fn starting(launch: &Launch) -> MutexGuard<'_, ()> {
        launch.starting.lock().unwrap()
    }

    pub fn soon() -> Instant {
        Instant::now() + Duration::from_secs(30)
    }

    fn recover_beside_a_start(finish: impl FnOnce(&Launch) + Send) -> (bool, Duration) {
        let launch = stopped_service();
        let began = Instant::now();
        let held = starting(&launch);
        let recovered = thread::scope(|scope| {
            let call = scope.spawn(|| launch.recover(soon(), false, true));
            thread::sleep(Duration::from_millis(500));
            finish(&launch);
            drop(held);
            call.join().unwrap()
        });
        (recovered, began.elapsed())
    }

    #[test]
    fn a_call_waits_for_a_start_that_is_already_running() {
        let service = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = service.local_addr().unwrap().port();
        let (recovered, _) = recover_beside_a_start(|launch| {
            *launch.plan.write().unwrap() = plan(port);
        });
        assert!(recovered);
    }

    #[test]
    fn a_listening_port_is_no_answer_while_the_start_still_runs() {
        let service = TcpListener::bind("127.0.0.1:0").unwrap();
        let launch = stopped_service();
        *launch.plan.write().unwrap() = plan(service.local_addr().unwrap().port());
        let held = starting(&launch);
        thread::scope(|scope| {
            let call = scope.spawn(|| launch.recover(soon(), false, true));
            thread::sleep(Duration::from_millis(500));
            assert!(!call.is_finished());
            drop(held);
            assert!(call.join().unwrap());
        });
    }

    #[test]
    fn a_call_stops_waiting_when_the_other_start_fails() {
        let (recovered, took) = recover_beside_a_start(|_| {});
        assert!(!recovered);
        assert!(took < Duration::from_secs(20), "{took:?}");
    }

    #[test]
    fn waiting_for_an_update_ends_with_the_requests_time() {
        let home = env::temp_dir().join(format!("daecore-relay-updating-{}", std::process::id()));
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join(UPDATE_LOCK_NAME), "").unwrap();
        let launch = stopped_service();
        *launch.plan.write().unwrap() = Arc::new(json!({"home": home}));
        let (pauses, ends) = (
            launch.sits_out_update(soon()),
            !launch.sits_out_update(Instant::now()),
        );
        std::fs::remove_dir_all(&home).unwrap();
        assert!(pauses && ends);
        assert!(launch.patience(soon()) <= soon());
        assert!(launch.patience(Instant::now()) <= Instant::now());
    }

    #[test]
    fn a_request_the_relay_can_answer_never_waits_for_a_start() {
        let launch = stopped_service();
        let _held = starting(&launch);
        assert!(!launch.recover(soon(), false, false));
    }
}
