//! Quiet host demand survives independently of RPC traffic.
use crate::{
    http::{Exchange, hex, random},
    launch::Launch,
    peer::Peer,
    pump::Pump,
    wire::*,
};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant},
};

fn control(
    launch: &Launch,
    peer: &Peer,
    route: &str,
    args: Value,
    seconds: u64,
) -> Option<(u16, Value)> {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    Exchange {
        launch,
        peer,
        deadline,
    }
    .control(route, args)
}

fn readiness(launch: Arc<Launch>) {
    let deadline = Instant::now() + launch.timeout;
    let mut refused = 0;
    while launch.enabled() && Instant::now() < deadline {
        let Some(peer) = launch.peer() else { return };
        let left = deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64();
        let wait = left.min(55.);
        if let Some((status, v)) = control(
            &launch,
            &peer,
            ATTACH_ROUTE_READY,
            json!({"wait_sec":wait}),
            wait.ceil() as u64 + 3,
        ) {
            if status == 404
                || (status == 503
                    && (v["kind"] == LIFECYCLE_MAINTENANCE_KIND
                        || v["error"] == DRAIN_REFUSAL_ERROR))
            {
                return;
            }
            if status == 401 {
                refused += 1;
                if refused >= 5 {
                    return;
                }
            } else {
                refused = 0
            }
            let r = &v["readiness"];
            if status == 200 && r["phase"] == "ready" {
                return;
            }
            if status == 200 && r["phase"] == "failed" {
                let detail = r["detail"]
                    .as_str()
                    .or_else(|| r["failure_class"].as_str())
                    .unwrap_or("");
                let repair = r["repair"].as_str().unwrap_or("daecore doctor");
                eprintln!("daecore relay: Daecore is not ready ({detail}); run `{repair}`.");
                return;
            }
        }
        thread::sleep(Duration::from_millis(200));
    }
}

fn stopped(stop: &Receiver<()>, delay: Duration) -> bool {
    !matches!(stop.recv_timeout(delay), Err(RecvTimeoutError::Timeout))
}

fn renew(pump: &Pump, stop: &Receiver<()>, peer: &Peer, mut lease: Value) -> bool {
    let id = json!({"attachment_id":lease["attachment_id"]});
    let mut closing = false;
    loop {
        let interval = (lease["expires_in_sec"].as_f64().unwrap_or(90.) / 3.).clamp(1., 30.);
        if stopped(stop, Duration::from_secs_f64(interval)) {
            closing = true;
            break;
        }
        if !pump.launch.enabled() || pump.launch.peer().as_ref() != Some(peer) {
            break;
        }
        let Some((200, renewed)) = control(
            &pump.launch,
            peer,
            ATTACH_ROUTE_RENEW,
            id.clone(),
            ATTACH_CONTROL_TIMEOUT_SEC,
        ) else {
            break;
        };
        lease = renewed;
        pump.available()
    }
    if pump.launch.peer().as_ref() == Some(peer) {
        control(
            &pump.launch,
            peer,
            ATTACH_ROUTE_RELEASE,
            id,
            ATTACH_RELEASE_TIMEOUT_SEC,
        );
    }
    closing
}

fn hold(pump: Arc<Pump>, stop: Receiver<()>, key: [u8; 16]) {
    let launch = &pump.launch;
    // Private to this connection. Never reuse a challenge or the MCP episode.
    let acquire = json!({"kind":"conversation", "lease_key":hex(&key)});
    let mut delay = 0.5_f64;
    let mut first = None;
    let mut attempts = 0;
    while !stopped(&stop, Duration::ZERO) {
        if launch.enabled() {
            if let Some(peer) = launch.peer().filter(|p| p.running && p.token.is_some()) {
                let answer = control(
                    launch,
                    &peer,
                    ATTACH_ROUTE_ACQUIRE,
                    acquire.clone(),
                    ATTACH_CONTROL_TIMEOUT_SEC,
                );
                match answer {
                    Some((200, lease))
                        if lease["attachment_id"]
                            .as_str()
                            .is_some_and(|s| !s.is_empty()) =>
                    {
                        first = None;
                        attempts = 0;
                        delay = 0.5;
                        pump.available();
                        if renew(&pump, &stop, &peer, lease) {
                            return;
                        }
                        continue;
                    }
                    Some((503, v))
                        if v["capabilities"][UPDATE_WINDOW_CAPABILITY] == UPDATE_WINDOW_VERSION =>
                    {
                        pump.available()
                    }
                    _ => {}
                }
            }
            if !launch.explicit && !launch.budget.is_zero() && !launch.alive() && !launch.updating()
            {
                let left = launch
                    .budget
                    .saturating_sub(first.get_or_insert_with(Instant::now).elapsed());
                if !left.is_zero() && attempts < ATTACH_SPAWN_ATTEMPT_LIMIT {
                    if launch.start(left.min(launch.timeout)).is_some() {
                        attempts += 1;
                    }
                } else if attempts <= ATTACH_SPAWN_ATTEMPT_LIMIT {
                    eprintln!("Daecore did not start. Run daecore doctor.");
                    attempts += 1;
                }
            }
        }
        if stopped(&stop, Duration::from_secs_f64(delay)) {
            return;
        }
        delay = (delay * 2.).min(5.);
    }
}

pub fn serve(pump: Arc<Pump>) -> Option<()> {
    let key = random()?;
    let launch = pump.launch.clone();
    if launch.enabled() {
        let _ = thread::Builder::new().spawn(move || readiness(launch));
    }
    let (tx, rx) = mpsc::channel();
    let (done, wait) = mpsc::channel();
    let owner = pump.clone();
    // Without this worker a connection that opens while disabled would
    // advertise an empty tool list forever. Refuse it so the host can retry.
    thread::Builder::new()
        .spawn(move || {
            hold(owner, rx, key);
            let _ = done.send(());
        })
        .ok()?;
    pump.run();
    drop(tx);
    let _ = wait.recv_timeout(Duration::from_secs(
        ATTACH_CONTROL_TIMEOUT_SEC + ATTACH_RELEASE_TIMEOUT_SEC + 1,
    ));
    Some(())
}
