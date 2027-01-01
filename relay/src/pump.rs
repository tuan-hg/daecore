//! A single stdin owner, an initialization barrier and bounded independent senders.
use crate::{
    http::{Exchange, Fault},
    launch::Launch,
    peer::Peer,
    protocol::*,
    tls::Cancel,
    wire::*,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread,
    time::{Duration, Instant},
};

// Only the manual console records continuity. An older response must
// never close a newer outage. Diagnostics cannot affect the MCP frames.
#[derive(Default)]
struct Continuity {
    sequence: u64,
    interrupted: bool,
}
impl Continuity {
    fn outage(&mut self) {
        if !self.interrupted {
            self.interrupted = true;
            self.sequence += 1;
            let _ = writeln!(io::stderr().lock(), "daecore.console:outage");
        }
    }

    fn delivered(&mut self, sequence: u64) {
        if self.interrupted && self.sequence == sequence {
            self.interrupted = false;
            let _ = writeln!(io::stderr().lock(), "daecore.console:recovered");
        }
    }
}

struct Request {
    frame: Value,
    cancel: Arc<Cancel>,
    deadline: Instant,
    execution: Instant,
}
impl Request {
    fn method(&self) -> &str {
        self.frame["method"].as_str().unwrap_or("")
    }

    fn tool(&self) -> Option<(&Cancel, Instant)> {
        (self.method() == "tools/call").then_some((&self.cancel, self.execution))
    }

    // The relay can answer a handshake or a ping itself, so neither waits for a service.
    fn waits(&self) -> bool {
        !matches!(self.method(), "initialize" | "ping")
    }

    fn over(&self) -> bool {
        self.cancel.stopped() || Instant::now() >= self.deadline
    }
}
/// A request that went out and got no usable answer.
struct Undelivered {
    peer: Peer,
    may_have_run: bool,
}
impl Undelivered {
    /// The answer to a call that may have run. It holds whatever the service has
    /// become since, because the host would take any other for a call that never left.
    fn answer(&self, id: &Value) -> Option<Vec<Value>> {
        self.may_have_run.then(|| vec![retry(id, true)])
    }
}
#[derive(Default)]
struct Connection {
    generation: Option<Value>,
    // Discard the cache after an error without forgetting which generation was observed.
    discovered: Option<(Peer, Value)>,
    probes: u64,
}
impl Connection {
    fn known(&self, peer: &Peer, failed: Option<&Peer>) -> Option<(Peer, Value)> {
        self.discovered
            .as_ref()
            .filter(|(old, _)| old == peer && failed != Some(old))
            .cloned()
    }

    fn next_probe(&mut self) -> String {
        self.discovered = None;
        self.probes += 1;
        format!("{DISCOVER_ID_PREFIX}{}", self.probes - 1)
    }

    /// Keep what this service answered. True when it is not the service seen before.
    fn observe(&mut self, peer: &Peer, found: &Value) -> bool {
        let last = self.generation.replace(peer.generation.clone());
        if found["result"].is_object() {
            self.discovered = Some((peer.clone(), found.clone()))
        }
        last.is_some_and(|last| last != peer.generation)
    }
}
#[derive(Default)]
struct Host {
    init: Value,
    streams: HashMap<String, Value>,
    pending: HashMap<String, Arc<Cancel>>,
    waiting: bool,
    initializing: bool,
    refresh_due: bool,
    active: usize,
}
pub struct Pump {
    pub launch: Arc<Launch>,
    episode: String,
    host: Mutex<Host>,
    space: Condvar,
    output: Mutex<()>,
    connection: Mutex<Connection>,
    continuity: Mutex<Continuity>,
}
fn emit(frame: &Value) {
    let mut out = io::stdout().lock();
    if writeln!(out, "{frame}").and_then(|_| out.flush()).is_err() {
        std::process::exit(1)
    }
}

impl Pump {
    pub fn new(launch: Arc<Launch>) -> Option<Arc<Self>> {
        Some(Arc::new(Self {
            launch,
            episode: episode()?,
            host: Mutex::default(),
            space: Condvar::new(),
            output: Mutex::default(),
            connection: Mutex::default(),
            continuity: Mutex::default(),
        }))
    }

    fn stamp(&self, frame: &mut Value) {
        stamp(
            frame,
            &self.host.lock().unwrap().init,
            &self.launch,
            &self.episode,
        )
    }

    // The output lock orders the notice after any pending initialize reply.
    // Never make the lease thread wait for a busy sender.
    fn flush_notice(&self) {
        let mut host = self.host.lock().unwrap();
        if !host.refresh_due || host.initializing || !self.launch.enabled() {
            return;
        }
        host.refresh_due = false;
        host.waiting = false;
        let targets = if host.init.is_null() {
            host.streams
                .values()
                .map(|id| changed(Some(id)))
                .collect::<Vec<_>>()
        } else {
            vec![changed(None)]
        };
        drop(host);
        for v in targets {
            emit(&v)
        }
    }

    pub fn available(&self) {
        let mut host = self.host.lock().unwrap();
        if host.waiting {
            host.refresh_due = true;
            drop(host);
            if let Ok(_out) = self.output.try_lock() {
                self.flush_notice();
            }
        }
    }

    fn exchange<'a>(&'a self, req: &Request, peer: &'a Peer) -> Exchange<'a> {
        Exchange {
            launch: &self.launch,
            peer,
            deadline: req.deadline,
        }
    }

    fn attach(&self, req: &Request, failed: Option<&Peer>) -> Result<(Peer, Value), Fault> {
        // Only discovery is serialized. An admitted call never holds this lock
        // while sending its content, and cancellation needs neither lock.
        let mut connection = self.connection.lock().unwrap();
        let peer = self.launch.peer().ok_or(Fault::Before)?;
        if let Some(known) = connection.known(&peer, failed) {
            return Ok(known);
        }
        let id = connection.next_probe();
        let mut probe = json!({"jsonrpc":"2.0","id":id,"method":"server/discover","params":{}});
        self.stamp(&mut probe);
        let frames = self.exchange(req, &peer).mcp(&probe, None)?;
        if self.launch.peer().as_ref() != Some(&peer) {
            return Err(Fault::Before);
        }
        let found = discovered(frames, &id).ok_or(Fault::Before)?;
        // A service that an update has paused refuses every request alike, naming none.
        if found["error"]["data"]["maintenance_active"] == true {
            return Err(Fault::Before);
        }
        if connection.observe(&peer, &found) {
            self.host.lock().unwrap().refresh_due = true;
            let _writer = self.output.lock().unwrap();
            self.flush_notice();
        }
        Ok((peer, found))
    }

    fn unavailable(&self, req: &Request) -> Vec<Value> {
        let f = &req.frame;
        let id = &f["id"];
        let enabled = self.launch.enabled();
        let answer = match f["method"].as_str() {
            Some("initialize") if !self.launch.explicit => {
                let reply = initialize(f, &json!({"instructions":UNAVAILABLE_INSTRUCTIONS}));
                self.host.lock().unwrap().waiting = true;
                reply
            }
            Some("ping") => result(id, json!({})),
            _ => retry(id, enabled),
        };
        vec![answer]
    }

    fn handle(&self, req: &Request) -> Vec<Value> {
        if req.method() == "tools/list" && self.host.lock().unwrap().waiting {
            return vec![result(&req.frame["id"], json!({"tools":[]}))];
        }
        if self.launch.enabled()
            && let Some(answers) = self.ask(req)
        {
            return answers;
        }
        self.unavailable(req)
    }

    /// Ask the service, and once more after a failure that another attempt can mend.
    fn ask(&self, req: &Request) -> Option<Vec<Value>> {
        let mut sent = None;
        for round in 0..2 {
            if req.over() {
                break;
            }
            let fault = match self.attempt(req, &mut sent) {
                Ok(answers) => return Some(answers),
                Err(fault) => fault,
            };
            self.note_outage(req);
            let abandoned = sent.is_some() && req.cancel.stopped();
            let draining = fault == Fault::Drain;
            if round != 0 || abandoned || !self.launch.recover(req.deadline, draining, req.waits())
            {
                break;
            }
        }
        sent?.answer(&req.frame["id"])
    }

    /// Try once to answer. `sent` carries a failed delivery into the next attempt.
    fn attempt(&self, req: &Request, sent: &mut Option<Undelivered>) -> Result<Vec<Value>, Fault> {
        let id = &req.frame["id"];
        let sequence = self
            .launch
            .console
            .then(|| self.continuity.lock().unwrap().sequence);
        let attached = self.attach(req, sent.as_ref().map(|sent| &sent.peer));
        if let Some(answers) = sent.as_ref().and_then(|sent| sent.answer(id)) {
            return Ok(answers);
        }
        let (peer, discovery) = match attached {
            Err(Fault::Missing) => {
                return Ok(vec![unsupported(
                    id,
                    "answered server/discover with a bodyless HTTP 404",
                )]);
            }
            attached => attached?,
        };
        if let Some(answer) = settled(&req.frame, &discovery) {
            return Ok(vec![answer]);
        }
        if req.cancel.stopped() {
            return Ok(vec![]);
        }
        let frames = self.deliver(req, &peer).inspect_err(|fault| {
            // A read-shaped tool can record an event too. Never infer that an
            // operation was harmless from its name or a missing HTTP answer.
            let may_have_run =
                req.tool().is_some() && !matches!(fault, Fault::Before | Fault::Drain);
            *sent = Some(Undelivered { peer, may_have_run });
        })?;
        self.note_delivery(req, sequence, &frames);
        Ok(correlated(&req.frame, frames))
    }

    fn deliver(&self, req: &Request, peer: &Peer) -> Result<Vec<Value>, Fault> {
        let frames = self.exchange(req, peer).mcp(&req.frame, req.tool())?;
        // An answer that came too late, or from a service replaced meanwhile, settles nothing.
        if self.launch.peer().as_ref() != Some(peer) || Instant::now() >= req.deadline {
            return Err(Fault::Uncertain);
        }
        Ok(frames)
    }

    fn note_outage(&self, req: &Request) {
        if self.launch.console && !req.cancel.stopped() {
            self.continuity.lock().unwrap().outage();
        }
    }

    fn note_delivery(&self, req: &Request, sequence: Option<u64>, frames: &[Value]) {
        if let Some(sequence) = sequence
            && !req.cancel.stopped()
            && frames.iter().any(|f| f["id"] == req.frame["id"])
        {
            self.continuity.lock().unwrap().delivered(sequence);
        }
    }

    fn finish(&self, req: &Request, answers: Vec<Value>) {
        {
            let _writer = self.output.lock().unwrap();
            let mut host = self.host.lock().unwrap();
            let id = req.frame["id"].to_string();
            if host
                .pending
                .get(&id)
                .is_some_and(|c| Arc::ptr_eq(c, &req.cancel))
            {
                host.pending.remove(&id);
                if req.frame["method"] == "initialize" {
                    host.initializing = false;
                }
                drop(host);
                for frame in answers {
                    emit(&frame)
                }
                self.flush_notice();
            }
        }
        let mut host = self.host.lock().unwrap();
        host.active -= 1;
        self.space.notify_all()
    }

    fn subscribe(&self, mut host: MutexGuard<Host>, key: String, frame: &Value) {
        let id = &frame["id"];
        let honor = frame["params"]["notifications"]["toolsListChanged"] == true;
        if honor {
            host.streams.insert(key.clone(), id.clone());
        }
        host.pending.insert(key, Arc::default());
        drop(host);
        let _writer = self.output.lock().unwrap();
        emit(&subscription(id, honor));
    }

    fn cancel(&self, target: &Value) {
        if !id_ok(target) {
            return;
        }
        let key = target.to_string();
        let mut host = self.host.lock().unwrap();
        host.streams.remove(&key);
        if let Some(cancel) = host.pending.remove(&key) {
            cancel.stop()
        }
    }

    fn admit(self: &Arc<Self>, mut frame: Value) {
        let id = frame["id"].clone();
        let key = id.to_string();
        let init = frame["method"] == "initialize";
        let start = Instant::now();
        let deadline = start + Duration::from_secs(TOOL_RESPONSE_TIMEOUT_SEC);
        let mut host = self.host.lock().unwrap();
        if host.pending.contains_key(&key) {
            return;
        }
        if frame["method"] == "subscriptions/listen" {
            self.subscribe(host, key, &frame);
            return;
        }
        let capacity = if init {
            1
        } else {
            MAX_INFLIGHT_REQUESTS as usize
        };
        while host.active >= capacity {
            let Some(wait) = deadline.checked_duration_since(Instant::now()) else {
                drop(host);
                let _writer = self.output.lock().unwrap();
                emit(&retry(&id, self.launch.enabled()));
                return;
            };
            host = self.space.wait_timeout(host, wait).unwrap().0;
        }
        if init {
            host.initializing = true;
            host.init = frame.clone()
        }
        host.active += 1;
        let cancel = Arc::<Cancel>::default();
        host.pending.insert(key, cancel.clone());
        drop(host);
        self.stamp(&mut frame);
        let req = Arc::new(Request {
            frame,
            cancel,
            deadline,
            execution: start + Duration::from_secs(TOOL_TIMEOUT_SEC),
        });
        if init {
            self.finish(&req, self.handle(&req));
        } else {
            let pump = self.clone();
            let job = req.clone();
            if thread::Builder::new()
                .spawn(move || pump.finish(&job, pump.handle(&job)))
                .is_err()
            {
                self.finish(&req, vec![retry(&id, self.launch.enabled())]);
            }
        }
    }

    pub fn run(self: &Arc<Self>) {
        for bytes in io::stdin().lock().split(b'\n').map_while(Result::ok) {
            let Ok(frame) = serde_json::from_slice::<Value>(&bytes) else {
                continue;
            };
            if !frame["method"].is_string() {
                continue;
            }
            if id_ok(&frame["id"]) {
                self.admit(frame)
            } else if frame["id"].is_null() && frame["method"] == "notifications/cancelled" {
                self.cancel(&frame["params"]["requestId"])
            }
        }
        let mut host = self.host.lock().unwrap();
        while host.active != 0 {
            host = self.space.wait(host).unwrap()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch::tests::{soon, starting, stopped_service};

    #[test]
    fn a_ping_is_answered_while_the_service_starts() {
        let launch = Arc::new(stopped_service());
        let pump = Pump::new(launch.clone()).unwrap();
        let _held = starting(&launch);
        let ping = Request {
            frame: json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
            cancel: Arc::default(),
            deadline: soon(),
            execution: soon(),
        };
        let began = Instant::now();
        assert_eq!(pump.handle(&ping), vec![result(&json!(1), json!({}))]);
        assert!(began.elapsed() < Duration::from_secs(10));
    }
}
