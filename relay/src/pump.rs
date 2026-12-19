//! A single stdin owner, an initialization barrier and bounded independent senders.
use crate::{
    http::{self, Exchange, Fault},
    launch::{Launch, Peer},
    protocol::*,
    tls::Cancel,
    wire::*,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    sync::{Arc, Condvar, Mutex},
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
#[derive(Default)]
struct Connection {
    generation: Option<Value>,
    // Discard the cache after an error without forgetting which generation was observed.
    discovered: Option<(Peer, Value)>,
    probes: u64,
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

    fn attach(&self, req: &Request, replace: Option<&Peer>) -> Result<(Peer, Value), Fault> {
        // Only discovery is serialized. An admitted call never holds this lock
        // while sending its content, and cancellation needs neither lock.
        let mut c = self.connection.lock().unwrap();
        let peer = self.launch.peer().ok_or(Fault::Before)?;
        if let Some((old, frame)) = &c.discovered
            && old == &peer
            && replace != Some(old)
        {
            return Ok((old.clone(), frame.clone()));
        }
        c.discovered = None;
        let id = format!("{DISCOVER_ID_PREFIX}{}", c.probes);
        c.probes += 1;
        let mut probe = json!({"jsonrpc":"2.0","id":id,"method":"server/discover","params":{}});
        self.stamp(&mut probe);
        let frames = Exchange {
            launch: &self.launch,
            peer: &peer,
            deadline: req.deadline,
        }
        .mcp(&probe, None)?;
        if self.launch.peer().as_ref() != Some(&peer) {
            return Err(Fault::Before);
        }
        let mut found = Value::Null;
        for f in frames {
            if f["id"] == id && f["result"].is_object() {
                found = f;
                break;
            }
            if f["error"].is_object() && (f["id"] == id || f["id"].is_null()) {
                found = f
            }
        }
        if found.is_null() {
            return Err(Fault::Before);
        }
        let changed = c
            .generation
            .as_ref()
            .is_some_and(|old| old != &peer.generation);
        c.generation = Some(peer.generation.clone());
        if found["result"].is_object() {
            c.discovered = Some((peer.clone(), found.clone()))
        }
        if changed {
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
        let frame = &req.frame;
        let id = &frame["id"];
        let method = frame["method"].as_str().unwrap_or("");
        let init = method == "initialize";
        let tool = method == "tools/call";
        let wait = !init && method != "ping";
        if method == "tools/list" && self.host.lock().unwrap().waiting {
            return vec![result(id, json!({"tools":[]}))];
        }
        if !self.launch.enabled() {
            return self.unavailable(req);
        }
        let mut old = None;
        let mut ambiguous = false;
        for round in 0..2 {
            if req.cancel.stopped() || Instant::now() >= req.deadline {
                break;
            }
            let sequence = self
                .launch
                .console
                .then(|| self.continuity.lock().unwrap().sequence);
            let (peer, discovery) = match self.attach(req, old.as_ref()) {
                Ok(value) => value,
                Err(Fault::Missing) => {
                    return vec![unsupported(
                        id,
                        "answered server/discover with a bodyless HTTP 404",
                    )];
                }
                Err(failure) => {
                    if self.launch.console && !req.cancel.stopped() {
                        self.continuity.lock().unwrap().outage();
                    }
                    if round == 0
                        && self
                            .launch
                            .recover(req.deadline, failure == Fault::Drain, wait)
                    {
                        continue;
                    }
                    break;
                }
            };
            if ambiguous {
                return vec![retry(id, true)];
            }
            if discovery["error"]["code"] == -32601 {
                return vec![unsupported(
                    id,
                    "answered server/discover with method-not-found",
                )];
            }
            if discovery["error"].is_object() && discovery["id"].is_null() {
                return vec![unsupported(
                    id,
                    "answered server/discover with an uncorrelated error",
                )];
            }
            if init {
                return vec![if discovery["result"].is_object() {
                    initialize(frame, &discovery["result"])
                } else {
                    json!({"jsonrpc":"2.0","id":id,"error":discovery["error"]})
                }];
            }
            if method == "ping" {
                return vec![result(id, json!({}))];
            }
            if http::name(frame).is_some_and(|v| !http::printable(v)) {
                let key = if method == "resources/read" {
                    "uri"
                } else {
                    "name"
                };
                return vec![error(
                    id,
                    -32602,
                    &format!(
                        "request '{key}' value contains characters that cannot be sent as an HTTP header (Mcp-Name); the call cannot succeed as issued"
                    ),
                )];
            }
            if req.cancel.stopped() {
                return vec![];
            }
            let exchange = Exchange {
                launch: &self.launch,
                peer: &peer,
                deadline: req.deadline,
            };
            let failure = match exchange.mcp(frame, tool.then_some((&req.cancel, req.execution))) {
                Ok(frames)
                    if self.launch.peer().as_ref() == Some(&peer)
                        && Instant::now() < req.deadline =>
                {
                    if let Some(sequence) = sequence
                        && !req.cancel.stopped()
                        && frames.iter().any(|f| f["id"] == *id)
                    {
                        self.continuity.lock().unwrap().delivered(sequence);
                    }
                    return correlated(frame, frames);
                }
                Ok(_) => Fault::Uncertain,
                Err(e) => e,
            };
            if self.launch.console && !req.cancel.stopped() {
                self.continuity.lock().unwrap().outage();
            }
            if round != 0 || req.cancel.stopped() {
                break;
            }
            // A read-shaped tool can record an event too. Never infer that an
            // operation was harmless from its name or a missing HTTP answer.
            ambiguous = tool && !matches!(failure, Fault::Before | Fault::Drain);
            old = Some(peer);
            if !self
                .launch
                .recover(req.deadline, failure == Fault::Drain, true)
            {
                break;
            }
        }
        self.unavailable(req)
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
            let honor = frame["params"]["notifications"]["toolsListChanged"] == true;
            if honor {
                host.streams.insert(key.clone(), id.clone());
            }
            host.pending.insert(key, Arc::default());
            drop(host);
            let _writer = self.output.lock().unwrap();
            emit(&subscription(&id, honor));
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
                let target = &frame["params"]["requestId"];
                if !id_ok(target) {
                    continue;
                }
                let key = target.to_string();
                let mut host = self.host.lock().unwrap();
                host.streams.remove(&key);
                if let Some(cancel) = host.pending.remove(&key) {
                    cancel.stop()
                }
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
