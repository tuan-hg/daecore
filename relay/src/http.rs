//! One bounded exchange. The dispatch boundary is the first write of an
//! authenticated MCP request, never the receipt of its response.
mod reply;

use crate::{
    launch::Launch,
    peer::Peer,
    tls::{self, Cancel},
    wire::*,
};
use aws_lc_rs::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};
use reply::Reply;
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    io::Write,
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;

pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(&mut s, "{b:02x}").unwrap()
    }
    s
}
pub fn random() -> Option<[u8; 16]> {
    let mut bytes = [0; 16];
    SystemRandom::new().fill(&mut bytes).ok()?;
    Some(bytes)
}

fn ticket(secret: &str, nonce: &str, answer: &str) -> Option<String> {
    if answer.len() != 32
        || !answer
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return None;
    }
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
    let mac = |label: &str, part: &str| {
        let mut ctx = hmac::Context::with_key(&key);
        for s in [label, nonce, part] {
            ctx.update(s.as_bytes());
        }
        hex(ctx.sign().as_ref())
    };
    let digest = mac(ANSWER_LABEL, &answer[..8]);
    if !bool::from(digest.as_bytes()[..24].ct_eq(&answer.as_bytes()[8..])) {
        return None;
    }
    let proof = mac(CLIENT_TICKET_LABEL, answer);
    Some(format!("{TICKET_VERSION}.{nonce}.{answer}.{proof}"))
}

pub fn printable(s: &str) -> bool {
    s.bytes().all(|c| (32..127).contains(&c))
}
pub fn name(frame: &Value) -> Option<&str> {
    let field = match frame["method"].as_str()? {
        "tools/call" | "prompts/get" => "name",
        "resources/read" => "uri",
        _ => return None,
    };
    frame["params"][field].as_str().filter(|s| !s.is_empty())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fault {
    Before,
    Uncertain,
    Drain,
    Missing,
}
type Result<T> = std::result::Result<T, Fault>;

/// A tool call's cancellation and the end of its own time limit.
type Tool<'a> = (&'a Cancel, Instant);

struct Request<'a> {
    route: &'a str,
    payload: Value,
    credential: Option<&'a str>,
    tool: Option<Tool<'a>>,
    mcp: bool,
}

impl<'a> Request<'a> {
    fn plain(route: &'a str, payload: Value, credential: Option<&'a str>) -> Self {
        Self {
            route,
            payload,
            credential,
            tool: None,
            mcp: false,
        }
    }

    // Only the two proof steps may lend their socket to the next step
    // of this attempt. A protected request ends the exchange.
    fn preflight(&self) -> bool {
        !self.mcp && self.credential.is_none()
    }

    fn cancel(&self) -> Option<&'a Cancel> {
        self.tool.map(|(cancel, _)| cancel)
    }

    fn in_time(&self, deadline: Instant) -> bool {
        let now = Instant::now();
        deadline > now
            && self
                .tool
                .is_none_or(|(cancel, end)| !cancel.stopped() && end > now)
    }

    fn reply_limit(&self) -> u64 {
        match self.route {
            _ if self.mcp => u64::MAX - 1,
            ATTACH_ROUTE_CHALLENGE => 65536,
            _ => 1024 * 1024,
        }
    }

    /// The request line and every header but the body's length.
    fn head(&self, peer: &Peer) -> Result<String> {
        let graphic = |s: &str| s.bytes().all(|c| c.is_ascii_graphic());
        if !self.route.starts_with('/') || ![self.route, &peer.host].into_iter().all(graphic) {
            return Err(Fault::Before);
        }
        let verb = if self.payload.is_null() {
            "GET"
        } else {
            "POST"
        };
        let connection = if self.preflight() {
            "keep-alive"
        } else {
            "close"
        };
        let mut head = format!(
            "{verb} {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: {connection}\r\nContent-Type: application/json\r\n",
            self.route,
            authority(&peer.host),
            peer.port
        );
        if let Some(ticket) = self.credential {
            write!(head, "Authorization: Bearer {ticket}\r\n").unwrap()
        }
        if self.mcp {
            self.write_mcp_headers(&mut head)?
        }
        Ok(head)
    }

    fn write_mcp_headers(&self, head: &mut String) -> Result<()> {
        let method = self.payload["method"]
            .as_str()
            .filter(|v| printable(v))
            .ok_or(Fault::Before)?;
        write!(head, "Accept: application/json, text/event-stream\r\nMCP-Protocol-Version: {DAEMON_MCP_PROTOCOL_VERSION}\r\nMcp-Method: {method}\r\n").unwrap();
        if let Some(name) = name(&self.payload) {
            if !printable(name) {
                return Err(Fault::Before);
            }
            write!(head, "Mcp-Name: {name}\r\n").unwrap();
        }
        Ok(())
    }

    /// The payload, stamped with the time its tool call has left.
    fn body(&mut self) -> Result<Vec<u8>> {
        if let Some((cancel, end)) = self.tool {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() || cancel.stopped() {
                return Err(Fault::Before);
            }
            self.payload["params"]["_meta"][TOOL_TIMEOUT_META_KEY] =
                json!(left.as_secs_f64().min(TOOL_TIMEOUT_SEC as f64));
        }
        if self.payload.is_null() {
            return Ok(vec![]);
        }
        serde_json::to_vec(&self.payload).map_err(|_| Fault::Before)
    }
}

fn refuses_ticket(reply: &Reply) -> bool {
    let refused = |body: Value| {
        body["kind"] == UNAUTHENTICATED_KIND
            || body["error"]["data"]["kind"] == UNAUTHENTICATED_KIND
    };
    reply.status == 401 && reply.json().is_some_and(refused)
}

fn authority(host: &str) -> String {
    if host.contains(':') {
        format!("[{host}]")
    } else {
        host.into()
    }
}

/// The frames that answer an MCP request, or why the service did not take it.
fn answer(reply: &Reply) -> Result<Vec<Value>> {
    if reply.status == 503
        && let Some(body) = reply.json()
    {
        if body["error"] == DRAIN_REFUSAL_ERROR {
            return Err(Fault::Drain);
        }
        if body["kind"] == LIFECYCLE_MAINTENANCE_KIND {
            return Err(Fault::Before);
        }
    }
    let frames = reply.frames();
    if reply.status == 404 && frames.is_empty() {
        return Err(Fault::Missing);
    }
    Ok(frames)
}

pub struct Exchange<'a> {
    pub launch: &'a Launch,
    pub peer: &'a Peer,
    pub deadline: Instant,
}

impl Exchange<'_> {
    fn send(&self, socket: &mut Option<tls::Stream>, mut request: Request) -> Result<Reply> {
        let mut head = request.head(self.peer)?;
        let mut stream = self.stream(socket.take(), request.cancel())?;
        if !self.still_applies(request.mcp) {
            return Err(Fault::Before);
        }
        let body = request.body()?;
        write!(head, "Content-Length: {}\r\n\r\n", body.len()).unwrap();
        if !request.in_time(self.deadline) {
            return Err(Fault::Before);
        }
        stream
            .write_all(head.as_bytes())
            .and_then(|_| stream.write_all(&body))
            .and_then(|_| stream.flush())
            .map_err(|_| Fault::Uncertain)?;
        let reply = Reply::read(&mut stream, request.reply_limit()).ok_or(Fault::Uncertain)?;
        if request.preflight() && reply.reusable && reply.status == 200 {
            *socket = Some(stream);
        }
        Ok(reply)
    }

    // A file replacement while waiting for DNS, TLS or a challenge invalidates this proof.
    fn still_applies(&self, mcp: bool) -> bool {
        self.launch.peer().as_ref() == Some(self.peer) && (!mcp || self.launch.enabled())
    }

    fn stream(&self, lent: Option<tls::Stream>, cancel: Option<&Cancel>) -> Result<tls::Stream> {
        let Some(mut stream) = lent else {
            return tls::connect(self.peer, self.deadline, cancel).ok_or(Fault::Before);
        };
        stream
            .sock
            .prepare(self.deadline, cancel)
            .ok_or(Fault::Before)?;
        Ok(stream)
    }

    fn proof(&self, socket: &mut Option<tls::Stream>) -> Option<String> {
        let secret = self.peer.token.as_deref()?;
        let probe = Self {
            deadline: self
                .deadline
                .min(Instant::now() + Duration::from_secs(ATTACH_CONTROL_TIMEOUT_SEC)),
            ..*self
        };
        let health = probe
            .send(socket, Request::plain(HEALTH_ROUTE, Value::Null, None))
            .ok()?;
        if health.status != 200 || !self.is_peer(&health.json()?) {
            return None;
        }
        let nonce = hex(&random()?);
        let question = Request::plain(ATTACH_ROUTE_CHALLENGE, json!({"nonce":nonce}), None);
        let reply = probe.send(socket, question).ok()?;
        if reply.status != 200 {
            return None;
        }
        ticket(secret, &nonce, reply.json()?["nonce"].as_str()?)
    }

    fn is_peer(&self, health: &Value) -> bool {
        health["pid"].as_u64() == self.peer.pid
            && health["drain"].is_object()
            && health["version"].as_str().is_some_and(|v| !v.is_empty())
    }

    pub fn control(&self, route: &str, payload: Value) -> Option<(u16, Value)> {
        let mut socket = None;
        let auth = self.proof(&mut socket)?;
        let reply = self
            .send(&mut socket, Request::plain(route, payload, Some(&auth)))
            .ok()?;
        Some((reply.status, reply.json()?))
    }

    /// Deliver one frame. A refused ticket proves that nothing ran, so the frame
    /// goes once more with a new one.
    pub fn mcp(&self, frame: &Value, tool: Option<Tool>) -> Result<Vec<Value>> {
        let ticketed = !self.launch.explicit || self.peer.token.is_some();
        let first = self.deliver(frame, tool, ticketed)?;
        if ticketed && refuses_ticket(&first) {
            return answer(&self.deliver(frame, tool, ticketed)?);
        }
        answer(&first)
    }

    fn deliver(&self, frame: &Value, tool: Option<Tool>, ticketed: bool) -> Result<Reply> {
        let mut socket = None;
        let auth = if ticketed {
            Some(self.proof(&mut socket).ok_or(Fault::Before)?)
        } else {
            None
        };
        let request = Request {
            route: &self.peer.route,
            payload: frame.clone(),
            credential: auth.as_deref(),
            tool,
            mcp: true,
        };
        let reply = self.send(&mut socket, request);
        if let Some((cancel, _)) = tool {
            cancel.clear()
        }
        reply
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticket_matches_the_service_and_binds_both_nonces() {
        assert_eq!(
            ticket("fixture", TEST_NONCE, TEST_ANSWER).as_deref(),
            Some(TEST_TICKET)
        );
        assert!(ticket("wrong", TEST_NONCE, TEST_ANSWER).is_none());
        assert!(ticket("fixture", TEST_ANSWER, TEST_ANSWER).is_none());
        assert!(ticket("fixture", TEST_NONCE, "0").is_none());
        assert!(ticket("fixture", TEST_NONCE, &TEST_ANSWER.to_uppercase()).is_none());
    }

    #[test]
    fn only_a_typed_refusal_proves_that_nothing_ran() {
        let read = |status: u16, body: &str| {
            let length = body.len();
            let raw = format!("HTTP/1.1 {status} X\r\nContent-Length: {length}\r\n\r\n{body}");
            answer(&Reply::read(raw.as_bytes(), 1024).unwrap())
        };
        let drain = json!({ "error": DRAIN_REFUSAL_ERROR }).to_string();
        let maintenance = json!({ "kind": LIFECYCLE_MAINTENANCE_KIND }).to_string();
        assert_eq!(read(503, &drain), Err(Fault::Drain));
        assert_eq!(read(503, &maintenance), Err(Fault::Before));
        assert_eq!(read(404, ""), Err(Fault::Missing));
        for (status, body) in [(500, &drain), (200, &maintenance), (503, &"{}".into())] {
            assert_eq!(read(status, body).map(|frames| frames.len()), Ok(1));
        }
        assert_eq!(read(503, "busy"), Ok(vec![]));
    }
}
