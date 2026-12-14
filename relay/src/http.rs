//! One bounded exchange. The dispatch boundary is the first write of an
//! authenticated MCP request, never the receipt of its response.
use crate::{
    launch::{Launch, Peer},
    tls::{self, Cancel},
    wire::*,
};
use aws_lc_rs::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    io::{BufRead, BufReader, Read, Write},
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

struct Response {
    status: u16,
    reusable: bool,
    media: String,
    body: Vec<u8>,
}
impl Response {
    fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }
    fn frames(&self) -> Vec<Value> {
        if self.status == 202 {
            return vec![];
        }
        let body = String::from_utf8_lossy(&self.body);
        let trimmed = body.trim_start();
        if !self.media.contains("text/event-stream")
            && !["event:", "data:", ":"]
                .iter()
                .any(|s| trimmed.starts_with(s))
        {
            return self.json().filter(Value::is_object).into_iter().collect();
        }
        let mut frames = vec![];
        let mut data = vec![];
        for line in body.lines().chain([""]) {
            if let Some(s) = line.strip_prefix("data:") {
                data.push(s.trim_start_matches(' '))
            } else if line.is_empty() && !data.is_empty() {
                if let Ok(frame) = serde_json::from_str::<Value>(&data.join("\n"))
                    && frame.is_object()
                {
                    frames.push(frame)
                }
                data.clear()
            }
        }
        frames
    }
}

// Only a terminating zero-size chunk completes a response. A disconnect
// mid-chunk can leave parseable JSON, even a typed pre-dispatch refusal.
fn read_chunks(input: &mut impl BufRead, limit: u64, body: &mut Vec<u8>) -> Option<()> {
    let mut line = Vec::new();
    loop {
        line.clear();
        Read::by_ref(input)
            .take(65537)
            .read_until(b'\n', &mut line)
            .ok()?;
        if line.len() > 65536 || !line.ends_with(b"\r\n") {
            return None;
        }
        let httparse::Status::Complete((consumed, size)) =
            httparse::parse_chunk_size(&line).ok()?
        else {
            return None;
        };
        if consumed != line.len() || size > limit.saturating_sub(body.len() as u64) {
            return None;
        }
        if size == 0 {
            let mut trailers = vec![];
            loop {
                let n = Read::by_ref(input)
                    .take(65537)
                    .read_until(b'\n', &mut trailers)
                    .ok()?;
                if n == 0 || trailers.len() > 65536 {
                    return None;
                }
                if n == 2 {
                    break;
                }
            }
            return httparse::parse_headers(&trailers, &mut [httparse::EMPTY_HEADER; 100])
                .ok()?
                .is_complete()
                .then_some(());
        }
        if Read::by_ref(input).take(size).read_to_end(body).ok()? as u64 != size {
            return None;
        }
        let mut crlf = [0; 2];
        input.read_exact(&mut crlf).ok()?;
        if crlf != *b"\r\n" {
            return None;
        }
    }
}

fn response(reader: impl Read, limit: u64) -> Option<Response> {
    let mut input = BufReader::new(reader);
    let mut head = Vec::new();
    loop {
        let n = Read::by_ref(&mut input)
            .take(65537)
            .read_until(b'\n', &mut head)
            .ok()?;
        if head.len() > 65536 || n == 0 {
            return None;
        }
        if head.ends_with(b"\r\n\r\n") {
            break;
        }
    }
    let mut headers = [httparse::EMPTY_HEADER; 100];
    let mut parsed = httparse::Response::new(&mut headers);
    if !parsed.parse(&head).ok()?.is_complete() {
        return None;
    }
    let status = parsed.code?;
    let mut reusable = parsed.version == Some(1);
    let mut length = None;
    let mut chunked = false;
    let mut media = String::new();
    for h in parsed.headers.iter() {
        let val = std::str::from_utf8(h.value).ok()?.trim();
        match h.name.to_ascii_lowercase().as_str() {
            "content-type" => media = val.to_ascii_lowercase(),
            "connection" => {
                if val
                    .split(',')
                    .any(|v| v.trim().eq_ignore_ascii_case("close"))
                {
                    reusable = false;
                }
            }
            "content-length" => {
                if length.replace(val.parse::<u64>().ok()?).is_some() {
                    return None;
                }
            }
            "transfer-encoding" => {
                if chunked || !val.eq_ignore_ascii_case("chunked") {
                    return None;
                }
                chunked = true
            }
            _ => {}
        }
    }
    let mut body = vec![];
    if let Some(n) = length {
        if n > limit || chunked {
            return None;
        }
        if Read::by_ref(&mut input)
            .take(n)
            .read_to_end(&mut body)
            .ok()? as u64
            != n
        {
            return None;
        }
    } else if chunked {
        read_chunks(&mut input, limit, &mut body)?;
    } else if status != 204 {
        reusable = false;
        Read::by_ref(&mut input)
            .take(limit + 1)
            .read_to_end(&mut body)
            .ok()?;
    }
    if body.len() as u64 > limit {
        return None;
    }
    Some(Response {
        status,
        reusable: reusable && input.buffer().is_empty(),
        media,
        body,
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fault {
    Before,
    Uncertain,
    Drain,
    Missing,
}
type Result<T> = std::result::Result<T, Fault>;

pub struct Exchange<'a> {
    pub launch: &'a Launch,
    pub peer: &'a Peer,
    pub deadline: Instant,
}

impl Exchange<'_> {
    fn send(
        &self,
        socket: &mut Option<tls::Stream>,
        route: &str,
        mut payload: Value,
        credential: Option<&str>,
        tool: Option<(&Cancel, Instant)>,
        mcp: bool,
    ) -> Result<Response> {
        let peer = self.peer;
        if !route.starts_with('/')
            || !route.bytes().all(|c| c.is_ascii_graphic())
            || !peer.host.bytes().all(|c| c.is_ascii_graphic())
        {
            return Err(Fault::Before);
        }
        let verb = if payload.is_null() { "GET" } else { "POST" };
        let host = if peer.host.contains(':') {
            format!("[{}]", peer.host)
        } else {
            peer.host.clone()
        };
        // Only the two proof steps may lend their socket to the next step
        // of this attempt. A protected request ends the exchange.
        let preflight = !mcp && credential.is_none();
        let connection = if preflight { "keep-alive" } else { "close" };
        let mut headers = format!(
            "{verb} {route} HTTP/1.1\r\nHost: {host}:{}\r\nConnection: {connection}\r\nContent-Type: application/json\r\n",
            peer.port
        );
        if let Some(ticket) = credential {
            write!(headers, "Authorization: Bearer {ticket}\r\n").unwrap()
        }
        if mcp {
            let method = payload["method"]
                .as_str()
                .filter(|v| printable(v))
                .ok_or(Fault::Before)?;
            write!(headers,"Accept: application/json, text/event-stream\r\nMCP-Protocol-Version: {DAEMON_MCP_PROTOCOL_VERSION}\r\nMcp-Method: {method}\r\n").unwrap();
            if let Some(name) = name(&payload) {
                if !printable(name) {
                    return Err(Fault::Before);
                }
                write!(headers, "Mcp-Name: {name}\r\n").unwrap();
            }
        }
        let cancel = tool.map(|t| t.0);
        let mut stream = match socket.take() {
            Some(mut stream) => {
                stream
                    .sock
                    .prepare(self.deadline, cancel)
                    .ok_or(Fault::Before)?;
                stream
            }
            None => tls::connect(peer, self.deadline, cancel).ok_or(Fault::Before)?,
        };
        // A file replacement while waiting for DNS, TLS or a challenge invalidates this proof.
        if self.launch.peer().as_ref() != Some(peer) || (mcp && !self.launch.enabled()) {
            return Err(Fault::Before);
        }
        if let Some((cancel, end)) = tool {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() || cancel.stopped() {
                return Err(Fault::Before);
            }
            payload["params"]["_meta"][TOOL_TIMEOUT_META_KEY] =
                json!(left.as_secs_f64().min(TOOL_TIMEOUT_SEC as f64));
        }
        let bytes = if payload.is_null() {
            vec![]
        } else {
            serde_json::to_vec(&payload).map_err(|_| Fault::Before)?
        };
        write!(headers, "Content-Length: {}\r\n\r\n", bytes.len()).unwrap();
        if self.deadline <= Instant::now()
            || tool.is_some_and(|(c, d)| c.stopped() || d <= Instant::now())
        {
            return Err(Fault::Before);
        }
        stream
            .write_all(headers.as_bytes())
            .and_then(|_| stream.write_all(&bytes))
            .and_then(|_| stream.flush())
            .map_err(|_| Fault::Uncertain)?;
        let limit = if mcp {
            u64::MAX - 1
        } else if route == ATTACH_ROUTE_CHALLENGE {
            65536
        } else {
            1024 * 1024
        };
        let reply = response(&mut stream, limit).ok_or(Fault::Uncertain)?;
        if preflight && reply.reusable && reply.status == 200 {
            *socket = Some(stream);
        }
        Ok(reply)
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
            .send(socket, HEALTH_ROUTE, Value::Null, None, None, false)
            .ok()?;
        let doc = health.json()?;
        if health.status != 200
            || doc["pid"].as_u64() != self.peer.pid
            || !doc["drain"].is_object()
            || doc["version"].as_str()?.is_empty()
        {
            return None;
        }
        let nonce = hex(&random()?);
        let res = probe
            .send(
                socket,
                ATTACH_ROUTE_CHALLENGE,
                json!({"nonce":nonce}),
                None,
                None,
                false,
            )
            .ok()?;
        if res.status != 200 {
            return None;
        }
        ticket(secret, &nonce, res.json()?["nonce"].as_str()?)
    }

    pub fn control(&self, route: &str, payload: Value) -> Option<(u16, Value)> {
        let mut socket = None;
        let auth = self.proof(&mut socket)?;
        let res = self
            .send(&mut socket, route, payload, Some(&auth), None, false)
            .ok()?;
        Some((res.status, res.json()?))
    }

    pub fn mcp(&self, frame: &Value, tool: Option<(&Cancel, Instant)>) -> Result<Vec<Value>> {
        for round in 0..2 {
            let mut socket = None;
            let auth = if self.launch.explicit && self.peer.token.is_none() {
                None
            } else {
                Some(self.proof(&mut socket).ok_or(Fault::Before)?)
            };
            let result = self.send(
                &mut socket,
                &self.peer.route,
                frame.clone(),
                auth.as_deref(),
                tool,
                true,
            );
            if let Some((cancel, _)) = tool {
                cancel.clear()
            }
            let res = result?;
            if matches!(res.status, 401 | 503)
                && let Some(body) = res.json()
            {
                if res.status == 401
                    && (body["kind"] == UNAUTHENTICATED_KIND
                        || body["error"]["data"]["kind"] == UNAUTHENTICATED_KIND)
                    && auth.is_some()
                    && round == 0
                {
                    continue;
                }
                if res.status == 503 {
                    if body["error"] == DRAIN_REFUSAL_ERROR {
                        return Err(Fault::Drain);
                    }
                    if body["kind"] == LIFECYCLE_MAINTENANCE_KIND {
                        return Err(Fault::Before);
                    }
                }
            }
            let frames = res.frames();
            if res.status == 404 && frames.is_empty() {
                return Err(Fault::Missing);
            }
            return Ok(frames);
        }
        unreachable!()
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
    fn partial_and_ambiguous_bodies_are_never_successes() {
        for raw in [
            "HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\n{}",
        ] {
            assert!(response(raw.as_bytes(), 1024).is_none(), "{raw:?}");
        }
    }

    #[test]
    fn event_data_can_cross_chunks_and_lines() {
        let event = "event: message\r\ndata: {\"id\":1,\r\ndata: \"result\":{}}\r\n\r\n";
        let mut raw = String::from(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n",
        );
        for part in event.as_bytes().chunks(7) {
            write!(
                raw,
                "{:x}\r\n{}\r\n",
                part.len(),
                std::str::from_utf8(part).unwrap()
            )
            .unwrap();
        }
        raw.push_str("0\r\n\r\n");
        let res = response(raw.as_bytes(), 1024).unwrap();
        assert_eq!(res.frames(), vec![json!({"id":1,"result":{}})]);
        assert!(response(raw.as_bytes(), 16).is_none());
    }
}
