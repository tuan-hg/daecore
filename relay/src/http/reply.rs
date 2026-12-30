//! One HTTP reply, read whole or not at all. Nothing short, ambiguous or
//! oversized counts as a reply.
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};

const BLOCK_LIMIT: u64 = 65536;

pub struct Reply {
    pub status: u16,
    pub reusable: bool,
    media: String,
    body: Vec<u8>,
}

impl Reply {
    pub fn read(reader: impl Read, limit: u64) -> Option<Self> {
        let mut input = BufReader::new(reader);
        let head = block(&mut input, |lines, _| lines.ends_with(b"\r\n\r\n"))?;
        let mut headers = [httparse::EMPTY_HEADER; 100];
        let mut parsed = httparse::Response::new(&mut headers);
        if !parsed.parse(&head).ok()?.is_complete() {
            return None;
        }
        let status = parsed.code?;
        let mut framing = Framing::default();
        for header in parsed.headers.iter() {
            framing.take(header.name, std::str::from_utf8(header.value).ok()?.trim())?;
        }
        let body = framing.body(&mut input, status, limit)?;
        let kept = parsed.version == Some(1) && !framing.closes && framing.bounds(status);
        Some(Self {
            status,
            reusable: kept && input.buffer().is_empty(),
            media: framing.media,
            body,
        })
    }

    pub fn json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }

    pub fn frames(&self) -> Vec<Value> {
        if self.status == 202 {
            return vec![];
        }
        let body = String::from_utf8_lossy(&self.body);
        if self.is_stream(&body) {
            return events(&body);
        }
        self.json().filter(Value::is_object).into_iter().collect()
    }

    fn is_stream(&self, body: &str) -> bool {
        let start = body.trim_start();
        self.media.contains("text/event-stream")
            || ["event:", "data:", ":"]
                .iter()
                .any(|field| start.starts_with(field))
    }
}

fn events(body: &str) -> Vec<Value> {
    let mut frames = vec![];
    let mut data = vec![];
    for line in body.lines().chain([""]) {
        if let Some(part) = line.strip_prefix("data:") {
            data.push(part.trim_start_matches(' '))
        } else if line.is_empty() && !data.is_empty() {
            let frame = serde_json::from_str(&data.join("\n")).ok();
            frames.extend(frame.filter(Value::is_object));
            data.clear()
        }
    }
    frames
}

/// What the headers say about the body's end and the connection.
#[derive(Default)]
struct Framing {
    length: Option<u64>,
    chunked: bool,
    closes: bool,
    media: String,
}

impl Framing {
    fn take(&mut self, name: &str, value: &str) -> Option<()> {
        match name.to_ascii_lowercase().as_str() {
            "content-type" => self.media = value.to_ascii_lowercase(),
            "connection" => {
                self.closes |= value
                    .split(',')
                    .any(|v| v.trim().eq_ignore_ascii_case("close"))
            }
            "content-length" => {
                if self.length.replace(value.parse().ok()?).is_some() {
                    return None;
                }
            }
            "transfer-encoding" => {
                if self.chunked || !value.eq_ignore_ascii_case("chunked") {
                    return None;
                }
                self.chunked = true
            }
            _ => {}
        }
        Some(())
    }

    /// Whether the body ends without the connection closing.
    fn bounds(&self, status: u16) -> bool {
        self.length.is_some() || self.chunked || status == 204
    }

    fn body(&self, input: &mut impl BufRead, status: u16, limit: u64) -> Option<Vec<u8>> {
        let mut body = vec![];
        match self.length {
            Some(length) if self.chunked || length > limit => return None,
            Some(length) => exactly(input, length, &mut body)?,
            None if self.chunked => chunks(input, limit, &mut body)?,
            None if status == 204 => {}
            None => {
                input.take(limit + 1).read_to_end(&mut body).ok()?;
            }
        }
        (body.len() as u64 <= limit).then_some(body)
    }
}

/// Whole lines up to the one that ends the block. `ends` sees them all and the last one's length.
fn block(input: &mut impl BufRead, ends: impl Fn(&[u8], usize) -> bool) -> Option<Vec<u8>> {
    let mut lines = vec![];
    loop {
        let read = Read::by_ref(input)
            .take(BLOCK_LIMIT + 1)
            .read_until(b'\n', &mut lines)
            .ok()?;
        if read == 0 || lines.len() as u64 > BLOCK_LIMIT {
            return None;
        }
        if ends(&lines, read) {
            return Some(lines);
        }
    }
}

fn exactly(input: &mut impl BufRead, size: u64, body: &mut Vec<u8>) -> Option<()> {
    let read = Read::by_ref(input).take(size).read_to_end(body).ok()?;
    (read as u64 == size).then_some(())
}

// Only a terminating zero-size chunk completes a response. A disconnect
// mid-chunk can leave parseable JSON, even a typed pre-dispatch refusal.
fn chunks(input: &mut impl BufRead, limit: u64, body: &mut Vec<u8>) -> Option<()> {
    loop {
        let size = chunk_size(input)?;
        if size == 0 {
            return trailers(input);
        }
        if size > limit.saturating_sub(body.len() as u64) {
            return None;
        }
        exactly(input, size, body)?;
        let mut end = [0; 2];
        input.read_exact(&mut end).ok()?;
        if end != *b"\r\n" {
            return None;
        }
    }
}

fn chunk_size(input: &mut impl BufRead) -> Option<u64> {
    let line = block(input, |_, _| true)?;
    match httparse::parse_chunk_size(&line).ok()? {
        httparse::Status::Complete((read, size))
            if read == line.len() && line.ends_with(b"\r\n") =>
        {
            Some(size)
        }
        _ => None,
    }
}

fn trailers(input: &mut impl BufRead) -> Option<()> {
    let lines = block(input, |_, last| last == 2)?;
    httparse::parse_headers(&lines, &mut [httparse::EMPTY_HEADER; 100])
        .ok()?
        .is_complete()
        .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fmt::Write as _;

    #[test]
    fn partial_and_ambiguous_bodies_are_never_successes() {
        for raw in [
            "HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{}",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\n{}",
        ] {
            assert!(Reply::read(raw.as_bytes(), 1024).is_none(), "{raw:?}");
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
        let reply = Reply::read(raw.as_bytes(), 1024).unwrap();
        assert_eq!(reply.frames(), vec![json!({"id":1,"result":{}})]);
        assert!(Reply::read(raw.as_bytes(), 16).is_none());
    }
}
