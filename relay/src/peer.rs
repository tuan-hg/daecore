//! The running service, as its own published record describes it.
use crate::{custody, wire::*};
use serde_json::{Value, json};
use std::path::Path;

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

impl Peer {
    /// The service at the plan's address. Only an address set by hand may lack a token.
    pub fn published(plan: &Value, explicit: bool) -> Option<Self> {
        let (host, port) = address(plan)?;
        let path = Path::new(plan["home"].as_str()?).join(PIDFILE_NAME);
        let record = Record(serde_json::from_slice(&custody::read(&path, plan)?).ok()?);
        if !record.is_at(host, port) || plan["tls"] != true {
            return None;
        }
        let token = record.token().map(str::to_owned);
        if token.is_none() && !explicit {
            return None;
        }
        let pid = record.pid();
        Some(Self {
            host: host.into(),
            port,
            route: plan["route"].as_str()?.into(),
            pin: record.pin()?.into(),
            token,
            pid,
            generation: json!([
                host,
                port,
                pid,
                record.0["started_at"],
                record.0["runtime_fingerprint"]
            ]),
            running: record.state() == PIDFILE_STATE_RUNNING,
        })
    }
}

pub fn address(plan: &Value) -> Option<(&str, u16)> {
    Some((
        plan["host"].as_str()?,
        plan["port"].as_u64()?.try_into().ok()?,
    ))
}

struct Record(Value);

impl Record {
    fn text(&self, key: &str) -> Option<&str> {
        self.0[key].as_str().filter(|v| !v.is_empty())
    }

    fn number(&self, key: &str) -> Option<u64> {
        let value = &self.0[key];
        value.as_u64().or_else(|| value.as_str()?.parse().ok())
    }

    fn is_at(&self, host: &str, port: u16) -> bool {
        let norm = |h: &str| {
            h.trim()
                .trim_matches(['[', ']'])
                .trim_end_matches('.')
                .to_lowercase()
        };
        self.0["schema"] == PIDFILE_SCHEMA
            && self.0["host"].as_str().map(norm) == Some(norm(host))
            && self.number("port") == Some(port.into())
    }

    fn pin(&self) -> Option<&str> {
        self.text("tls_certificate").filter(|pin| pin.len() <= 8192)
    }

    fn state(&self) -> &str {
        self.text("state").unwrap_or(PIDFILE_STATE_RUNNING)
    }

    fn pid(&self) -> Option<u64> {
        self.number("pid").filter(|pid| *pid != 0)
    }

    /// The secret that proves a ticket, while the service still takes requests.
    fn token(&self) -> Option<&str> {
        self.pid()?;
        let serves = [PIDFILE_STATE_RUNNING, PIDFILE_STATE_DRAINING].contains(&self.state());
        self.text("attach_token")
            .filter(|token| serves && token.is_ascii())
    }
}
