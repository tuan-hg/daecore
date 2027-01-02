//! JSON-RPC framing and the host-facing view of the sessionless service.
use crate::{http, launch::Launch, wire::*};
use serde_json::{Value, json};

pub fn id_ok(v: &Value) -> bool {
    v.is_string() || v.is_i64() || v.is_u64()
}
pub fn result(id: &Value, value: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":value})
}
/// An error with the fields that every refusal of Daecore carries. `fields` is the contract's text for its cause.
fn refused(id: &Value, number: i32, message: &str, fields: &str) -> Value {
    let data: Value = serde_json::from_str(fields).unwrap();
    json!({"jsonrpc":"2.0","id":id,"error":{"code":number,"message":message,"data":data}})
}

/// The answer to a request that went out and got no usable reply. A tool call may have run.
pub fn not_answered(request: &Value) -> Value {
    let call = &request["params"];
    let runs_again =
        call["name"] == RUNS_AGAIN_TOOL && !call["arguments"][RUNS_AGAIN_ARGUMENT].is_null();
    let (message, fields) = if runs_again {
        (
            "Daecore did not answer in time, so this call may or may not have run; inspect the memory before you repeat it.",
            NOT_ANSWERED_RUNS_AGAIN,
        )
    } else {
        (
            "Daecore did not answer in time, so this call may not have run; retry it.",
            NOT_ANSWERED,
        )
    };
    let mut answer = refused(&request["id"], -32000, message, fields);
    if request["method"] == "tools/call" {
        answer["error"]["data"]["unconfirmed"] = json!(true)
    }
    answer
}

/// Why a request never left. `opening` is a program's first request, which asks for its tools.
pub fn not_sent(id: &Value, launch: &Launch, opening: bool) -> Value {
    if !launch.enabled() {
        return refused(id, -32000, &format!("{TURNED_OFF_NOTICE}."), TURNED_OFF);
    }
    let (fields, message) = match (launch.updating(), opening) {
        (true, true) => (
            MAINTENANCE_ACTIVE,
            "Daecore is updating; connect again when the update has finished.",
        ),
        (true, false) => (
            MAINTENANCE_ACTIVE,
            "Daecore is updating, so this call did not run; retry it when the update has finished.",
        ),
        (false, true) => (
            NOT_READY,
            "Daecore did not start; run `daecore doctor` to see why, then connect again.",
        ),
        (false, false) => (
            NOT_READY,
            "Daecore was not ready in time, so this call did not run; retry it.",
        ),
    };
    let mut answer = refused(id, -32000, message, fields);
    answer["error"]["data"]["retry_after_ms"] = json!(RETRY_AFTER_MS);
    answer
}

pub fn episode() -> Option<String> {
    let mut id = http::random()?;
    id[6] = (id[6] & 15) | 64;
    id[8] = (id[8] & 63) | 128;
    let s = http::hex(&id);
    Some(format!(
        "{}-{}-{}-{}-{}",
        &s[..8],
        &s[8..12],
        &s[12..16],
        &s[16..20],
        &s[20..]
    ))
}
fn object(value: &mut Value) -> &mut serde_json::Map<String, Value> {
    if !value.is_object() {
        *value = json!({})
    }
    value.as_object_mut().unwrap()
}
pub fn stamp(frame: &mut Value, init: &Value, launch: &Launch, episode: &str) {
    let mut info = init["params"]["clientInfo"].clone();
    if !info.is_object() {
        info = json!({"name":"daecore-relay","version":RELAY_PROTOCOL_VERSION.to_string()})
    }
    if let Some(name) = &launch.client {
        info["name"] = json!(name)
    }
    let mut caps = init["params"]["capabilities"].clone();
    if !caps.is_object() {
        caps = json!({})
    }
    let params = object(&mut frame["params"]);
    let meta = object(params.entry("_meta").or_insert(Value::Null));
    if !launch.workspace.is_null() {
        meta.insert(CWD_META_KEY.into(), launch.workspace.clone());
    }
    meta.insert(EPISODE_META_KEY.into(), json!(episode));
    if launch.program {
        meta.insert(PROGRAM_META_KEY.into(), json!(true));
    }
    meta.entry("io.modelcontextprotocol/protocolVersion")
        .or_insert(json!(DAEMON_MCP_PROTOCOL_VERSION));
    meta.entry("io.modelcontextprotocol/clientInfo")
        .or_insert(info);
    meta.entry("io.modelcontextprotocol/clientCapabilities")
        .or_insert(caps);
}

pub fn initialize(frame: &Value, discovery: &Value) -> Value {
    let mut caps = json!({"tools":{"listChanged":true}});
    if discovery["capabilities"].get("resources").is_some() {
        caps["resources"] = json!({"listChanged":false,"subscribe":false})
    }
    if discovery["capabilities"].get("prompts").is_some() {
        caps["prompts"] = json!({"listChanged":false})
    }
    let mut info = discovery["_meta"]["io.modelcontextprotocol/serverInfo"].clone();
    if !info.is_object() {
        info = json!({"name":"daecore","version":"0"})
    }
    let version = frame["params"]["protocolVersion"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or(MCP_PROTOCOL_VERSION);
    let mut reply = json!({"protocolVersion":version,"capabilities":caps,"serverInfo":info});
    if discovery["instructions"].is_string() {
        reply["instructions"] = discovery["instructions"].clone()
    }
    result(&frame["id"], reply)
}

/// The answer to a discovery: its result, or else the last error that can belong to it.
pub fn discovered(frames: Vec<Value>, id: &str) -> Option<Value> {
    let mut found = None;
    for frame in frames {
        if frame["id"] == id && frame["result"].is_object() {
            return Some(frame);
        }
        if frame["error"].is_object() && (frame["id"] == id || frame["id"].is_null()) {
            found = Some(frame)
        }
    }
    found
}

/// The answer to a request that the discovery already settles, so that nothing is sent for it.
pub fn settled(frame: &Value, discovery: &Value) -> Option<Value> {
    let id = &frame["id"];
    let refusal = &discovery["error"];
    if refusal["code"] == -32601 {
        return Some(unsupported(
            id,
            "answered server/discover with method-not-found",
        ));
    }
    if refusal.is_object() && discovery["id"].is_null() {
        return Some(unsupported(
            id,
            "answered server/discover with an uncorrelated error",
        ));
    }
    match frame["method"].as_str() {
        Some("initialize") if discovery["result"].is_object() => {
            Some(initialize(frame, &discovery["result"]))
        }
        Some("initialize") => Some(json!({"jsonrpc":"2.0","id":id,"error":refusal})),
        Some("ping") => Some(result(id, json!({}))),
        _ => unsendable(frame),
    }
}

fn unsendable(frame: &Value) -> Option<Value> {
    http::name(frame).filter(|name| !http::printable(name))?;
    let key = if frame["method"] == "resources/read" {
        "uri"
    } else {
        "name"
    };
    let mut answer = refused(
        &frame["id"],
        -32602,
        &format!(
            "request '{key}' value contains characters that cannot be sent as an HTTP header (Mcp-Name); the call cannot succeed as issued"
        ),
        INVALID_REQUEST,
    );
    answer["error"]["data"]["field"] = json!(key);
    Some(answer)
}

pub fn subscription(id: &Value, honor: bool) -> Value {
    let notifications = if honor {
        json!({"toolsListChanged":true})
    } else {
        json!({})
    };
    json!({"jsonrpc":"2.0","method":"notifications/subscriptions/acknowledged",
        "params":{"_meta":{(SUBSCRIPTION_META_KEY):id},"notifications":notifications}})
}
pub fn changed(stream: Option<&Value>) -> Value {
    let mut v = json!({"jsonrpc":"2.0","method":"notifications/tools/list_changed"});
    if let Some(id) = stream {
        v["params"] = json!({"_meta":{(SUBSCRIPTION_META_KEY):id}})
    }
    v
}

pub fn unsupported(id: &Value, reason: &str) -> Value {
    refused(
        id,
        -32001,
        &format!(
            "The program on Daecore's port is not a Daecore this connection can use (it {reason}); stop it, then run `daecore restart`."
        ),
        WRONG_SERVICE,
    )
}
pub fn correlated(request: &Value, frames: Vec<Value>) -> Vec<Value> {
    let mut answered = false;
    let mut replies = vec![];
    for mut response in frames {
        if !response["method"].is_null() && response["id"].is_null() {
            replies.push(response);
        } else if !answered && response["id"] == request["id"] {
            if request["method"] == "server/discover"
                && response["result"]["capabilities"]["tools"].is_object()
            {
                response["result"]["capabilities"]["tools"]["listChanged"] = json!(true);
            }
            answered = true;
            replies.push(response)
        }
    }
    if !answered {
        replies.push(not_answered(request))
    }
    replies
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_discovery_ends_with_its_result_or_the_last_error_that_can_be_its_own() {
        let failed = |id: Value, code: i32| json!({"id": id, "error": {"code": code}});
        let errors = vec![
            failed(json!("probe"), -1),
            failed(Value::Null, -2),
            failed(json!("other"), -3),
        ];
        assert_eq!(discovered(errors.clone(), "probe"), Some(errors[1].clone()));
        let found = result(&json!("probe"), json!({}));
        let mut answered = errors;
        answered.insert(1, found.clone());
        assert_eq!(discovered(answered, "probe"), Some(found));
        assert_eq!(discovered(vec![failed(json!("other"), -3)], "probe"), None);
    }
}
