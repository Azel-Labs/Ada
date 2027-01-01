//! Streaming deltas are data only. No handler is invoked while assembling them.
use super::{Call, FETCH, MAX_BATCH, Protocol, SEARCH, context};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Definition {
    pub name: String,
    description: String,
    parameters: Parameters,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    #[serde(rename = "type")]
    kind: String,
    properties: BTreeMap<String, Property>,
    required: Vec<String>,
    #[serde(rename = "additionalProperties")]
    additional: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Property {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    description: String,
}

fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

impl Definition {
    pub(super) fn valid(&self) -> bool {
        let p = &self.parameters;
        self.name.starts_with("device_")
            && self.name.len() > "device_".len()
            && identifier(&self.name)
            && (1..=1024).contains(&self.description.len())
            && p.kind == "object"
            && !p.additional
            && p.properties.len() <= 16
            && p.required.len() <= p.properties.len()
            && p.required.iter().collect::<HashSet<_>>().len() == p.required.len()
            && p.required.iter().all(|k| p.properties.contains_key(k))
            && p.properties.iter().all(|(k, v)| {
                identifier(k)
                    && v.description.len() <= 256
                    && matches!(v.kind.as_str(), "string" | "boolean" | "integer" | "number")
            })
    }

    fn accepts(&self, arguments: &Value) -> bool {
        let Some(values) = arguments.as_object() else {
            return false;
        };
        self.parameters
            .required
            .iter()
            .all(|k| values.contains_key(k))
            && values.iter().all(|(k, v)| {
                self.parameters
                    .properties
                    .get(k)
                    .is_some_and(|p| match p.kind.as_str() {
                        "string" => v.is_string(),
                        "boolean" => v.is_boolean(),
                        "integer" => v
                            .as_i64()
                            .is_some_and(|n| n.unsigned_abs() <= 9_007_199_254_740_991),
                        "number" => v.is_number(),
                        _ => false,
                    })
            })
    }
}

impl Protocol {
    pub(super) fn definitions(&self, web: bool) -> Vec<Value> {
        let mut tools: Vec<_> = self
            .tools
            .iter()
            .map(|t| json!({"type":"function","function":t}))
            .collect();
        if web {
            tools.push(json!({"type":"function","function":{
                "name":SEARCH,"description":"Search the public web with Brave for current information. Use minimal public keywords only. Never include secrets, private identifiers or document contents.",
                "parameters":{"type":"object","properties":{"query":{"type":"string","description":"Public search terms"}},"required":["query"],"additionalProperties":false}
            }}));
            tools.push(json!({"type":"function","function":{
                "name":FETCH,"description":"Read public webpages as Markdown. Use exact URLs supplied by the user or returned by web_search. Select only pages needed to answer the question. Never include secrets, private links or credentials.",
                "parameters":{"type":"object","properties":{"urls":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":context::MAX_URLS}},"required":["urls"],"additionalProperties":false}
            }}));
        }
        tools
    }
}

#[derive(Default)]
struct Fragment {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
pub(crate) struct Assembly {
    calls: BTreeMap<u64, Fragment>,
    content: String,
    reasoning: String,
    finish: bool,
}

fn append(dst: &mut String, v: &Value, max: usize) -> Result<()> {
    if !v.is_null() {
        let s = v.as_str().context("non-string fragment")?;
        ensure!(
            s.len() <= max.saturating_sub(dst.len()),
            "oversize fragment"
        );
        dst.push_str(s);
    }
    Ok(())
}

impl Assembly {
    pub fn push(&mut self, chunk: &Value) -> Result<()> {
        let choice = &chunk["choices"][0];
        let delta = &choice["delta"];
        ensure!(
            delta["nearai_tool_result"].is_null() && delta["function_call"].is_null(),
            "unexpected provider tool"
        );
        append(&mut self.content, &delta["content"], 1024 * 1024)?;
        append(
            &mut self.reasoning,
            &delta["reasoning_content"],
            1024 * 1024,
        )?;
        if !delta["tool_calls"].is_null() {
            for c in delta["tool_calls"]
                .as_array()
                .context("invalid call delta")?
            {
                let index = c["index"].as_u64().context("missing call index")?;
                ensure!(
                    index < MAX_BATCH && (c["type"].is_null() || c["type"] == "function"),
                    "invalid call"
                );
                let f = self.calls.entry(index).or_default();
                if !c["id"].is_null() {
                    ensure!(f.id.is_empty() || c["id"] == f.id, "changed call ID");
                    if f.id.is_empty() {
                        append(&mut f.id, &c["id"], 256)?;
                    }
                }
                append(&mut f.name, &c["function"]["name"], 64)?;
                append(
                    &mut f.arguments,
                    &c["function"]["arguments"],
                    context::MAX_URLS * (context::MAX_URL_BYTES + 16),
                )?;
            }
        }
        if !choice["finish_reason"].is_null() {
            self.finish = choice["finish_reason"] == "tool_calls";
            ensure!(self.finish != self.calls.is_empty(), "call/finish mismatch");
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        protocol: &Protocol,
        web: bool,
        ids: &mut HashSet<String>,
    ) -> Result<(Value, Vec<Call>)> {
        ensure!(self.finish && !self.calls.is_empty(), "incomplete calls");
        let mut calls = Vec::new();
        let mut raw = Vec::new();
        for (i, (index, f)) in (0u64..).zip(self.calls) {
            ensure!(
                i == index
                    && !f.id.trim().is_empty()
                    && !f.id.chars().any(char::is_control)
                    && ids.insert(f.id.clone()),
                "invalid call sequence"
            );
            ensure!(
                f.name == FETCH || f.arguments.len() <= 16_384,
                "oversize arguments"
            );
            let args: Value = serde_json::from_str(&f.arguments)?;
            if f.name == SEARCH {
                let query = args["query"].as_str().context("missing query")?;
                ensure!(
                    web && args.as_object().is_some_and(|o| o.len() == 1)
                        && !query.trim().is_empty()
                        && query.chars().count() <= 600
                        && query.split_whitespace().count() <= 75
                        && !query.chars().any(char::is_control),
                    "invalid web search"
                );
            } else if f.name == FETCH {
                ensure!(web && context::valid_arguments(&args), "invalid page fetch");
            } else {
                ensure!(
                    protocol
                        .tools
                        .iter()
                        .any(|t| t.name == f.name && t.accepts(&args)),
                    "unknown tool or invalid arguments"
                );
            }
            raw.push(json!({"id":f.id,"type":"function","function":{"name":f.name,"arguments":f.arguments}}));
            calls.push(Call {
                id: f.id,
                name: f.name,
                arguments: args,
            });
        }
        let mut message = json!({"role":"assistant","content":self.content,"tool_calls":raw});
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = Value::String(self.reasoning);
        }
        Ok((message, calls))
    }

    pub fn requested(&self) -> bool {
        self.finish
    }
}
