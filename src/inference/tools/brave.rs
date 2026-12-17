//! Only the search query and fixed options cross this boundary. Never fetch
//! result URLs here, forward client headers or expose HTTP errors to the model.
use super::super::upstream::bounded_body;
use anyhow::{Context, Result, ensure};
use reqwest::{Client, Url, header::HeaderValue, redirect};
use secrecy::{ExposeSecret, SecretString};
use serde::Serialize;
use serde_json::Value;
use std::{collections::HashSet, time::Duration};

pub(super) struct Search {
    client: Client,
    key: HeaderValue,
}

#[derive(Serialize)]
pub(super) struct Source {
    pub url: String,
    pub title: String,
    pub snippet: String,
}

impl Search {
    pub fn new(key: &SecretString) -> Result<Self> {
        let mut key = HeaderValue::from_str(key.expose_secret())?;
        key.set_sensitive(true);
        Ok(Self {
            client: Client::builder()
                .https_only(true)
                .no_proxy()
                .redirect(redirect::Policy::none())
                .retry(reqwest::retry::never())
                .connect_timeout(Duration::from_secs(3))
                .timeout(Duration::from_secs(10))
                .build()?,
            key,
        })
    }

    pub async fn run(&self, query: &str) -> Result<Vec<Source>> {
        let response = self
            .client
            .get("https://api.search.brave.com/res/v1/web/search")
            .header("X-Subscription-Token", self.key.clone())
            .header("Accept", "application/json")
            .query(&[
                ("q", query),
                ("count", "6"),
                ("text_decorations", "false"),
                ("result_filter", "web"),
            ])
            .send()
            .await
            .map_err(|_| anyhow::anyhow!("search unavailable"))?;
        ensure!(response.status().is_success(), "search rejected");
        let body = bounded_body(response, 2 * 1024 * 1024).await?;
        sources(&serde_json::from_slice(&body)?)
    }
}

fn sources(body: &Value) -> Result<Vec<Source>> {
    ensure!(body.get("error").is_none(), "search failed");
    if body.get("web").is_none() && body["query"].is_object() {
        return Ok(vec![]);
    }
    let entries = body
        .pointer("/web/results")
        .and_then(Value::as_array)
        .context("invalid search results")?;
    let mut seen = HashSet::new();
    Ok(entries
        .iter()
        .filter_map(|entry| {
            let url = Url::parse(entry["url"].as_str()?).ok()?;
            if !matches!(url.scheme(), "http" | "https")
                || !url.username().is_empty()
                || url.password().is_some()
                || url.as_str().len() > 2048
                || !seen.insert(url.clone())
            {
                return None;
            }
            let title = entry["title"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(url.host_str()?);
            Some(Source {
                title: title.chars().take(240).collect(),
                url: url.into(),
                snippet: entry["description"]
                    .as_str()
                    .unwrap_or("")
                    .chars()
                    .take(700)
                    .collect(),
            })
        })
        .take(6)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn rejects_unsafe_links_and_duplicates() {
        let body = json!({"web":{"results":[
            {"url":"javascript:alert(1)"},{"url":"https://name:pass@example.org/"},
            {"url":"https://example.org","title":"Site"},{"url":"https://example.org/"}
        ]}});
        let list = sources(&body).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Site");
        assert!(sources(&json!({"error":"bad response"})).is_err());
    }
}
