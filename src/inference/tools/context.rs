//! Page contents stay in the model's in-memory continuation. Only the original
//! public URL and a short title are included in client source events.
use super::super::{
    request::{ChatRequest, ClientChatContent, ClientChatContentPart, ClientChatRole},
    upstream::bounded_body,
};
use crate::api::web::policy::normalize_host;
use anyhow::{Context, Result, ensure};
use futures_util::{StreamExt, stream};
use reqwest::{Client, Url, header::HeaderValue, redirect};
use secrecy::{ExposeSecret, SecretString};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::HashSet, time::Duration};
use tokio::{
    sync::Semaphore,
    time::{Instant, timeout_at},
};

pub(super) const MAX_URLS: usize = 20;
pub(super) const MAX_URL_BYTES: usize = 2048;
const MAX_CHARS: usize = 50_000;
const MAX_RESPONSE: usize = 2 * 1024 * 1024;
const PARALLEL: usize = 4;
const ENDPOINT: &str = "https://api.context.dev/v1/web/scrape";

pub(super) struct Fetch {
    client: Client,
    authorization: HeaderValue,
    slots: Semaphore,
}

#[derive(Serialize)]
pub(super) struct Page {
    pub url: String,
    pub title: String,
    markdown: String,
    truncated: bool,
}

pub(super) fn valid_arguments(args: &Value) -> bool {
    args.as_object().is_some_and(|o| o.len() == 1)
        && args["urls"].as_array().is_some_and(|urls| {
            (1..=MAX_URLS).contains(&urls.len())
                && urls.iter().all(|v| {
                    v.as_str()
                        .is_some_and(|s| !s.is_empty() && s.len() <= MAX_URL_BYTES)
                })
        })
}

// Only the fixed Context endpoint is contacted by Ada. Do not send fragments,
// signed links, embedded credentials or non-public destinations to the provider.
pub(super) fn public_url(raw: &str) -> Option<String> {
    if raw.len() > MAX_URL_BYTES
        || raw.contains('\\')
        || raw.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return None;
    }
    let mut url = Url::parse(raw).ok()?;
    let host = url.domain()?;
    if !matches!(url.scheme(), "http" | "https")
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || normalize_host(host).as_deref() != Some(host)
        || url.query_pairs().any(|(key, _)| {
            let lower = key.to_ascii_lowercase();
            matches!(
                lower.as_str(),
                "key"
                    | "auth"
                    | "password"
                    | "sig"
                    | "code"
                    | "session"
                    | "apikey"
                    | "api_key"
                    | "api-key"
            ) || lower.contains("token")
                || lower.contains("signature")
                || lower.contains("credential")
        })
    {
        return None;
    }
    url.set_fragment(None);
    (url.as_str().len() <= MAX_URL_BYTES).then(|| url.into())
}

// Bind fetches to links in this turn. Generated URLs, including arbitrary
// links embedded in untrusted page content, cannot become outbound requests.
pub(super) fn allow_user_links(input: &ChatRequest, allowed: &mut HashSet<String>) {
    let Some(last) = input
        .messages
        .last()
        .filter(|m| matches!(m.role, ClientChatRole::User))
    else {
        return;
    };
    let mut collect = |text: &str| {
        for token in
            text.split(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '\'' | '`'))
        {
            if allowed.len() >= 100 {
                break;
            }
            let value = token.split_once("](").map_or(token, |(_, link)| link);
            let value = value
                .trim_start_matches(['(', '['])
                .trim_end_matches(['.', ',', ';', '!', ']']);
            let value = if value.ends_with(')') && !value.contains('(') {
                &value[..value.len() - 1]
            } else {
                value
            };
            if let Some(url) = public_url(value) {
                allowed.insert(url);
            }
        }
    };
    match &last.content {
        ClientChatContent::Text(text) => collect(text),
        ClientChatContent::Parts(parts) => {
            for part in parts {
                if let ClientChatContentPart::Text { text } = part {
                    collect(text);
                }
            }
        }
    }
}

pub(super) fn targets(args: &Value, allowed: &HashSet<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    args["urls"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| public_url(v.as_str()?))
        .filter(|url| allowed.contains(url) && seen.insert(url.clone()))
        .collect()
}

impl Fetch {
    pub fn new(key: &SecretString) -> Result<Self> {
        let mut authorization = HeaderValue::from_str(&format!("Bearer {}", key.expose_secret()))?;
        authorization.set_sensitive(true);
        Ok(Self {
            client: Client::builder()
                .https_only(true)
                .no_proxy()
                .redirect(redirect::Policy::none())
                .retry(reqwest::retry::never())
                .connect_timeout(Duration::from_secs(3))
                .timeout(Duration::from_secs(15))
                .build()?,
            authorization,
            slots: Semaphore::new(PARALLEL),
        })
    }

    fn request(&self, url: &str) -> reqwest::RequestBuilder {
        self.client
            .post(ENDPOINT)
            .header(reqwest::header::AUTHORIZATION, self.authorization.clone())
            .json(&json!({
                "url":url,
                "formats":{"markdown":true},
                "sharedParams":{"mainContentOnly":true},
                "timeoutOpts":{"milliseconds":12000,"behavior":"fail"}
            }))
    }

    async fn read(&self, url: &str) -> Result<Page> {
        let _slot = self.slots.acquire().await?;
        Self::decode(url, self.request(url).send().await?).await
    }

    async fn decode(url: &str, response: reqwest::Response) -> Result<Page> {
        ensure!(
            response.status() == reqwest::StatusCode::OK,
            "page unavailable"
        );
        let body = bounded_body(response, MAX_RESPONSE).await?;
        parse(url, &serde_json::from_slice(&body)?)
    }

    pub async fn run(&self, urls: Vec<String>) -> Vec<Page> {
        let deadline = Instant::now() + Duration::from_secs(45);
        stream::iter(urls.into_iter().map(|url| async move {
            if Instant::now() >= deadline {
                return None;
            }
            timeout_at(deadline, self.read(&url)).await.ok()?.ok()
        }))
        .buffered(PARALLEL)
        .filter_map(async |page| page)
        .collect()
        .await
    }
}

pub(super) fn parse(url: &str, body: &Value) -> Result<Page> {
    let markdown = &body["markdown"];
    ensure!(markdown["success"] == true, "extraction failed");
    let text = markdown["data"].as_str().context("missing page")?.trim();
    ensure!(!text.is_empty(), "empty page");
    let title = body["metadata"]["title"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| url.split('/').nth(2).unwrap_or(url));
    let end = text
        .char_indices()
        .nth(MAX_CHARS)
        .map_or(text.len(), |(i, _)| i);
    Ok(Page {
        url: url.into(),
        title: title.chars().take(240).collect(),
        markdown: text[..end].into(),
        truncated: end < text.len(),
    })
}

impl Page {
    // The tool JSON is itself encoded as a string in the messages array.
    // Count both layers of escaping without cutting a UTF-8 code point.
    pub fn fit(&mut self, mut bytes: usize) {
        for (i, c) in self.markdown.char_indices() {
            let size = match c {
                '"' | '\\' => 4,
                '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 3,
                '\0'..='\u{1f}' => 7,
                _ => c.len_utf8(),
            };
            if bytes < size {
                self.markdown.truncate(i);
                self.truncated = true;
                return;
            }
            bytes -= size;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "https://example.org/article";

    #[tokio::test]
    async fn standard_scrape_sends_only_one_url_and_fixed_options() {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let fetch = Fetch::new(&SecretString::from("fixture")).unwrap();
        let request = fetch.request(URL).build().unwrap();
        assert_eq!(request.url().as_str(), ENDPOINT);
        assert_eq!(request.method(), reqwest::Method::POST);
        let auth = &request.headers()[reqwest::header::AUTHORIZATION];
        assert_eq!(auth, "Bearer fixture");
        assert!(auth.is_sensitive());
        let data = request.body().unwrap().as_bytes().unwrap();
        let sent: Value = serde_json::from_slice(data).unwrap();
        assert_eq!(
            sent,
            json!({
                "url": URL, "formats":{"markdown":true}, "sharedParams":{"mainContentOnly":true},
                "timeoutOpts":{"milliseconds":12000,"behavior":"fail"}
            })
        );
        let response = |status, bytes: Vec<u8>| {
            axum::http::Response::builder()
                .status(status)
                .body(reqwest::Body::from(bytes))
                .unwrap()
                .into()
        };
        let valid =
            json!({"markdown":{"success":true,"data":"# Article"},"metadata":{"title":"Article"}});
        let page = Fetch::decode(URL, response(200, valid.to_string().into_bytes()))
            .await
            .unwrap();
        assert_eq!(
            (page.title.as_str(), page.markdown.as_str()),
            ("Article", "# Article")
        );
        assert!(!page.truncated);
        assert!(
            Fetch::decode(URL, response(302, valid.to_string().into_bytes()))
                .await
                .is_err()
        );
        assert!(
            Fetch::decode(URL, response(200, vec![b' '; MAX_RESPONSE + 1]))
                .await
                .is_err()
        );
        for malformed in [
            json!({"success":true}),
            json!({"markdown":{"success":false,"data":"error"}}),
            json!({"markdown":{"success":true,"data":"  "}}),
        ] {
            assert!(parse(URL, &malformed).is_err());
        }
    }

    #[test]
    fn text_limit_counts_unicode_and_context_limit_counts_json_escaping() {
        let text = "🍎".repeat(50_001);
        let mut page = parse(URL, &json!({"markdown":{"success":true,"data":text}})).unwrap();
        assert_eq!(page.markdown.chars().count(), 50_000);
        assert!(page.truncated);
        page.fit(7);
        assert_eq!(page.markdown, "🍎");
        let text = "a\n\t\"🍎\\b".repeat(500);
        let mut page = parse(URL, &json!({"markdown":{"success":true,"data":text}})).unwrap();
        page.fit(1024);
        let encoded = json!(json!(page.markdown).to_string()).to_string();
        assert!(page.truncated && encoded.len() <= 1030);
    }

    #[test]
    fn public_links_only_and_no_new_outbound_parameters() {
        for raw in [
            "file:///etc/hosts",
            "http://127.1",
            "http://0x7f000001",
            "http://[::1]/",
            "http://metadata.google.internal/",
            "http://169.254.169.254/",
            "https://foo.local/",
            "https://example.com:8443/",
            "https://user:pass@example.org/",
            "https://example.org/?access_token=secret",
            "https://example.org/?X-Amz-Signature=secret",
            "https://example.org/?%61pi_key=secret",
            "https://example.org/\n",
        ] {
            assert!(public_url(raw).is_none(), "{raw}");
        }
        let allowed = HashSet::from([URL.to_owned()]);
        let args = json!({"urls":[URL,format!("{URL}#private"),format!("{URL}?new=1"),"https://other.example/"]});
        assert_eq!(targets(&args, &allowed), vec![URL]);
    }
}
