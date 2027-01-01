use super::*;
use crate::storage::quota::UsagePlan;

fn base() -> Value {
    json!({
        "request_id": Uuid::new_v4(),
        "messages":[{"role":"user","content":"Read the fixture"}],
        "web_search":true,
        "tool_protocol":{"version":1,"tools":[{
            "name":"device_read","description":"Read a fixture",
            "parameters":{"type":"object","properties":{"label":{"type":"string"}},
                "required":["label"],"additionalProperties":false}
        }]}
    })
}

fn body() -> Value {
    json!({"messages":[{"role":"system","content":"System"},{"role":"user","content":"Read the fixture"}]})
}

fn fragment(index: u64, id: &str, name: &str, args: &str) -> Value {
    json!({"index":index,"id":id,"type":"function","function":{"name":name,"arguments":args}})
}

fn assemble(calls: &[Value]) -> Assembly {
    let mut a = Assembly::default();
    a.push(&json!({"choices":[{"delta":{"tool_calls":calls},"finish_reason":"tool_calls"}]}))
        .unwrap();
    a
}

#[tokio::test]
async fn mixed_batch_keeps_model_order_and_binds_the_original_request() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let rt = Runtime::new(
        Some(&SecretString::from("fixture")),
        Some(&SecretString::from("context-fixture")),
    )
    .unwrap();
    let mut base = base();
    let mut request: ChatRequest = serde_json::from_value(base.clone()).unwrap();
    let mut first = body();
    assert!(matches!(
        request.apply_options(UsagePlan::Free, &mut first),
        Err(ApiError::Forbidden)
    ));
    request.apply_options(UsagePlan::Pro, &mut first).unwrap();
    let mut round = rt.begin("alice", &request, &mut first).unwrap().unwrap();
    assert_eq!(first["tools"][1]["function"]["name"], SEARCH);
    assert!(rt.begin("alice", &request, &mut body()).is_err());
    let mut assembly = Assembly::default();
    assembly
        .push(
            &json!({"choices":[{"delta":{"reasoning_content":"plan","tool_calls":[
                fragment(0,"dev","device_",r#"{"label":"#),
                fragment(1,"web","web_search",r#"{"query":"brave"}"#)
            ]}}]}),
        )
        .unwrap();
    assembly
        .push(&json!({"choices":[{"delta":{"tool_calls":[
        {"index":0,"function":{"name":"read","arguments":"\"sample\"}"}}
    ]},"finish_reason":"tool_calls"}]}))
        .unwrap();
    let calls = Runtime::prepare(&mut round, &request, assembly, 42).unwrap();
    assert!(calls[1].server());
    assert_eq!(calls[1].progress()["query"], "brave");
    let result = result_message("web", &json!({"results":[]}));
    round.record(result.clone()).unwrap();
    assert!(round.record(result).is_err());
    let next = rt.pause("alice", request.request_id, round, calls).unwrap();
    assert_eq!(next["calls"].as_array().unwrap().len(), 1);
    assert_eq!(next["calls"][0]["arguments"]["label"], "sample");
    base["tool_protocol"]["resume"] = json!({"token":next["token"],"results":[
        {"id":"dev","status":"denied","output":""}
    ]});
    request = serde_json::from_value(base.clone()).unwrap();
    assert!(rt.begin("bob", &request, &mut body()).is_err());
    for (field, value) in [
        ("/messages/0/content", "changed"),
        ("/tool_protocol/tools/0/name", "device_other"),
        ("/tool_protocol/resume/results/0/id", "web"),
        ("/tool_protocol/resume/results/0/output", "smuggled"),
    ] {
        let mut changed = base.clone();
        *changed.pointer_mut(field).unwrap() = json!(value);
        assert!(
            rt.begin(
                "alice",
                &serde_json::from_value(changed).unwrap(),
                &mut body()
            )
            .is_err()
        );
    }
    let mut follow = body();
    let resumed = rt.begin("alice", &request, &mut follow).unwrap().unwrap();
    assert_eq!(resumed.tokens, 42);
    assert!(follow.get("tools").is_none());
    assert_eq!(follow["messages"][2]["reasoning_content"], "plan");
    assert_eq!(follow["messages"][3]["tool_call_id"], "dev");
    assert_eq!(follow["messages"][4]["tool_call_id"], "web");
    assert!(rt.begin("alice", &request, &mut body()).is_err());
}

#[tokio::test]
async fn disabled_brave_and_invalid_definitions_fail_before_inference() {
    let rt = Runtime::new(None, None).unwrap();
    let mut v = base();
    let attempt = |v: &Value| {
        rt.begin(
            "alice",
            &serde_json::from_value(v.clone()).unwrap(),
            &mut body(),
        )
    };
    assert!(matches!(attempt(&v), Err(ApiError::Unavailable)));
    v["web_search"] = json!(false);
    v["tool_protocol"]["tools"][0]["name"] = json!("web_search");
    assert!(attempt(&v).is_err());
    v["tool_protocol"]["tools"][0]["name"] = json!("device_read");
    v["tool_protocol"]["tools"][0]["parameters"]["additionalProperties"] = json!(true);
    assert!(attempt(&v).is_err());
    v["tool_protocol"]["tools"][0]["parameters"]["additionalProperties"] = json!(false);
    assert!(attempt(&v).is_ok());
}

#[test]
fn rejects_tool_injection_bad_arguments_and_excessive_rounds() {
    let mut request: ChatRequest = serde_json::from_value(base()).unwrap();
    let call = fragment(0, "id", SEARCH, r#"{"query":"ok"}"#);
    let mut state = Round::default();
    for invalid in [
        fragment(0, "id", "shell", "{}"),
        fragment(0, "id", "device_read", r#"{"label":1}"#),
        fragment(0, "id", SEARCH, r#"{"query":"bad","url":"file:///"}"#),
        fragment(1, "id", SEARCH, r#"{"query":"ok"}"#),
        fragment(0, "id", SEARCH, "{"),
    ] {
        assert!(
            Runtime::prepare(&mut Round::default(), &request, assemble(&[invalid]), 1).is_err()
        );
    }
    let one = || assemble(std::slice::from_ref(&call));
    request.web_search = false;
    assert!(Runtime::prepare(&mut Round::default(), &request, one(), 1).is_err());
    request.web_search = true;
    Runtime::prepare(&mut state, &request, one(), 1).unwrap();
    assert!(Runtime::prepare(&mut state, &request, one(), 1).is_err());
    state.seen.clear();
    state.rounds = MAX_ROUNDS - 1;
    assert!(Runtime::prepare(&mut state, &request, one(), 1).is_err());
    let mut missing = Assembly::default();
    assert!(
        missing
            .push(&json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}))
            .is_err()
    );
}

#[test]
fn unused_tickets_expire_and_replays_remain_blocked() {
    let mut ledger = Ledger::default();
    let key = ("alice".to_owned(), Uuid::new_v4());
    let state = ledger.enter(key.clone(), [0; 32], None).unwrap();
    let token = ledger.pause(&key, state).unwrap();
    ledger.prune(Instant::now() + TTL);
    assert!(
        ledger
            .enter(
                key.clone(),
                [0; 32],
                Some(&Resume {
                    token,
                    results: vec![]
                })
            )
            .is_err()
    );
    assert!(ledger.enter(key, [0; 32], None).is_err());
}

#[tokio::test]
async fn server_only_round_auto_resumes_with_no_client_results() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let rt = Runtime::new(
        Some(&SecretString::from("fixture")),
        Some(&SecretString::from("context-fixture")),
    )
    .unwrap();
    let mut v = base();
    v["tool_protocol"]["tools"] = json!([]);
    let request: ChatRequest = serde_json::from_value(v.clone()).unwrap();
    let mut state = rt.begin("alice", &request, &mut body()).unwrap().unwrap();
    let calls = Runtime::prepare(
        &mut state,
        &request,
        assemble(&[fragment(0, "source", SEARCH, r#"{"query":"Rome"}"#)]),
        16,
    )
    .unwrap();
    state
        .record_web(calls[0].result(Some(vec![]), &json!({"results":[{"title":"Site"}]})))
        .unwrap();
    let next = rt.pause("alice", request.request_id, state, calls).unwrap();
    assert_eq!(next["calls"], json!([]));
    v["tool_protocol"]["resume"] = json!({"token":next["token"],"results":[]});
    let mut messages = body();
    let follow = serde_json::from_value(v).unwrap();
    let state = rt.begin("alice", &follow, &mut messages).unwrap().unwrap();
    assert_eq!(state.rounds, 1);
    assert_eq!(messages["messages"][3]["role"], "tool");
    assert_eq!(
        messages["messages"][3]["content"],
        r#"{"results":[{"title":"Site"}]}"#
    );
    assert_eq!(messages["tools"][0]["function"]["name"], SEARCH);
}

#[test]
fn expired_turns_cannot_start_new_searches() {
    let mut state = Round {
        deadline: Some(Instant::now()),
        ..Round::default()
    };
    let request = serde_json::from_value(base()).unwrap();
    assert!(
        Runtime::prepare(
            &mut state,
            &request,
            assemble(&[fragment(0, "source", SEARCH, r#"{"query":"Rome"}"#)]),
            16
        )
        .is_err()
    );
}

#[tokio::test]
async fn web_tools_require_both_keys_and_web_opt_in() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let key = SecretString::from("fixture");
    let input: ChatRequest = serde_json::from_value(base()).unwrap();
    for keys in [(Some(&key), None), (None, Some(&key)), (None, None)] {
        let rt = Runtime::new(keys.0, keys.1).unwrap();
        assert!(matches!(
            rt.begin("a", &input, &mut body()),
            Err(ApiError::Unavailable)
        ));
    }
    let rt = Runtime::new(Some(&key), Some(&key)).unwrap();
    let mut request = body();
    rt.begin("a", &input, &mut request).unwrap();
    let functions = &request["tools"];
    assert_eq!(functions[1]["function"]["name"], SEARCH);
    assert_eq!(functions[2]["function"]["name"], FETCH);
    assert_eq!(
        functions[2]["function"]["parameters"]["properties"]["urls"]["maxItems"],
        20
    );
    let mut off = input;
    off.web_search = false;
    rt.begin("b", &off, &mut request).unwrap();
    assert_eq!(request["tools"].as_array().unwrap().len(), 1);
    let args = json!({"urls":["https://example.org/"]});
    assert!(
        Runtime::prepare(
            &mut Round::default(),
            &off,
            assemble(&[fragment(0, "f", FETCH, &args.to_string())]),
            1
        )
        .is_err()
    );
}

#[test]
fn page_call_validates_limits_and_uses_only_user_links_or_prior_search_results() {
    let mut data = base();
    data["messages"][0]["content"] =
        json!("Read [the article](https://example.org/article) and https://example.net/");
    let input = serde_json::from_value(data).unwrap();
    let make = |args: &Value| assemble(&[fragment(0, "f", FETCH, &args.to_string())]);
    for args in [
        json!({"urls":[]}),
        json!({"urls":[null]}),
        json!({"urls":"https://example.org"}),
        json!({"urls":["https://example.org"],"headers":{}}),
        json!({"urls":vec!["https://example.org";21]}),
    ] {
        assert!(Runtime::prepare(&mut Round::default(), &input, make(&args), 1).is_err());
    }
    let mut state = Round::default();
    let args = json!({"urls":vec!["https://example.org/article";20]});
    let calls = Runtime::prepare(&mut state, &input, make(&args), 1).unwrap();
    assert!(calls[0].server());
    assert_eq!(
        context::targets(&calls[0].arguments, &state.allowed_urls),
        vec!["https://example.org/article"]
    );
    assert!(state.allowed_urls.contains("https://example.net/"));
}

#[tokio::test]
async fn search_then_fetch_preserves_private_markdown_only_in_bound_continuation() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let key = SecretString::from("fixture");
    let rt = Runtime::new(Some(&key), Some(&key)).unwrap();
    let mut data = base();
    let input: ChatRequest = serde_json::from_value(data.clone()).unwrap();
    let mut state = rt.begin("a", &input, &mut body()).unwrap().unwrap();
    let search = Runtime::prepare(
        &mut state,
        &input,
        assemble(&[fragment(0, "s", SEARCH, r#"{"query":"Rome"}"#)]),
        1,
    )
    .unwrap();
    let url = "https://example.org/rome";
    let link = json!({"url":url,"title":"Rome"});
    let result = search[0].result(Some(vec![link.clone()]), &json!({"results":[link]}));
    assert_eq!(result.search_charge(), 1);
    state.record_web(result).unwrap();
    let next = rt.pause("a", input.request_id, state, search).unwrap();
    data["tool_protocol"]["resume"] = json!({"token":next["token"],"results":[]});
    let input: ChatRequest = serde_json::from_value(data.clone()).unwrap();
    let mut state = rt.begin("a", &input, &mut body()).unwrap().unwrap();
    let args = json!({"urls":[url,"https://other.example/"]});
    let calls = Runtime::prepare(
        &mut state,
        &input,
        assemble(&[fragment(0, "f", FETCH, &args.to_string())]),
        1,
    )
    .unwrap();
    assert_eq!(
        context::targets(&calls[0].arguments, &state.allowed_urls),
        vec![url]
    );
    assert_eq!(
        calls[0].progress(),
        json!({"id":"f","name":"page_fetch","status":"running"})
    );
    let page = context::parse(url,&json!({"markdown":{"success":true,"data":"# Private fixture"},"metadata":{"title":"Rome"}})).unwrap();
    let result = calls[0].pages(vec![page], 1000);
    assert_eq!(result.search_charge(), 0);
    let activity = state.record_web(result).unwrap();
    assert_eq!(
        activity,
        json!({"id":"f","name":FETCH,"status":"completed","sources":[link]})
    );
    let next = rt.pause("a", input.request_id, state, calls).unwrap();
    assert_eq!(next["calls"], json!([]));
    assert!(!next.to_string().contains("Private fixture"));
    data["tool_protocol"]["resume"] = json!({"token":next["token"],"results":[]});
    let mut forwarded = body();
    let input = serde_json::from_value(data).unwrap();
    rt.begin("a", &input, &mut forwarded).unwrap();
    assert!(
        forwarded["messages"][5]["content"]
            .as_str()
            .unwrap()
            .contains("# Private fixture")
    );
}
