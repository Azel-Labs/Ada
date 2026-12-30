//! Verified inference forwarding and attested TLS enforcement.
pub mod config;
pub(crate) mod error;
pub(crate) mod rate_limit;
pub(crate) mod request;
pub(crate) mod stream;
pub(crate) mod tools;
pub mod upstream;
pub(crate) mod usage;
pub(crate) use stream::UsageMetrics;
pub const GLM_MODEL: &str = "z-ai/glm-5.3-flash";
pub const KIMI_MODEL: &str = "moonshotai/kimi-k3.1-pro";
pub const DEEPSEEK_MODEL: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
