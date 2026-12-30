//! Pluggable semantic judge port (`PassageJudgePort`) plus deterministic offline lexical judge
//! and DNS-pinned, SSRF-hardened brokered HTTP judge adapter
//! (`HttpCredentialBroker::execute_http_pinned_stream` + `RedirectPolicy::DenyAll`).

use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_contracts::{
    CapabilityEpoch, HttpBrokerRequest, LeaseEpoch, NetworkProtocol, PolicyEpoch, RedirectPolicy,
    SecretHandleId,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, PinnedHttpStreamError};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    caps::JUDGE_SECRET_OPERATION,
    error::{
        InsightError, MAX_ERROR_DIAGNOSTIC_BYTES, bounded_usize_to_f64, estimate_tokens,
        sanitize_output_text, truncate_utf8_bytes,
    },
    jfind::lexical::{LexicalPriorRanker, Passage},
};

/// Maximum response bytes accepted from an external brokered judge endpoint (512 KiB).
const MAX_JUDGE_RESPONSE_BYTES: usize = 512 * 1024;

/// Maximum resolved socket addresses pinned on a single outbound judge request.
const MAX_PINNED_ADDRS: usize = 16;

/// Filename candidate presented to [`PassageJudgePort::score_filenames`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeFilenameCandidate {
    /// Stable candidate key returned in [`JudgeScores::probabilities`].
    pub key: String,
    /// Workspace-relative file path.
    pub rel_path: String,
    /// Byte size of the file.
    pub byte_size: u64,
    /// Precomputed lexical prior score.
    pub lexical_score: f64,
}

/// Verbatim passage sketch card presented to [`PassageJudgePort::score_sketches`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeSketchCard {
    /// Stable passage key returned in [`JudgeScores::probabilities`].
    pub key: String,
    /// Workspace-relative file path.
    pub rel_path: String,
    /// Verbatim sketch lines (`<line>: <text>`).
    pub sketch: String,
    /// Precomputed lexical score of the underlying passage.
    pub lexical_score: f64,
}

/// Token and latency accounting returned by one judge call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JudgeUsage {
    /// Estimated or reported input tokens consumed.
    pub input_tokens: u64,
    /// Estimated or reported output tokens produced.
    pub output_tokens: u64,
    /// Wall-clock milliseconds spent waiting on the judge.
    pub elapsed_ms: u64,
}

/// Batch probability scores returned by a [`PassageJudgePort`] call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct JudgeScores {
    /// Map from candidate/passage key to relevance probability in `[0.0, 1.0]`.
    pub probabilities: BTreeMap<String, f64>,
    /// Resource and latency accounting for this batch.
    pub usage: JudgeUsage,
}

/// Declared endpoint- and credential-bound external egress authority required by a
/// [`PassageJudgePort`] that transmits source code outside the local process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JudgeEgressAuthority {
    /// Canonical HTTPS origin (`https://host` or `https://host:port`).
    pub origin: String,
    /// Required transport protocol (always [`NetworkProtocol::Https`]).
    pub protocol: NetworkProtocol,
    /// Required redirect policy (always [`RedirectPolicy::DenyAll`]).
    pub redirect_policy: RedirectPolicy,
    /// Optional opaque credential handle bound to [`Self::origin`].
    pub secret_handle: Option<SecretHandleId>,
    /// Required operation identifier on [`oms_contracts::CapabilitySpec::SecretUse`].
    pub secret_operation: String,
}

/// Async port decoupling `jfind` semantic scoring from provider/network crates (`CS-29`).
#[async_trait]
pub trait PassageJudgePort: Send + Sync {
    /// Declare any external network/credential egress authority required by this judge (`None`
    /// for strictly offline local judges such as [`LexicalFallbackJudge`]).
    fn egress_authority(&self) -> Option<JudgeEgressAuthority> {
        None
    }

    /// Score a shortlist of workspace filenames against `query`.
    async fn score_filenames(
        &self,
        query: &str,
        candidates: &[JudgeFilenameCandidate],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError>;

    /// Score verbatim passage sketches across files for routing to full verification.
    async fn score_sketches(
        &self,
        query: &str,
        sketches: &[JudgeSketchCard],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError>;

    /// Verify full source passages from `rel_path` against `query`.
    async fn verify_passages(
        &self,
        query: &str,
        rel_path: &str,
        passages: &[Passage],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError>;
}

/// Deterministic offline [`PassageJudgePort`] scoring candidates from lexical density without
/// external network calls.
#[derive(Debug, Default, Clone, Copy)]
pub struct LexicalFallbackJudge;

impl LexicalFallbackJudge {
    fn sigmoid_score(raw: f64) -> f64 {
        if raw <= 0.0 || !raw.is_finite() {
            return 0.0;
        }
        (raw / (raw + 2.5)).clamp(0.0, 0.99)
    }
}

#[async_trait]
impl PassageJudgePort for LexicalFallbackJudge {
    async fn score_filenames(
        &self,
        query: &str,
        candidates: &[JudgeFilenameCandidate],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: "jfind filename scoring".to_owned(),
            });
        }
        let keywords = LexicalPriorRanker::extract_keywords(query, &[]);
        let mut probabilities = BTreeMap::new();
        let mut input_tokens = 0u64;
        for candidate in candidates {
            input_tokens = input_tokens
                .saturating_add(u64::try_from(estimate_tokens(&candidate.rel_path)).unwrap_or(0));
            let lower = candidate.rel_path.to_ascii_lowercase();
            let path_hits = keywords
                .iter()
                .filter(|keyword| lower.contains(keyword.as_str()))
                .count();
            let combined = candidate.lexical_score + bounded_usize_to_f64(path_hits) * 1.5;
            probabilities.insert(candidate.key.clone(), Self::sigmoid_score(combined));
        }
        Ok(JudgeScores {
            probabilities,
            usage: JudgeUsage {
                input_tokens,
                output_tokens: u64::try_from(candidates.len()).unwrap_or(0),
                elapsed_ms: 0,
            },
        })
    }

    async fn score_sketches(
        &self,
        query: &str,
        sketches: &[JudgeSketchCard],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: "jfind sketch scoring".to_owned(),
            });
        }
        let keywords = LexicalPriorRanker::extract_keywords(query, &[]);
        let mut probabilities = BTreeMap::new();
        let mut input_tokens = 0u64;
        for card in sketches {
            input_tokens = input_tokens
                .saturating_add(u64::try_from(estimate_tokens(&card.sketch)).unwrap_or(0));
            let lower = card.sketch.to_ascii_lowercase();
            let matched = keywords
                .iter()
                .filter(|keyword| lower.contains(keyword.as_str()))
                .count();
            let score = card.lexical_score + bounded_usize_to_f64(matched);
            probabilities.insert(card.key.clone(), Self::sigmoid_score(score));
        }
        Ok(JudgeScores {
            probabilities,
            usage: JudgeUsage {
                input_tokens,
                output_tokens: u64::try_from(sketches.len()).unwrap_or(0),
                elapsed_ms: 0,
            },
        })
    }

    async fn verify_passages(
        &self,
        query: &str,
        rel_path: &str,
        passages: &[Passage],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: format!("jfind passage verification for `{rel_path}`"),
            });
        }
        let keywords = LexicalPriorRanker::extract_keywords(query, &[]);
        let lower_path = rel_path.to_ascii_lowercase();
        let path_hits = keywords
            .iter()
            .filter(|keyword| lower_path.contains(keyword.as_str()))
            .count();
        let mut probabilities = BTreeMap::new();
        let mut input_tokens = 0u64;
        for (index, passage) in passages.iter().enumerate() {
            input_tokens = input_tokens
                .saturating_add(u64::try_from(estimate_tokens(&passage.tagged_text)).unwrap_or(0));
            let lower = passage.tagged_text.to_ascii_lowercase();
            let term_hits = keywords
                .iter()
                .filter(|keyword| lower.contains(keyword.as_str()))
                .count();
            let coverage_boost = if keywords.is_empty() {
                0.0
            } else {
                bounded_usize_to_f64(term_hits) / bounded_usize_to_f64(keywords.len()) * 2.0
            };
            let combined =
                passage.lexical_score + coverage_boost + bounded_usize_to_f64(path_hits) * 0.5;
            probabilities.insert(format!("p{index}"), Self::sigmoid_score(combined));
        }
        Ok(JudgeScores {
            probabilities,
            usage: JudgeUsage {
                input_tokens,
                output_tokens: u64::try_from(passages.len()).unwrap_or(0),
                elapsed_ms: 0,
            },
        })
    }
}

/// Async DNS resolver used by [`BrokeredHttpJudge`] to pin validated public socket addresses
/// before calling [`HttpCredentialBroker::execute_http_pinned_stream`] (`CS-34`).
#[async_trait]
pub trait JudgeDnsResolver: Send + Sync {
    /// Resolve `host:port` to candidate [`SocketAddr`] values prior to SSRF validation.
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, InsightError>;
}

/// Production DNS resolver backed by [`tokio::net::lookup_host`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioJudgeDnsResolver;

#[async_trait]
impl JudgeDnsResolver for TokioJudgeDnsResolver {
    async fn resolve(&self, host: &str, port: u16) -> Result<Vec<SocketAddr>, InsightError> {
        let lookup = tokio::net::lookup_host((host, port))
            .await
            .map_err(|error| InsightError::io("resolving brokered judge host", &error))?;
        Ok(lookup.take(MAX_PINNED_ADDRS).collect())
    }
}

/// Deterministic static DNS resolver for offline tests and explicit IP pinning.
#[derive(Debug, Clone)]
pub struct StaticJudgeDnsResolver {
    addrs: Vec<SocketAddr>,
}

impl StaticJudgeDnsResolver {
    /// Construct a resolver returning `addrs` verbatim for SSRF and port validation.
    pub fn new(addrs: Vec<SocketAddr>) -> Self {
        Self { addrs }
    }
}

#[async_trait]
impl JudgeDnsResolver for StaticJudgeDnsResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, InsightError> {
        Ok(self.addrs.clone())
    }
}

/// Return `true` when `ip` belongs to a loopback, private, CGNAT, link-local/metadata,
/// multicast, reserved, or IPv4-embedding transition range (IPv4-mapped, IPv4-compatible,
/// NAT64, SIIT, 6to4, or Teredo `2001:0000::/32`).
pub fn is_forbidden_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4),
        IpAddr::V6(v6) => is_forbidden_ipv6(v6),
    }
}

fn is_forbidden_ipv4(v4: Ipv4Addr) -> bool {
    let [oct0, oct1, oct2, _oct3] = v4.octets();
    v4.is_unspecified()
        || v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_documentation()
        || v4.is_multicast()
        || oct0 == 0
        || (oct0 == 100 && (64..=127).contains(&oct1))
        || (oct0 == 192 && oct1 == 0 && oct2 == 0)
        || (oct0 == 198 && (oct1 == 18 || oct1 == 19))
        || oct0 >= 224
}

fn is_forbidden_ipv6(v6: Ipv6Addr) -> bool {
    if v6.is_unspecified() || v6.is_loopback() || v6.is_multicast() {
        return true;
    }
    let [seg0, seg1, seg2, seg3, seg4, seg5, seg6, seg7] = v6.segments();

    // ULA (fc00::/7), link-local (fe80::/10), site-local deprecated (fec0::/10), documentation (2001:db8::/32)
    if (seg0 & 0xfe00) == 0xfc00
        || (seg0 & 0xffc0) == 0xfe80
        || (seg0 & 0xffc0) == 0xfec0
        || (seg0 == 0x2001 && seg1 == 0x0db8)
    {
        return true;
    }

    // IPv4-mapped (::ffff:0:0/96) and deprecated IPv4-compatible (::/96)
    if seg0 == 0
        && seg1 == 0
        && seg2 == 0
        && seg3 == 0
        && seg4 == 0
        && (seg5 == 0xffff || seg5 == 0)
    {
        return is_forbidden_ipv4(ipv4_from_u16_pair(seg6, seg7));
    }

    // SIIT IPv4-translated (::ffff:0:0:0/96)
    if seg0 == 0 && seg1 == 0 && seg2 == 0 && seg3 == 0 && seg4 == 0xffff && seg5 == 0 {
        return is_forbidden_ipv4(ipv4_from_u16_pair(seg6, seg7));
    }

    // NAT64 well-known prefix (64:ff9b::/96) and local-use (64:ff9b:1::/48)
    if seg0 == 0x0064 && seg1 == 0xff9b {
        if seg2 == 0x0001 {
            return true;
        }
        if seg2 == 0 && seg3 == 0 && seg4 == 0 && seg5 == 0 {
            return is_forbidden_ipv4(ipv4_from_u16_pair(seg6, seg7));
        }
    }

    // 6to4 (2002::/16) embeds IPv4 in seg1, seg2
    if seg0 == 0x2002 {
        return is_forbidden_ipv4(ipv4_from_u16_pair(seg1, seg2));
    }

    // Teredo (2001:0000::/32) embeds server IPv4 in (seg2, seg3) and XOR-inverted client IPv4 in (!seg6, !seg7)
    if seg0 == 0x2001 && seg1 == 0x0000 {
        return is_forbidden_ipv4(ipv4_from_u16_pair(!seg6, !seg7))
            || is_forbidden_ipv4(ipv4_from_u16_pair(seg2, seg3));
    }

    false
}

const fn ipv4_from_u16_pair(high: u16, low: u16) -> Ipv4Addr {
    let high_bytes = high.to_be_bytes();
    let low_bytes = low.to_be_bytes();
    Ipv4Addr::new(high_bytes[0], high_bytes[1], low_bytes[0], low_bytes[1])
}

/// Validate a brokered judge HTTPS endpoint URL fail-closed, rejecting non-HTTPS schemes,
/// embedded `user:pass@` credentials, `#fragment`s, control characters, local/metadata hostnames,
/// and forbidden IP literals. Returns `(host, port)`.
pub fn validate_judge_endpoint_url(endpoint_url: &str) -> Result<(String, u16), InsightError> {
    if endpoint_url.is_empty()
        || endpoint_url.len() > 2048
        || endpoint_url
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "judge endpoint URL must not be empty, oversized, or contain control/whitespace characters",
        ));
    }
    if endpoint_url.contains('#') {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "judge endpoint URL must not contain a #fragment",
        ));
    }
    let Some(rest) = endpoint_url.strip_prefix("https://") else {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "brokered judge endpoint must use https://",
        ));
    };
    let authority = rest.split(['/', '?']).next().unwrap_or("");
    if authority.is_empty() {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "judge endpoint URL missing host",
        ));
    }
    if authority.contains('@') {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "judge endpoint URL must not embed userinfo credentials",
        ));
    }

    let (host, port, is_bracketed_ipv6) = if let Some(bracket_rest) = authority.strip_prefix('[') {
        let Some((ipv6_host, after_bracket)) = bracket_rest.split_once(']') else {
            return Err(InsightError::invalid_argument(
                "endpoint_url",
                "unterminated IPv6 host literal",
            ));
        };
        let ipv6 = ipv6_host.parse::<Ipv6Addr>().map_err(|_| {
            InsightError::invalid_argument("endpoint_url", "invalid IPv6 host literal")
        })?;
        if is_forbidden_ipv6(ipv6) {
            return Err(InsightError::capability_denied(format!(
                "SSRF blocked forbidden IP literal `{ipv6}`"
            )));
        }
        let port = if after_bracket.is_empty() {
            443
        } else if let Some(port_str) = after_bracket.strip_prefix(':') {
            parse_valid_port(port_str)?
        } else {
            return Err(InsightError::invalid_argument(
                "endpoint_url",
                "malformed port after IPv6 literal",
            ));
        };
        (ipv6.to_string(), port, true)
    } else if let Some((host_part, port_str)) = authority.rsplit_once(':') {
        if host_part.contains(':') {
            return Err(InsightError::invalid_argument(
                "endpoint_url",
                "IPv6 host literal must be enclosed in brackets",
            ));
        }
        (host_part.to_owned(), parse_valid_port(port_str)?, false)
    } else {
        (authority.to_owned(), 443, false)
    };

    let normalized_host = host.trim_end_matches('.').to_ascii_lowercase();
    if normalized_host.is_empty() {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "judge endpoint host must not be empty",
        ));
    }
    if !is_bracketed_ipv6
        && !normalized_host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
    {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "judge endpoint host contains invalid characters",
        ));
    }
    let blocked_tld = normalized_host
        .rsplit('.')
        .next()
        .is_some_and(|tld| matches!(tld, "localhost" | "local" | "internal"));
    if blocked_tld || normalized_host == "metadata.google.internal" {
        return Err(InsightError::capability_denied(format!(
            "SSRF blocked local or internal judge host `{normalized_host}`"
        )));
    }
    if let Ok(ip) = normalized_host.parse::<IpAddr>() {
        if is_forbidden_ip(ip) {
            return Err(InsightError::capability_denied(format!(
                "SSRF blocked forbidden IP literal `{ip}`"
            )));
        }
    }

    Ok((normalized_host, port))
}

fn parse_valid_port(raw: &str) -> Result<u16, InsightError> {
    let port = raw
        .parse::<u16>()
        .map_err(|_| InsightError::invalid_argument("endpoint_url", "invalid TCP port"))?;
    if port == 0 {
        return Err(InsightError::invalid_argument(
            "endpoint_url",
            "TCP port must be non-zero",
        ));
    }
    Ok(port)
}

/// Configuration for [`BrokeredHttpJudge`] strictly using
/// [`HttpCredentialBroker::execute_http_pinned_stream`] + opaque [`SecretHandleId`] +
/// [`RedirectPolicy::DenyAll`] (`R19`, `B5`).
#[derive(Debug, Clone)]
pub struct BrokeredHttpJudgeConfig {
    /// HTTPS endpoint URL accepting structured JSON scoring payloads.
    pub endpoint_url: String,
    /// Optional opaque credential handle injected at the broker transport boundary.
    pub secret_handle: Option<SecretHandleId>,
    /// Per-request timeout in milliseconds.
    pub timeout_ms: u64,
    /// Active lease fencing epoch.
    pub lease_epoch: LeaseEpoch,
    /// Active policy fencing epoch.
    pub policy_epoch: PolicyEpoch,
    /// Active capability fencing epoch.
    pub capability_epoch: CapabilityEpoch,
}

/// Build the canonical lowercase HTTPS origin (`https://host` or `https://host:port`) from a
/// validated host and port, bracketing IPv6 literals and eliding default port `443`.
pub fn canonical_https_origin(host: &str, port: u16) -> String {
    let formatted_host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    if port == 443 {
        format!("https://{formatted_host}")
    } else {
        format!("https://{formatted_host}:{port}")
    }
}

/// External semantic judge adapter strictly routing through
/// [`HttpCredentialBroker::execute_http_pinned_stream`] with source-enforced response bounds, SSRF
/// validation, declared endpoint/secret egress authority, cancellable DNS/HTTP operations, and
/// [`RedirectPolicy::DenyAll`].
pub struct BrokeredHttpJudge {
    broker: Arc<dyn HttpCredentialBroker>,
    dns_resolver: Arc<dyn JudgeDnsResolver>,
    host: String,
    port: u16,
    origin: String,
    config: BrokeredHttpJudgeConfig,
}

impl BrokeredHttpJudge {
    /// Construct a [`BrokeredHttpJudge`] using [`TokioJudgeDnsResolver`] after fail-closed URL
    /// and SSRF literal validation.
    pub fn new(
        broker: Arc<dyn HttpCredentialBroker>,
        config: BrokeredHttpJudgeConfig,
    ) -> Result<Self, InsightError> {
        Self::with_dns_resolver(broker, config, Arc::new(TokioJudgeDnsResolver))
    }

    /// Construct a [`BrokeredHttpJudge`] with an explicit [`JudgeDnsResolver`] (for deterministic
    /// offline tests or explicit IP pinning).
    pub fn with_dns_resolver(
        broker: Arc<dyn HttpCredentialBroker>,
        config: BrokeredHttpJudgeConfig,
        dns_resolver: Arc<dyn JudgeDnsResolver>,
    ) -> Result<Self, InsightError> {
        let (host, port) = validate_judge_endpoint_url(&config.endpoint_url)?;
        if !broker.supports_pinned_http_stream() {
            return Err(InsightError::capability_denied(
                "brokered judge requires source-bounded execute_http_pinned_stream support",
            ));
        }
        let origin = canonical_https_origin(&host, port);
        Ok(Self {
            broker,
            dns_resolver,
            host,
            port,
            origin,
            config,
        })
    }

    /// Return the canonical HTTPS origin (`https://host[:port]`) bound to this judge endpoint.
    pub fn origin(&self) -> &str {
        &self.origin
    }

    async fn resolve_and_validate_addrs(
        &self,
        cancel: &mut CancelSignal,
    ) -> Result<Vec<SocketAddr>, InsightError> {
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: "brokered judge DNS resolution".to_owned(),
            });
        }
        let timeout_ms = self.config.timeout_ms.clamp(500, 60_000);
        let timeout = Duration::from_millis(timeout_ms);
        let resolved = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                return Err(InsightError::Cancelled {
                    context: "brokered judge DNS resolution".to_owned(),
                });
            }
            lookup = tokio::time::timeout(timeout, self.dns_resolver.resolve(&self.host, self.port)) => {
                match lookup {
                    Ok(result) => result?,
                    Err(_) => {
                        return Err(InsightError::TimedOut {
                            context: format!("brokered judge DNS resolution for `{}`", self.host),
                            timeout_ms,
                        });
                    }
                }
            }
        };
        if resolved.is_empty() {
            return Err(InsightError::capability_denied(format!(
                "SSRF fail-closed: DNS returned zero addresses for `{}`",
                self.host
            )));
        }
        let mut pinned = Vec::with_capacity(resolved.len().min(MAX_PINNED_ADDRS));
        for addr in resolved.into_iter().take(MAX_PINNED_ADDRS) {
            if addr.port() != self.port {
                return Err(InsightError::capability_denied(format!(
                    "SSRF fail-closed: resolved port {} did not match endpoint port {}",
                    addr.port(),
                    self.port
                )));
            }
            if is_forbidden_ip(addr.ip()) {
                return Err(InsightError::capability_denied(format!(
                    "SSRF blocked resolved non-public address `{}` for `{}`",
                    addr.ip(),
                    self.host
                )));
            }
            pinned.push(addr);
        }
        Ok(pinned)
    }

    async fn post_scoring_payload(
        &self,
        payload: &Value,
        mut cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: "brokered judge HTTP request".to_owned(),
            });
        }
        let pinned_addrs = self.resolve_and_validate_addrs(&mut cancel).await?;
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: "brokered judge HTTP request".to_owned(),
            });
        }
        let body = serde_json::to_vec(payload)
            .map_err(|error| InsightError::io("serializing judge request", &error))?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());

        let timeout_ms = self.config.timeout_ms.clamp(500, 60_000);
        let timeout = Duration::from_millis(timeout_ms);
        let request = HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers,
            body,
            secret_handle: self.config.secret_handle.clone(),
            credential_header: self
                .config
                .secret_handle
                .as_ref()
                .map(|_| "authorization".to_owned()),
            credential_prefix: self
                .config
                .secret_handle
                .as_ref()
                .map(|_| "Bearer ".to_owned()),
            credential_scope: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms,
            lease_epoch: self.config.lease_epoch,
            policy_epoch: self.config.policy_epoch,
            capability_epoch: self.config.capability_epoch,
        };

        let started = Instant::now();
        let mut response_stream = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                return Err(InsightError::Cancelled {
                    context: "brokered judge HTTP request".to_owned(),
                });
            }
            outcome = tokio::time::timeout(
                timeout,
                self.broker.execute_http_pinned_stream(
                    request,
                    &pinned_addrs,
                    MAX_JUDGE_RESPONSE_BYTES,
                ),
            ) => {
                match outcome {
                    Ok(result) => result?,
                    Err(_) => {
                        return Err(InsightError::TimedOut {
                            context: format!("brokered judge HTTP request to `{}`", self.host),
                            timeout_ms,
                        });
                    }
                }
            }
        };

        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            response_stream.close();
            return Err(InsightError::TimedOut {
                context: format!("brokered judge HTTP request to `{}`", self.host),
                timeout_ms,
            });
        }
        let response = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                return Err(InsightError::Cancelled {
                    context: "brokered judge HTTP request".to_owned(),
                });
            }
            outcome = response_stream.collect_bounded(MAX_JUDGE_RESPONSE_BYTES, remaining) => {
                match outcome {
                    Ok(response) => response,
                    Err(PinnedHttpStreamError::ResponseTooLarge { observed_bytes, .. }) => {
                        let observed = observed_bytes
                            .and_then(|bytes| usize::try_from(bytes).ok())
                            .unwrap_or(usize::MAX);
                        return Err(InsightError::LimitExceeded {
                            limit_name: "max_judge_response_bytes",
                            limit: MAX_JUDGE_RESPONSE_BYTES,
                            observed,
                        });
                    }
                    Err(PinnedHttpStreamError::TimedOut(_)) => {
                        return Err(InsightError::TimedOut {
                            context: format!("brokered judge HTTP request to `{}`", self.host),
                            timeout_ms,
                        });
                    }
                    Err(PinnedHttpStreamError::Sdk(error)) => return Err(error.into()),
                }
            }
        };

        if response.body.len() > MAX_JUDGE_RESPONSE_BYTES {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_judge_response_bytes",
                limit: MAX_JUDGE_RESPONSE_BYTES,
                observed: response.body.len(),
            });
        }
        if !(200..300).contains(&response.status) {
            let sanitized = sanitize_output_text(&String::from_utf8_lossy(&response.body));
            let preview = truncate_utf8_bytes(&sanitized, MAX_ERROR_DIAGNOSTIC_BYTES).to_owned();
            return Err(InsightError::Io {
                context: format!("brokered judge HTTP {}", response.status),
                detail: preview,
            });
        }

        let parsed: Value = serde_json::from_slice(&response.body)
            .map_err(|error| InsightError::io("parsing judge JSON response", &error))?;
        let mut probabilities = BTreeMap::new();
        if let Some(scores_obj) = parsed.get("scores").and_then(Value::as_object) {
            for (key, val) in scores_obj {
                if let Some(prob) = val.as_f64() {
                    if prob.is_finite() && (0.0..=1.0).contains(&prob) {
                        probabilities.insert(key.clone(), prob);
                    }
                }
            }
        }
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        Ok(JudgeScores {
            probabilities,
            usage: JudgeUsage {
                input_tokens: parsed
                    .get("input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                output_tokens: parsed
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                elapsed_ms,
            },
        })
    }
}

#[async_trait]
impl PassageJudgePort for BrokeredHttpJudge {
    fn egress_authority(&self) -> Option<JudgeEgressAuthority> {
        Some(JudgeEgressAuthority {
            origin: self.origin.clone(),
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
            secret_handle: self.config.secret_handle.clone(),
            secret_operation: JUDGE_SECRET_OPERATION.to_owned(),
        })
    }

    async fn score_filenames(
        &self,
        query: &str,
        candidates: &[JudgeFilenameCandidate],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        let payload = json!({
            "stage": "filenames",
            "query": query,
            "candidates": candidates,
        });
        self.post_scoring_payload(&payload, cancel).await
    }

    async fn score_sketches(
        &self,
        query: &str,
        sketches: &[JudgeSketchCard],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        let payload = json!({
            "stage": "sketches",
            "query": query,
            "sketches": sketches,
        });
        self.post_scoring_payload(&payload, cancel).await
    }

    async fn verify_passages(
        &self,
        query: &str,
        rel_path: &str,
        passages: &[Passage],
        cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        let items: Vec<Value> = passages
            .iter()
            .enumerate()
            .map(|(index, passage)| {
                json!({
                    "key": format!("p{index}"),
                    "start_line": passage.start_line,
                    "end_line": passage.end_line,
                    "text": passage.tagged_text,
                })
            })
            .collect();
        let payload = json!({
            "stage": "verify",
            "query": query,
            "rel_path": rel_path,
            "passages": items,
        });
        self.post_scoring_payload(&payload, cancel).await
    }
}
