// SPDX-License-Identifier: Apache-2.0
//! git-LFS caching: proxy the batch API to upstream and cache objects on disk.
//!
//! git-cache-proxy serves the git wire protocol (see `git`), but LFS objects use a
//! different HTTP API: a JSON "batch" negotiation that hands back a per-object
//! download URL, then a content-addressed GET of the object itself. Because clones
//! are routed through the proxy, a client's git-lfs derives its LFS endpoint from the
//! proxy URL and talks LFS to us - so we must answer it, or every LFS-tracked file
//! fails to check out.
//!
//! Flow:
//!   POST <repo>/info/lfs/objects/batch
//!     -> forward to upstream, then rewrite every download href to point back here
//!        (`<repo>/info/lfs/objects/<oid>`) so the object fetch is cached.
//!   GET <repo>/info/lfs/objects/<oid>
//!     -> serve a cached object or follow the shared download for this oid.
//!        Only a verified object is published in the content-addressed cache.

use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::{Semaphore, watch};

mod flight;
pub(crate) use flight::Follower;
use flight::{Flight, Flights, Progress, TempFile};

use crate::evict::CacheIndex;
use crate::metrics::Metrics;
use crate::repo;

/// The git-LFS batch API content type, sent and expected on the batch endpoint.
const LFS_CONTENT_TYPE: &str = "application/vnd.git-lfs+json";

/// Reserved subdir of the LFS store holding in-flight downloads before their atomic
/// rename into place. On the same filesystem as the final object so the rename is
/// atomic; skipped by the eviction scan.
pub const INCOMING_DIR: &str = ".incoming";

/// Whether an object request was served from cache or fetched from upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Hit,
    Miss,
}

pub(crate) enum OpenError {
    Cached(io::Error),
    Fetch(anyhow::Error),
}

#[derive(Clone)]
pub struct LfsConfig {
    /// Upstream base URL, trailing slash trimmed (same value the git side uses).
    pub upstream_base: String,
    pub cache_root: PathBuf,
    /// Full upstream auth header line (e.g. `Authorization: Basic <b64>`), or `None`
    /// for anonymous.
    pub upstream_auth_header: Option<String>,
}

/// The credential git-lfs presents on a rewritten object GET, as a download
/// action `Authorization` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadGrant {
    pub authorization: String,
    /// Advertised as the action's `expires_in`, so git-lfs re-batches rather
    /// than presenting an expired grant. `None` leaves upstream's expiry as is.
    pub expires_in: Option<Duration>,
}

#[derive(Clone)]
pub struct Lfs {
    cfg: LfsConfig,
    /// One shared client (connection pooling) using rustls+ring - no native-tls, so
    /// the binary stays static and free of an OpenSSL dependency.
    client: reqwest::Client,
    /// Present only when a cache cap is configured; cached objects are recorded here
    /// so they share the mirrors' byte budget and LRU eviction.
    index: Option<Arc<CacheIndex>>,
    slots: Flights,
    permits: Option<Arc<Semaphore>>,
    metrics: Option<Arc<Metrics>>,
}

impl Lfs {
    pub fn new(cfg: LfsConfig, index: Option<Arc<CacheIndex>>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(30))
            // Bulk object streams each get their own connection rather than
            // sharing one HTTP/2 connection's flow-control window.
            .http1_only()
            .build()
            .expect("build reqwest client");
        Self {
            cfg,
            client,
            index,
            slots: Flights::default(),
            permits: None,
            metrics: None,
        }
    }

    /// Bound detached fills independently of HTTP request lifetimes. Zero is unlimited.
    pub fn with_fill_limit(mut self, limit: usize, metrics: Arc<Metrics>) -> Self {
        self.permits = (limit != 0).then(|| Arc::new(Semaphore::new(limit)));
        self.metrics = Some(metrics);
        self
    }

    /// Proxy a client batch request to upstream and rewrite the download hrefs so the
    /// objects are fetched back through this proxy (and thus cached). `advertise_base`
    /// is the proxy's own `scheme://host` as the client reached it, and `grant`
    /// yields the credential for one `(oid, size)` object GET (`None` for
    /// anonymous serving). Returns the rewritten batch JSON.
    pub async fn batch(
        &self,
        repo: &str,
        body: &[u8],
        advertise_base: &str,
        grant: impl Fn(&str, u64) -> Option<DownloadGrant>,
        cred: Option<&str>,
    ) -> Result<Vec<u8>> {
        let url = format!("{}/{repo}/info/lfs/objects/batch", self.cfg.upstream_base);
        let resp = self
            .post_batch(&url, body, cred)
            .await
            .context("upstream lfs batch")?;
        let mut json: Value = serde_json::from_slice(&resp).context("parse lfs batch response")?;
        rewrite_download_hrefs(&mut json, advertise_base, repo, grant);
        serde_json::to_vec(&json).context("serialize lfs batch response")
    }

    /// Ensure the object identified by `oid` is on disk and return its path plus
    /// whether it was a cache hit. On a miss `size` is required (the upstream batch
    /// API needs it); it is not needed for a hit.
    pub async fn ensure_object(
        &self,
        repo: &str,
        oid: &str,
        size: Option<u64>,
        cred: Option<&str>,
    ) -> Result<(PathBuf, Outcome)> {
        let path = repo::lfs_object_path(&self.cfg.cache_root, oid);
        if let Some(mut flight) = self.lookup(repo, oid, size, cred, &path).await? {
            flight.wait_until_cached().await?;
            return Ok((path, Outcome::Miss));
        }
        Ok((path, Outcome::Hit))
    }

    /// Start serving as soon as the first prefix is readable.
    pub(crate) async fn open_object(
        &self,
        repo: &str,
        oid: &str,
        size: Option<u64>,
        cred: Option<&str>,
    ) -> Result<(Follower, Outcome), OpenError> {
        let path = repo::lfs_object_path(&self.cfg.cache_root, oid);
        match self
            .lookup(repo, oid, size, cred, &path)
            .await
            .map_err(OpenError::Fetch)?
        {
            Some(flight) => flight
                .follow(&path)
                .await
                .map(|reader| (reader, Outcome::Miss))
                .map_err(|e| OpenError::Fetch(e.into())),
            None => Follower::cached(&path)
                .await
                .map(|reader| (reader, Outcome::Hit))
                .map_err(OpenError::Cached),
        }
    }

    async fn lookup(
        &self,
        repo: &str,
        oid: &str,
        size: Option<u64>,
        cred: Option<&str>,
        path: &Path,
    ) -> Result<Option<Flight>> {
        if self.cached(path).await {
            self.touch(oid);
            return Ok(None);
        }
        let (flight, owner) = self.slots.register(&self.cfg.cache_root, oid, size)?;
        let Some((slot, tx)) = owner else {
            return Ok(Some(flight));
        };
        // Wait in the cancellable request, never queue unbounded detached tasks.
        let permit = if let Some(permits) = &self.permits {
            Some(permits.clone().acquire_owned().await?)
        } else {
            None
        };
        let lfs = self.clone();
        let repo = repo.to_owned();
        let oid = oid.to_owned();
        let cred = cred.map(str::to_owned);
        let download = flight.clone();
        // Dropping the first HTTP body must not cancel a fill or strand waiters.
        tokio::spawn(async move {
            let _permit = permit;
            let path = repo::lfs_object_path(&lfs.cfg.cache_root, &oid);
            // The previous fill could have retired between the fast path and registration.
            let result = if lfs.cached(&path).await {
                lfs.touch(&oid);
                Ok(())
            } else {
                let start = Instant::now();
                let result = lfs
                    .fetch_object(&repo, &oid, cred.as_deref(), &download, &tx)
                    .await;
                if let Some(metrics) = &lfs.metrics {
                    metrics.record_lfs_fill(start.elapsed().as_secs_f64());
                }
                result
            };
            drop(slot);
            match result {
                Ok(()) => {
                    tx.send_replace(Progress::Complete);
                }
                Err(e) => {
                    tracing::warn!(oid = %oid, error = %e, "lfs object fetch failed");
                    tx.send_replace(Progress::Failed);
                }
            }
        });
        Ok(Some(flight))
    }

    async fn cached(&self, path: &Path) -> bool {
        tokio::fs::try_exists(path).await.unwrap_or(false)
    }

    fn touch(&self, oid: &str) {
        if let Some(idx) = &self.index {
            idx.touch(&repo::lfs_object_key(oid));
        }
    }

    async fn fetch_object(
        &self,
        repo: &str,
        oid: &str,
        cred: Option<&str>,
        flight: &Flight,
        tx: &watch::Sender<Progress>,
    ) -> Result<()> {
        let (href, headers) = self.download_action(repo, oid, flight.size, cred).await?;
        let mut resp = self
            .client
            .get(href)
            .headers(headers)
            .send()
            .await
            .context("send lfs download")?
            .error_for_status()
            .context("lfs download http status")?;
        if resp.content_length().is_some_and(|n| n != flight.size) {
            bail!("unexpected upstream lfs object length");
        }
        let (tmp, mut file) = TempFile::create(&flight.tmp).await?;
        let mut written = 0u64;
        let mut hash = Sha256::new();
        while let Some(chunk) = resp.chunk().await.context("read lfs object chunk")? {
            if chunk.len() as u64 > flight.size - written {
                bail!("upstream lfs object too long");
            }
            file.write_all(&chunk)
                .await
                .context("write lfs object chunk")?;
            hash.update(&chunk);
            written += chunk.len() as u64;
            // Tokio may still have a blocking write outstanding after write_all.
            // Keep the last chunk private until validation and rename succeed.
            if written < flight.size {
                file.flush().await.context("flush lfs prefix")?;
                tx.send_replace(Progress::Writing(written));
            }
        }
        file.flush().await.context("flush lfs object")?;
        drop(file);
        if written != flight.size || digest_hex(hash) != oid {
            bail!("lfs object {oid} failed integrity check");
        }
        let path = repo::lfs_object_path(&self.cfg.cache_root, oid);
        tmp.commit(&path).await?;
        if let Some(idx) = &self.index {
            idx.record_blob(&repo::lfs_object_key(oid), written);
        }
        Ok(())
    }

    /// Re-batch upstream for a single object and return its download href plus the
    /// headers to send when fetching it (the batch response embeds a short-lived
    /// authorization for the object URL).
    async fn download_action(
        &self,
        repo: &str,
        oid: &str,
        size: u64,
        cred: Option<&str>,
    ) -> Result<(String, HeaderMap)> {
        let url = format!("{}/{repo}/info/lfs/objects/batch", self.cfg.upstream_base);
        let req = serde_json::json!({
            "operation": "download",
            "transfers": ["basic"],
            "objects": [{ "oid": oid, "size": size }],
        });
        let body = serde_json::to_vec(&req).context("build lfs re-batch request")?;
        let resp = self
            .post_batch(&url, &body, cred)
            .await
            .context("upstream lfs re-batch")?;
        let json: Value = serde_json::from_slice(&resp).context("parse lfs re-batch response")?;
        parse_download_action(&json)
    }

    /// POST `body` to an upstream LFS batch URL with the LFS content type and (if set)
    /// the upstream credential, and return the response bytes. A per-request `cred`
    /// (the `client` upstream-credential mode) takes precedence over the static
    /// `--upstream-auth-header`; `None` falls back to the static one.
    async fn post_batch(&self, url: &str, body: &[u8], cred: Option<&str>) -> Result<Vec<u8>> {
        let mut req = self
            .client
            .post(url)
            .header(CONTENT_TYPE, LFS_CONTENT_TYPE)
            .header(ACCEPT, LFS_CONTENT_TYPE)
            .body(body.to_vec());
        if let Some(line) = cred.or(self.cfg.upstream_auth_header.as_deref())
            && let Some((name, value)) = parse_header_line(line)
        {
            req = req.header(name, value);
        }
        let resp = req
            .send()
            .await
            .context("send lfs batch")?
            .error_for_status()
            .context("lfs batch http status")?;
        Ok(resp.bytes().await.context("read lfs batch body")?.to_vec())
    }
}

/// Rewrite each object's `download` href to point back at this proxy so the fetch is
/// cached, and set the object GET's credential from `grant` (or drop it when the
/// proxy serves anonymously) - the client authenticates to the proxy, not upstream.
/// Objects carrying an `error`, or an `upload` action, are left untouched, so a
/// grant is only ever issued for an object upstream listed for `repo`.
/// Malformed entries are skipped rather than failing the batch.
fn rewrite_download_hrefs(
    json: &mut Value,
    advertise_base: &str,
    repo: &str,
    grant: impl Fn(&str, u64) -> Option<DownloadGrant>,
) {
    let Some(objects) = json.get_mut("objects").and_then(Value::as_array_mut) else {
        return;
    };
    for obj in objects {
        let Some(oid) = obj.get("oid").and_then(Value::as_str).map(str::to_string) else {
            continue;
        };
        let size = obj.get("size").and_then(Value::as_u64).unwrap_or(0);
        let Some(download) = obj
            .get_mut("actions")
            .and_then(|a| a.get_mut("download"))
            .and_then(Value::as_object_mut)
        else {
            continue;
        };
        download.insert(
            "href".to_string(),
            Value::String(format!(
                "{advertise_base}/{repo}/info/lfs/objects/{oid}?size={size}"
            )),
        );
        match grant(&oid, size) {
            Some(grant) => {
                download.insert(
                    "header".to_string(),
                    serde_json::json!({ "Authorization": grant.authorization }),
                );
                if let Some(ttl) = grant.expires_in {
                    download.remove("expires_at");
                    download.insert("expires_in".to_string(), ttl.as_secs().into());
                }
            }
            None => {
                download.remove("header");
            }
        }
    }
}

/// Extract the download href and object-transfer headers from a batch response for a
/// single requested object. Errors if upstream reported the object missing or omitted
/// a usable download action.
fn parse_download_action(json: &Value) -> Result<(String, HeaderMap)> {
    let obj = json
        .get("objects")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .context("lfs batch: no objects in response")?;
    if let Some(err) = obj.get("error") {
        bail!("lfs batch: upstream object error {err}");
    }
    let download = obj
        .get("actions")
        .and_then(|a| a.get("download"))
        .context("lfs batch: no download action")?;
    let href = download
        .get("href")
        .and_then(Value::as_str)
        .context("lfs batch: download action has no href")?
        .to_string();
    let mut headers = HeaderMap::new();
    if let Some(map) = download.get("header").and_then(Value::as_object) {
        for (k, v) in map {
            if let (Ok(name), Some(val)) = (HeaderName::from_bytes(k.as_bytes()), v.as_str())
                && let Ok(value) = HeaderValue::from_str(val)
            {
                headers.insert(name, value);
            }
        }
    }
    Ok((href, headers))
}

/// Parse a full header line (`Name: value`) into a typed name/value pair, marking the
/// value sensitive so it is redacted from any debug output. `None` if either half is
/// not a valid header token.
fn parse_header_line(line: &str) -> Option<(HeaderName, HeaderValue)> {
    let (name, value) = line.split_once(':')?;
    let name = HeaderName::from_bytes(name.trim().as_bytes()).ok()?;
    let mut value = HeaderValue::from_str(value.trim()).ok()?;
    value.set_sensitive(true);
    Some((name, value))
}

fn digest_hex(hash: Sha256) -> String {
    let mut hex = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(hex, "{byte:02x}").expect("write digest to string");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_download_href_and_strips_auth() {
        let mut json = serde_json::json!({
            "transfer": "basic",
            "objects": [{
                "oid": "abc123",
                "size": 42,
                "actions": {
                    "download": {
                        "href": "https://upstream.example/storage/abc123",
                        "header": { "Authorization": "Bearer secret" }
                    }
                }
            }],
        });
        rewrite_download_hrefs(&mut json, "http://proxy:8080", "g/r.git", |_, _| None);
        let dl = &json["objects"][0]["actions"]["download"];
        assert_eq!(
            dl["href"],
            "http://proxy:8080/g/r.git/info/lfs/objects/abc123?size=42"
        );
        assert!(
            dl.get("header").is_none(),
            "upstream auth header must be stripped when serving anonymously"
        );
    }

    #[test]
    fn embeds_serve_token_in_download_header() {
        let mut json = serde_json::json!({
            "objects": [{
                "oid": "abc123",
                "size": 1,
                "actions": { "download": {
                    "href": "https://upstream/storage/abc123",
                    "header": { "Authorization": "Bearer upstream-secret" }
                }}
            }],
        });
        rewrite_download_hrefs(&mut json, "http://proxy:8080", "g/r.git", |_, _| {
            Some(DownloadGrant {
                authorization: "Bearer serve-secret".into(),
                expires_in: None,
            })
        });
        let dl = &json["objects"][0]["actions"]["download"];
        // The upstream credential is replaced by the proxy's serve token so git-lfs
        // re-presents it on the (auth-checked) object GET.
        assert_eq!(dl["header"]["Authorization"], "Bearer serve-secret");
    }

    #[test]
    fn a_per_object_grant_carries_its_own_expiry() {
        let mut json = serde_json::json!({
            "objects": [{
                "oid": "abc123",
                "size": 9,
                "actions": { "download": {
                    "href": "https://upstream/storage/abc123",
                    "expires_at": "2026-01-01T00:00:00Z"
                }}
            }],
        });
        rewrite_download_hrefs(&mut json, "http://proxy:8080", "g/r.git", |oid, size| {
            Some(DownloadGrant {
                authorization: format!("Bearer {oid}-{size}"),
                expires_in: Some(Duration::from_secs(60)),
            })
        });
        let dl = &json["objects"][0]["actions"]["download"];
        assert_eq!(dl["header"]["Authorization"], "Bearer abc123-9");
        assert_eq!(dl["expires_in"], 60);
        // Upstream's absolute expiry described its own URL, not ours.
        assert!(dl.get("expires_at").is_none());
    }

    #[test]
    fn leaves_error_and_upload_objects_untouched() {
        let mut json = serde_json::json!({
            "objects": [
                { "oid": "bad", "size": 0, "error": { "code": 404, "message": "missing" } },
                { "oid": "up", "size": 1, "actions": { "upload": { "href": "https://upstream/put" } } },
                { "size": 2, "actions": { "download": { "href": "https://x" } } } // no oid -> skipped
            ],
        });
        let before = json.clone();
        rewrite_download_hrefs(&mut json, "http://proxy:8080", "g/r.git", |_, _| {
            panic!("no grant is issued for an object without a download action")
        });
        assert_eq!(json, before, "no download action -> nothing rewritten");
    }

    #[test]
    fn parse_download_action_extracts_href_and_headers() {
        let json = serde_json::json!({
            "objects": [{
                "oid": "abc",
                "size": 3,
                "actions": { "download": {
                    "href": "https://storage/abc",
                    "header": { "Authorization": "Bearer jwt", "X-Extra": "1" }
                }}
            }],
        });
        let (href, headers) = parse_download_action(&json).unwrap();
        assert_eq!(href, "https://storage/abc");
        assert_eq!(headers.get("authorization").unwrap(), "Bearer jwt");
        assert_eq!(headers.get("x-extra").unwrap(), "1");
    }

    #[test]
    fn parse_download_action_reports_upstream_and_shape_errors() {
        // An object upstream flagged as an error propagates as an error.
        let err_obj = serde_json::json!({
            "objects": [{ "oid": "x", "size": 0, "error": { "code": 404, "message": "gone" } }]
        });
        assert!(parse_download_action(&err_obj).is_err());
        // No download action (e.g. an upload-only response) is an error.
        let no_action = serde_json::json!({ "objects": [{ "oid": "x", "size": 0 }] });
        assert!(parse_download_action(&no_action).is_err());
        // A download action without an href is an error.
        let no_href = serde_json::json!({
            "objects": [{ "oid": "x", "size": 0, "actions": { "download": {} } }]
        });
        assert!(parse_download_action(&no_href).is_err());
        // An empty response has no first object.
        assert!(parse_download_action(&serde_json::json!({ "objects": [] })).is_err());
    }

    #[test]
    fn parse_download_action_tolerates_a_missing_header_map() {
        let json = serde_json::json!({
            "objects": [{ "oid": "x", "size": 0, "actions": { "download": { "href": "https://s/x" } } }]
        });
        let (href, headers) = parse_download_action(&json).unwrap();
        assert_eq!(href, "https://s/x");
        assert!(headers.is_empty());
    }

    #[test]
    fn parse_header_line_splits_and_trims() {
        let (name, value) = parse_header_line("Authorization: Basic abc123").unwrap();
        assert_eq!(name, "authorization");
        assert_eq!(value, "Basic abc123");
        assert!(value.is_sensitive());
        // A line with no colon is not a header.
        assert!(parse_header_line("not a header").is_none());
    }

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            digest_hex(Sha256::new()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            digest_hex(Sha256::new().chain_update(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
