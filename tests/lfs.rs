// SPDX-License-Identifier: Apache-2.0
//! End-to-end git-LFS tests: a mock upstream LFS server (batch API + object storage)
//! on a live socket, with the proxy driven in-process reaching it over real HTTP.
//! Verifies batch href rewriting, a cache miss (fetch + sha256 verify + store), a
//! cache hit served from disk without touching upstream, and rejection of a
//! corrupted object.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{Method, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use git_cache_proxy::auth::Auth;
use git_cache_proxy::config::UpstreamCredential;
use git_cache_proxy::evict::CacheIndex;
use git_cache_proxy::git::{GitCache, GitConfig};
use git_cache_proxy::lfs::{Lfs, LfsConfig};
use git_cache_proxy::metrics::Metrics;
use git_cache_proxy::server::{AppState, router};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::Notify;
use tokio::time::timeout;
use tokio_util::io::ReaderStream;
use tower::ServiceExt; // for `oneshot`

mod helpers;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_rewrites_download_href_to_the_proxy() {
    let (addr, _batches) = spawn_upstream(Mode::Ok).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics);
    let oid = oid_of(PAYLOAD);

    let resp = router(state)
        .oneshot(
            Request::post(format!("/{REPO}/info/lfs/objects/batch"))
                .header(header::HOST, "proxy.test:8080")
                .header(header::CONTENT_TYPE, "application/vnd.git-lfs+json")
                .body(Body::from(batch_body(&oid, PAYLOAD.len())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json: serde_json::Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    let download = &json["objects"][0]["actions"]["download"];
    assert_eq!(
        download["href"],
        format!(
            "http://proxy.test:8080/{REPO}/info/lfs/objects/{oid}?size={}",
            PAYLOAD.len()
        )
    );
    assert!(
        download.get("header").is_none(),
        "the upstream object auth header must not leak to the client"
    );
}

/// Under provider auth the batch is validated against the client's credential,
/// and each download action carries a signed grant for exactly that repo and
/// object. The object GETs verify the grant locally: one validation call for
/// the whole batch, not one per object.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn provider_batch_grants_serve_objects_without_revalidating() {
    let (addr, _batches) = spawn_upstream(Mode::Ok).await;
    let (validator, validations) = helpers::spawn_validator(helpers::Reply::Ok).await;
    let cache = tempfile::tempdir().unwrap();
    let mut state = proxy_state(addr, cache.path(), Arc::new(Metrics::new()));
    state.auth = provider_auth(&validator);
    let oid = oid_of(PAYLOAD);

    let (href, authorization) = batch_grant(state.clone(), &oid).await;
    assert_eq!(validations.lock().await.len(), 1);
    assert!(
        !authorization.contains("client-token"),
        "the client's credential is not echoed back"
    );

    // The miss, then the hit, both on the grant alone.
    for _ in 0..2 {
        let resp = object_get(state.clone(), &href, Some(&authorization)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_bytes(resp).await, PAYLOAD);
    }
    assert_eq!(
        validations.lock().await.len(),
        1,
        "object GETs must not revalidate"
    );

    // The client's own token is not a grant.
    let resp = object_get(state, &href, Some("Bearer client-token")).await;
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

/// Objects are cached by oid across repos, so a credential valid for one repo
/// must not reach a cached object through another repo's path.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_grant_does_not_open_another_repos_cached_object() {
    let (addr, _batches) = spawn_upstream(Mode::Ok).await;
    let (validator, _validations) = helpers::spawn_validator(helpers::Reply::Ok).await;
    let cache = tempfile::tempdir().unwrap();
    let mut state = proxy_state(addr, cache.path(), Arc::new(Metrics::new()));
    state.auth = provider_auth(&validator);
    let oid = oid_of(PAYLOAD);

    let (href, authorization) = batch_grant(state.clone(), &oid).await;
    let resp = object_get(state.clone(), &href, Some(&authorization)).await;
    assert_eq!(resp.status(), StatusCode::OK, "the object is now cached");

    let other = href.replace(REPO, "other/secret.git");
    let resp = object_get(state, &other, Some(&authorization)).await;
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

/// Replicas share only the signing key, not their caches: a grant issued by
/// one is honored by another, which fetches the object itself on a miss.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_grant_from_one_replica_is_honored_by_another() {
    let (addr, _batches) = spawn_upstream(Mode::Ok).await;
    let (validator, _validations) = helpers::spawn_validator(helpers::Reply::Ok).await;
    let (cache_a, cache_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut a = proxy_state(addr, cache_a.path(), Arc::new(Metrics::new()));
    a.auth = provider_auth(&validator);
    let mut b = proxy_state(addr, cache_b.path(), Arc::new(Metrics::new()));
    b.auth = provider_auth(&validator);
    let oid = oid_of(PAYLOAD);

    let (href, authorization) = batch_grant(a, &oid).await;
    let resp = object_get(b, &href, Some(&authorization)).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_bytes(resp).await, PAYLOAD);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn object_miss_fetches_then_hit_serves_from_cache() {
    let (addr, batches) = spawn_upstream(Mode::Ok).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics.clone());
    let oid = oid_of(PAYLOAD);
    let uri = format!("/{REPO}/info/lfs/objects/{oid}?size={}", PAYLOAD.len());

    // First GET is a miss: the proxy re-batches upstream, downloads, verifies, caches.
    let resp = router(state.clone())
        .oneshot(Request::get(&uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_bytes(resp).await, PAYLOAD);
    let after_miss = batches.load(Ordering::SeqCst);
    assert!(after_miss >= 1, "a miss must re-batch upstream");

    // The object is now on disk, content-addressed by oid.
    assert!(
        git_cache_proxy::repo::lfs_object_path(cache.path(), &oid).exists(),
        "object should be cached after a miss"
    );

    // Second GET is a hit: served from disk, no further upstream batch.
    let resp = router(state)
        .oneshot(Request::get(&uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_bytes(resp).await, PAYLOAD);
    assert_eq!(
        batches.load(Ordering::SeqCst),
        after_miss,
        "a cache hit must not contact upstream"
    );

    let scraped = metrics.gather();
    assert!(scraped.contains(r#"gitcacheproxy_lfs_objects_total{result="miss"} 1"#));
    assert!(scraped.contains(r#"gitcacheproxy_lfs_objects_total{result="hit"} 1"#));
    // The cached object counts toward the shared on-disk cache budget.
    assert!(
        scraped.contains(&format!("gitcacheproxy_cache_bytes {}", PAYLOAD.len())),
        "cached object bytes should be accounted:\n{scraped}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrupted_object_fails_the_integrity_check() {
    // Upstream hands back bytes that do not hash to the requested oid; the proxy must
    // reject them (502) and cache nothing.
    let (addr, _batches) = spawn_upstream(Mode::Corrupt).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics.clone());
    let oid = oid_of(PAYLOAD);
    let uri = format!("/{REPO}/info/lfs/objects/{oid}?size={}", PAYLOAD.len());

    let resp = router(state)
        .oneshot(Request::get(&uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert!(
        !git_cache_proxy::repo::lfs_object_path(cache.path(), &oid).exists(),
        "a corrupted object must not be cached"
    );
    assert!(
        metrics
            .gather()
            .contains(r#"gitcacheproxy_lfs_objects_total{result="error"} 1"#)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn object_download_failure_returns_bad_gateway() {
    // The batch succeeds but the object GET 404s; the proxy surfaces a 502, records
    // the error, and caches nothing (the temp download is cleaned up).
    let (addr, _batches) = spawn_upstream(Mode::Missing).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics.clone());
    let oid = oid_of(PAYLOAD);
    let uri = format!("/{REPO}/info/lfs/objects/{oid}?size={}", PAYLOAD.len());

    let resp = router(state)
        .oneshot(Request::get(&uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert!(
        !git_cache_proxy::repo::lfs_object_path(cache.path(), &oid).exists(),
        "a failed download must not leave a cached object"
    );
    assert!(
        metrics
            .gather()
            .contains(r#"gitcacheproxy_lfs_objects_total{result="error"} 1"#)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upload_batch_is_rejected() {
    // A read-only proxy refuses an upload batch before any upstream contact.
    let (addr, batches) = spawn_upstream(Mode::Ok).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics);

    let body = serde_json::to_vec(&serde_json::json!({
        "operation": "upload",
        "objects": [{ "oid": oid_of(PAYLOAD), "size": PAYLOAD.len() }],
    }))
    .unwrap();
    let resp = router(state)
        .oneshot(
            Request::post(format!("/{REPO}/info/lfs/objects/batch"))
                .header(header::HOST, "proxy.test:8080")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        batches.load(Ordering::SeqCst),
        0,
        "an upload must be refused before contacting upstream"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_upstream_failure_returns_bad_gateway() {
    // The upstream is not listening, so the batch POST fails and the proxy 502s.
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let dead: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let state = proxy_state(dead, cache.path(), metrics.clone());
    let resp = router(state)
        .oneshot(
            Request::post(format!("/{REPO}/info/lfs/objects/batch"))
                .header(header::HOST, "proxy.test:8080")
                .body(Body::from(batch_body(&oid_of(PAYLOAD), PAYLOAD.len())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert!(metrics.gather().contains(
        r#"gitcacheproxy_requests_total{kind="lfs_batch",repo="-",result="upstream_error"} 1"#
    ));
}

#[tokio::test]
async fn concurrent_readers_make_progress_before_the_cache_is_ready() {
    let gate = Arc::new(Notify::new());
    let (addr, batches) = spawn_upstream(Mode::Paused(gate.clone(), PAYLOAD)).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics.clone());
    let path = git_cache_proxy::repo::lfs_object_path(cache.path(), &oid_of(PAYLOAD));
    let url = serve_proxy(state).await;
    let client = reqwest::Client::new();

    // Even the initiating request can disappear before the other runners arrive.
    drop(read_prefix(&client, &url).await);
    let (a, b, c, d) = tokio::join!(
        read_prefix(&client, &url),
        read_prefix(&client, &url),
        read_prefix(&client, &url),
        read_prefix(&client, &url),
    );
    assert!(!path.exists());
    assert_eq!(1, batches.load(Ordering::SeqCst));
    gate.notify_one();
    for resp in [a, b, c, d] {
        assert_eq!(&PAYLOAD[PREFIX..], resp.bytes().await.unwrap().as_ref());
    }
    assert_eq!(PAYLOAD, std::fs::read(path).unwrap());
    assert_eq!(1, batches.load(Ordering::SeqCst));
    assert_incoming_empty(cache.path());
    let stats = metrics.gather();
    assert!(stats.contains(r#"gitcacheproxy_lfs_duration_seconds_count{phase="fill"} 1"#));
    assert!(stats.contains(r#"gitcacheproxy_lfs_duration_seconds_count{phase="first_byte"} 5"#));
}

#[tokio::test]
async fn late_integrity_failure_truncates_every_stream_and_allows_retry() {
    let gate = Arc::new(Notify::new());
    let (addr, batches) = spawn_upstream(Mode::Paused(
        gate.clone(),
        b"the quick brown fox jumps over the lazy cat\n",
    ))
    .await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let url = serve_proxy(proxy_state(addr, cache.path(), metrics.clone())).await;
    let client = reqwest::Client::new();
    let a = read_prefix(&client, &url).await;
    let b = read_prefix(&client, &url).await;
    gate.notify_one();
    assert!(a.bytes().await.is_err());
    assert!(b.bytes().await.is_err());
    assert!(
        metrics
            .gather()
            .contains(r#"gitcacheproxy_lfs_objects_total{result="error"} 2"#)
    );
    assert!(!git_cache_proxy::repo::lfs_object_path(cache.path(), &oid_of(PAYLOAD)).exists());
    assert_incoming_empty(cache.path());
    let retry = read_prefix(&client, &url).await;
    assert_eq!(2, batches.load(Ordering::SeqCst));
    gate.notify_one();
    assert!(retry.bytes().await.is_err());
}

#[tokio::test]
async fn wrong_length_after_a_prefix_never_completes_the_response() {
    for bytes in [
        &PAYLOAD[..PREFIX],
        b"the quick brown fox jumps over the lazy dogs\n",
    ] {
        let gate = Arc::new(Notify::new());
        let (addr, _) = spawn_upstream(Mode::Paused(gate.clone(), bytes)).await;
        let cache = tempfile::tempdir().unwrap();
        let url = serve_proxy(proxy_state(addr, cache.path(), Arc::new(Metrics::new()))).await;
        let resp = read_prefix(&reqwest::Client::new(), &url).await;
        gate.notify_one();
        assert!(resp.bytes().await.is_err());
        assert!(!git_cache_proxy::repo::lfs_object_path(cache.path(), &oid_of(PAYLOAD)).exists());
        assert_incoming_empty(cache.path());
    }
}

#[tokio::test]
async fn disconnected_reader_leaves_a_fill_that_outlives_the_request() {
    let gate = Arc::new(Notify::new());
    let (addr, batches) = spawn_upstream(Mode::Paused(gate.clone(), PAYLOAD)).await;
    let cache = tempfile::tempdir().unwrap();
    let metrics = Arc::new(Metrics::new());
    let state = proxy_state(addr, cache.path(), metrics.clone());
    let oid = oid_of(PAYLOAD);
    let uri = format!("/{REPO}/info/lfs/objects/{oid}?size={}", PAYLOAD.len());
    let resp = object_get(state.clone(), &uri, None).await;
    assert_eq!(StatusCode::OK, resp.status());
    drop(resp);
    assert!(
        metrics
            .gather()
            .contains(r#"gitcacheproxy_lfs_objects_total{result="cancelled"} 1"#)
    );
    gate.notify_one();
    // No size means this cannot start another cold fill.
    let (path, _) = state
        .lfs
        .ensure_object(REPO, &oid, None, None)
        .await
        .unwrap();
    assert_eq!(PAYLOAD, std::fs::read(path).unwrap());
    assert_eq!(1, batches.load(Ordering::SeqCst));
    assert_incoming_empty(cache.path());
}

#[tokio::test]
async fn slow_reader_can_start_after_the_writer_renames_the_file() {
    let gate = Arc::new(Notify::new());
    let (addr, batches) = spawn_upstream(Mode::Paused(gate.clone(), PAYLOAD)).await;
    let cache = tempfile::tempdir().unwrap();
    let state = proxy_state(addr, cache.path(), Arc::new(Metrics::new()));
    let oid = oid_of(PAYLOAD);
    let uri = format!("/{REPO}/info/lfs/objects/{oid}?size={}", PAYLOAD.len());
    let slow = object_get(state.clone(), &uri, None).await;
    let fast = object_get(state, &uri, None).await;
    gate.notify_one();
    assert_eq!(PAYLOAD, body_bytes(fast).await);
    assert_incoming_empty(cache.path());
    assert_eq!(PAYLOAD, body_bytes(slow).await);
    assert_eq!(1, batches.load(Ordering::SeqCst));
}

#[tokio::test]
async fn idle_upstream_fails_the_body_and_cleans_up() {
    let (addr, _) = spawn_upstream(Mode::Paused(Arc::new(Notify::new()), PAYLOAD)).await;
    let cache = tempfile::tempdir().unwrap();
    let state = proxy_state(addr, cache.path(), Arc::new(Metrics::new()));
    let oid = oid_of(PAYLOAD);
    let uri = format!("/{REPO}/info/lfs/objects/{oid}?size={}", PAYLOAD.len());
    let resp = object_get(state, &uri, None).await;
    assert_eq!(StatusCode::OK, resp.status());
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(31)).await;
    tokio::time::resume();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX);
    assert!(
        timeout(Duration::from_secs(5), body)
            .await
            .unwrap()
            .is_err()
    );
    assert!(!git_cache_proxy::repo::lfs_object_path(cache.path(), &oid).exists());
    assert_incoming_empty(cache.path());
}

#[tokio::test]
async fn empty_object_is_verified_before_returning_success() {
    let (addr, _) = spawn_upstream(Mode::Empty).await;
    let cache = tempfile::tempdir().unwrap();
    let state = proxy_state(addr, cache.path(), Arc::new(Metrics::new()));
    for (oid, status) in [
        (oid_of(PAYLOAD), StatusCode::BAD_GATEWAY),
        (oid_of(b""), StatusCode::OK),
    ] {
        let uri = format!("/{REPO}/info/lfs/objects/{oid}?size=0");
        let resp = object_get(state.clone(), &uri, None).await;
        assert_eq!(status, resp.status());
        assert_eq!(
            status.is_success(),
            git_cache_proxy::repo::lfs_object_path(cache.path(), &oid).exists()
        );
    }
    assert_incoming_empty(cache.path());
}

// --- test helpers --------------------------------------------------------

const PREFIX: usize = 12;

async fn serve_proxy(state: AppState) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router(state)).await.unwrap() });
    format!(
        "http://{addr}/{REPO}/info/lfs/objects/{}?size={}",
        oid_of(PAYLOAD),
        PAYLOAD.len()
    )
}

async fn read_prefix(client: &reqwest::Client, url: &str) -> reqwest::Response {
    timeout(Duration::from_secs(5), async {
        let mut resp = client.get(url).send().await.unwrap();
        assert_eq!(StatusCode::OK, resp.status());
        assert_eq!(Some(PAYLOAD.len() as u64), resp.content_length());
        let mut prefix = Vec::new();
        while prefix.len() < PREFIX {
            prefix.extend_from_slice(&resp.chunk().await.unwrap().unwrap());
        }
        assert_eq!(&PAYLOAD[..PREFIX], prefix);
        resp
    })
    .await
    .expect("client must receive data while the upstream is paused")
}

fn assert_incoming_empty(root: &std::path::Path) {
    let dir = root
        .join(git_cache_proxy::repo::LFS_OBJECTS_DIR)
        .join(git_cache_proxy::lfs::INCOMING_DIR);
    assert_eq!(0, dir.read_dir().unwrap().count());
}

const REPO: &str = "group/repo.git";
const PAYLOAD: &[u8] = b"the quick brown fox jumps over the lazy dog\n";
/// A header the mock puts in the batch download action; the storage endpoint asserts
/// the proxy forwards it, proving batch-supplied object auth is honored.
const OBJECT_AUTH: &str = "X-Object-Auth: let-me-in";

/// How the mock upstream serves object storage, exercising the success and failure
/// paths (a corrupted object fails the integrity check; a missing one fails the GET).
#[derive(Clone)]
enum Mode {
    Ok,
    Empty,
    Paused(Arc<Notify>, &'static [u8]),
    Corrupt,
    Missing,
}

/// Shared state of the mock upstream: how many batch calls it has served (so a test
/// can prove a cache hit did not re-contact upstream) and how it serves objects.
#[derive(Clone)]
struct Upstream {
    addr: SocketAddr,
    batches: Arc<AtomicUsize>,
    mode: Mode,
}

fn oid_of(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    let mut s = String::new();
    use std::fmt::Write as _;
    for b in h.finalize() {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// The whole mock upstream: `POST <repo>/info/lfs/objects/batch` returns a download
/// action per requested object pointing at `GET <repo>/storage/<oid>`, which serves
/// the object bytes (or corrupted bytes) after checking the batch-supplied header.
async fn upstream_handler(State(up): State<Upstream>, req: Request<Body>) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();

    if parts.method == Method::POST && path.ends_with("/info/lfs/objects/batch") {
        up.batches.fetch_add(1, Ordering::SeqCst);
        let repo = path
            .trim_start_matches('/')
            .strip_suffix("/info/lfs/objects/batch")
            .unwrap_or("")
            .to_string();
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let req_json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let objects: Vec<serde_json::Value> = req_json["objects"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| {
                let oid = o["oid"].as_str().unwrap();
                let size = o["size"].as_u64().unwrap();
                let (k, v) = OBJECT_AUTH.split_once(": ").unwrap();
                serde_json::json!({
                    "oid": oid,
                    "size": size,
                    "actions": {
                        "download": {
                            "href": format!("http://{}/{repo}/storage/{oid}", up.addr),
                            "header": { k: v }
                        }
                    }
                })
            })
            .collect();
        let resp = serde_json::json!({ "transfer": "basic", "objects": objects });
        return (
            [(header::CONTENT_TYPE, "application/vnd.git-lfs+json")],
            serde_json::to_vec(&resp).unwrap(),
        )
            .into_response();
    }

    if parts.method == Method::GET && path.contains("/storage/") {
        // Prove the proxy forwarded the batch-supplied object authorization header.
        let (k, v) = OBJECT_AUTH.split_once(": ").unwrap();
        if parts.headers.get(k).and_then(|h| h.to_str().ok()) != Some(v) {
            return (StatusCode::UNAUTHORIZED, "missing object auth").into_response();
        }
        return match up.mode {
            Mode::Ok => (StatusCode::OK, PAYLOAD.to_vec()).into_response(),
            Mode::Empty => Body::empty().into_response(),
            Mode::Paused(gate, bytes) => {
                let (mut writer, reader) = tokio::io::duplex(bytes.len());
                tokio::spawn(async move {
                    writer.write_all(&bytes[..PREFIX]).await.unwrap();
                    gate.notified().await;
                    let _ = writer.write_all(&bytes[PREFIX..]).await;
                });
                Body::from_stream(ReaderStream::new(reader)).into_response()
            }
            Mode::Corrupt => (StatusCode::OK, b"tampered".to_vec()).into_response(),
            Mode::Missing => (StatusCode::NOT_FOUND, "gone").into_response(),
        };
    }

    (StatusCode::NOT_FOUND, "mock: unknown path").into_response()
}

/// Bind the mock upstream on an ephemeral port and start serving; returns its addr
/// and the shared batch counter.
async fn spawn_upstream(mode: Mode) -> (SocketAddr, Arc<AtomicUsize>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let batches = Arc::new(AtomicUsize::new(0));
    let state = Upstream {
        addr,
        batches: batches.clone(),
        mode,
    };
    let app = axum::Router::new()
        .fallback(any(upstream_handler))
        .with_state(state);
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, batches)
}

/// A proxy `AppState` whose LFS upstream is the mock at `addr`, cached under `cache`.
fn proxy_state(addr: SocketAddr, cache: &std::path::Path, metrics: Arc<Metrics>) -> AppState {
    let upstream = format!("http://{addr}");
    let idx = CacheIndex::new(cache.to_path_buf(), u64::MAX, metrics.clone());
    let cfg = GitConfig {
        fetch_ttl: Duration::from_secs(10),
        ..helpers::test_git_config()
    };
    AppState {
        cache: Arc::new(GitCache::new(cfg, metrics.clone(), Some(idx.clone()))),
        lfs: Arc::new(
            Lfs::new(
                LfsConfig {
                    upstream_base: upstream.clone(),
                    cache_root: cache.to_path_buf(),
                    upstream_auth_header: None,
                },
                Some(idx),
            )
            .with_fill_limit(1, metrics.clone()),
        ),
        upstream_base: upstream,
        cache_root: cache.to_path_buf(),
        auth: Arc::new(Auth::anonymous()),
        upstream_credential: UpstreamCredential::Static,
        max_decoded_body: 512 * 1024 * 1024,
        max_concurrent: 8,
        metrics,
    }
}

fn batch_body(oid: &str, size: usize) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{ "oid": oid, "size": size }],
    }))
    .unwrap()
}

async fn body_bytes(resp: Response) -> Vec<u8> {
    axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec()
}

/// `github` auth probing the mock at `validator`, revalidating every request.
fn provider_auth(validator: &str) -> Arc<Auth> {
    Arc::new(
        Auth::build(
            helpers::github_auth_config(validator, 0),
            Arc::new(Metrics::new()),
        )
        .unwrap(),
    )
}

/// Run a download batch for `oid` as a client holding `client-token`; returns
/// the rewritten href (as a request path) and its `Authorization` header.
async fn batch_grant(state: AppState, oid: &str) -> (String, String) {
    let resp = router(state)
        .oneshot(
            Request::post(format!("/{REPO}/info/lfs/objects/batch"))
                .header(header::HOST, "proxy.test:8080")
                .header(header::CONTENT_TYPE, "application/vnd.git-lfs+json")
                .header(header::AUTHORIZATION, "Bearer client-token")
                .body(Body::from(batch_body(oid, PAYLOAD.len())))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(&body_bytes(resp).await).unwrap();
    let download = &json["objects"][0]["actions"]["download"];
    assert_eq!(download["expires_in"], 900);
    let href = download["href"].as_str().unwrap();
    let path = href.strip_prefix("http://proxy.test:8080").unwrap();
    let authorization = download["header"]["Authorization"].as_str().unwrap();
    (path.to_string(), authorization.to_string())
}

async fn object_get(state: AppState, uri: &str, authorization: Option<&str>) -> Response {
    let mut req = Request::get(uri);
    if let Some(value) = authorization {
        req = req.header(header::AUTHORIZATION, value);
    }
    router(state)
        .oneshot(req.body(Body::empty()).unwrap())
        .await
        .unwrap()
}
