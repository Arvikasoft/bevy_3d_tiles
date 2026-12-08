//! Byte-source IO for 3D Tiles content.
//!
//! Adapts the basemap fetch layer's discipline to tile streaming:
//!
//! * **Never block the executor** — every wasm operation `.await`s a JS future
//!   inside a `spawn_local` task (a task that awaits forever starves bevy's own
//!   asset futures on the single wasm thread). Results drain into the ECS per
//!   frame over a crossbeam channel.
//! * **Range requests against a single blob URL** — the `.3tz` reader
//!   ([`super::archive`]) issues byte-range reads ([`ByteSource::read`]);
//!   exploded tilesets fetch whole entries ([`ByteSource::read_all_abortable`] /
//!   [`TilesetSource::Exploded`]).
//! * Native gets a real implementation (filesystem + blocking reqwest on a
//!   worker thread) instead of basemap's fail-fast stub, because the fixture
//!   must render natively too.
//!
//! On top of that:
//! * **Cache-Storage CAS** for whole-entry reads ([`TilesetSource::read_entry_cached`]):
//!   keyed by the SAS-stripped archive/base URL + entry path (asset blobs are
//!   hash-named and immutable, mirroring the host's whole-file asset cache).
//!   The ranged *open* path (index/suffix reads) is never cached — only
//!   complete entries are.
//! * **Root query and request headers** ([`crate::TileRequestHeaders`]): an
//!   exploded tileset's root query and the host's headers ride only on
//!   requests to the root's own scheme, host and port (the entry join checks
//!   every URL and fails closed), and a source that carries either never uses
//!   the cache.
//! * **Abort plumbing** ([`AbortHandle`] + the generation-keyed registry): the
//!   scheduler cancels the actual network transfer of a request that fell out
//!   of the cut, not just its slot state. wasm wires a real `AbortController`
//!   into every fetch; native checks a flag between range requests (blocking
//!   reqwest can't be interrupted mid-transfer — tiles are MBs, good enough).

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use crate::api::TileRequestHeaders;

/// IO failure for a tile/tileset byte source.
#[derive(Debug, Clone, thiserror::Error)]
pub enum FetchError {
    #[error("http error: {0}")]
    Http(String),
    #[error("io error: {0}")]
    Io(String),
    #[error("range out of bounds: {start}+{len} > {size}")]
    OutOfRange { start: u64, len: u64, size: u64 },
    #[error("request aborted (fell out of the cut)")]
    Aborted,
    #[error("daily request cap reached ({0}) — live tile streaming halted")]
    BudgetExhausted(u32),
}

impl FetchError {
    /// Whether a bounded retry is worth attempting: transport-level failures
    /// (connection reset, DNS, CDN hiccup — an `Http` error with no HTTP
    /// status) and 5xx / 408 / 429 responses. A 404 (or any other 4xx) is a
    /// real answer from the server and stays terminal — the scheduler marks
    /// the tile `Failed` for the tileset's lifetime, which is correct for
    /// content that genuinely isn't there and disastrous for a one-frame
    /// origin blip (the BASEMAP-TILING "any failed fetch is terminal" risk).
    pub fn is_transient(&self) -> bool {
        match self {
            // Both HTTP backends format status failures as "status {n} …"
            // (this file owns every construction site), so classify off that;
            // no status marker means the request never got an HTTP answer.
            FetchError::Http(msg) => match parse_status_code(msg) {
                Some(code) => matches!(code, 500..=599 | 408 | 429),
                None => true,
            },
            _ => false,
        }
    }
}

/// Extract `NNN` from this file's own `"status NNN …"` error strings.
fn parse_status_code(msg: &str) -> Option<u16> {
    let rest = msg.split("status ").nth(1)?;
    rest.split(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|s| !s.is_empty())?
        .parse()
        .ok()
}

/// Async backoff between retry attempts. wasm must yield to the event loop
/// (`TimeoutFuture`); native fetch tasks each own a `spawn_io` worker thread
/// where blocking is already the platform idiom (blocking reqwest).
async fn backoff_sleep(ms: u32) {
    #[cfg(target_arch = "wasm32")]
    gloo_timers::future::TimeoutFuture::new(ms).await;
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::sleep(std::time::Duration::from_millis(ms as u64));
}

// ── Cancellation ─────────────────────────────────────────────────────────────

/// Cross-platform cancellation token for one tile request. Cheap to clone —
/// clones share the same underlying controller/flag.
#[derive(Debug, Clone)]
pub struct AbortHandle {
    #[cfg(target_arch = "wasm32")]
    controller: web_sys::AbortController,
    #[cfg(not(target_arch = "wasm32"))]
    flag: Arc<std::sync::atomic::AtomicBool>,
}

impl AbortHandle {
    pub fn new() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            // AbortController::new only fails in pathological environments;
            // degrade to a dummy that can never be constructed — unwrap is the
            // pragmatic choice (the basemap fetch layer makes the same call).
            Self {
                controller: web_sys::AbortController::new().expect("AbortController"),
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            }
        }
    }

    pub fn trigger(&self) {
        #[cfg(target_arch = "wasm32")]
        self.controller.abort();
        #[cfg(not(target_arch = "wasm32"))]
        self.flag.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn is_triggered(&self) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.controller.signal().aborted()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.flag.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn signal(&self) -> web_sys::AbortSignal {
        self.controller.signal()
    }
}

impl Default for AbortHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// Bail out early when the request was cancelled.
fn check_abort(abort: Option<&AbortHandle>) -> Result<(), FetchError> {
    match abort {
        Some(a) if a.is_triggered() => Err(FetchError::Aborted),
        _ => Ok(()),
    }
}

// Generation-keyed abort registry. Lives OUTSIDE the ECS: on wasm an
// `AbortController` is a JS object (not `Send`), so it can't sit in a
// `Resource` slot — the scheduler talks to in-flight tasks through this map
// instead. wasm is single-threaded (`thread_local` suffices); native tasks run
// on worker threads (mutexed map).
#[cfg(target_arch = "wasm32")]
thread_local! {
    static ABORTS: std::cell::RefCell<std::collections::HashMap<u64, AbortHandle>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}
#[cfg(not(target_arch = "wasm32"))]
static ABORTS: std::sync::Mutex<Option<std::collections::HashMap<u64, AbortHandle>>> =
    std::sync::Mutex::new(None);

/// Create + register the abort handle for a request generation.
pub fn register_abort(generation: u64) -> AbortHandle {
    let handle = AbortHandle::new();
    #[cfg(target_arch = "wasm32")]
    ABORTS.with(|m| m.borrow_mut().insert(generation, handle.clone()));
    #[cfg(not(target_arch = "wasm32"))]
    ABORTS
        .lock()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(generation, handle.clone());
    handle
}

/// Abort the in-flight request of `generation` (no-op when already finished).
pub fn trigger_abort(generation: u64) {
    #[cfg(target_arch = "wasm32")]
    ABORTS.with(|m| {
        if let Some(h) = m.borrow().get(&generation) {
            h.trigger();
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(map) = ABORTS.lock().unwrap().as_ref()
        && let Some(h) = map.get(&generation)
    {
        h.trigger();
    }
}

/// Drop a finished request's registry entry (called by the task on completion).
pub fn unregister_abort(generation: u64) {
    #[cfg(target_arch = "wasm32")]
    ABORTS.with(|m| {
        m.borrow_mut().remove(&generation);
    });
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(map) = ABORTS.lock().unwrap().as_mut() {
        map.remove(&generation);
    }
}

/// A random-access byte source: an in-memory buffer (tests), a local file
/// (native dev + unit tests over the committed fixture), or an HTTP URL
/// (range-GETs on wasm via `gloo-net`, blocking reqwest on native).
///
/// `Debug` prints a URL without its query, fragment or userinfo, and `Mem`
/// by its length.
#[derive(Clone)]
pub enum ByteSource {
    Mem(Arc<Vec<u8>>),
    File(PathBuf),
    Http(String),
    /// Test-only: `Mem` plus a request counter, for asserting round-trip
    /// budgets (the `.3tz` fast-open contract in `archive.rs`).
    #[cfg(test)]
    Counting(Arc<Vec<u8>>, Arc<std::sync::atomic::AtomicUsize>),
}

impl std::fmt::Debug for ByteSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ByteSource::Mem(buf) => write!(f, "Mem({} bytes)", buf.len()),
            ByteSource::File(path) => f.debug_tuple("File").field(path).finish(),
            ByteSource::Http(url) => f.debug_tuple("Http").field(&redact_url(url)).finish(),
            #[cfg(test)]
            ByteSource::Counting(buf, _) => write!(f, "Counting({} bytes)", buf.len()),
        }
    }
}

impl ByteSource {
    /// Total size in bytes. For HTTP this costs one HEAD (or suffix-range)
    /// request; callers should prefer [`ByteSource::read_suffix`] when they
    /// want the tail anyway.
    pub async fn size(&self) -> Result<u64, FetchError> {
        match self {
            ByteSource::Mem(buf) => Ok(buf.len() as u64),
            ByteSource::File(path) => std::fs::metadata(path)
                .map(|m| m.len())
                .map_err(|e| FetchError::Io(format!("{}: {e}", path.display()))),
            ByteSource::Http(url) => http_size(url, None).await,
            #[cfg(test)]
            ByteSource::Counting(inner, _) => Ok(inner.len() as u64),
        }
    }

    /// Read exactly `len` bytes at absolute offset `start`.
    pub async fn read(&self, start: u64, len: u64) -> Result<Vec<u8>, FetchError> {
        self.read_abortable(start, len, None).await
    }

    /// [`Self::read`] with an optional cancellation token.
    pub async fn read_abortable(
        &self,
        start: u64,
        len: u64,
        abort: Option<&AbortHandle>,
    ) -> Result<Vec<u8>, FetchError> {
        self.read_with(start, len, abort, None).await
    }

    /// [`Self::read_abortable`] with the request headers of an HTTP source.
    pub(crate) async fn read_with(
        &self,
        start: u64,
        len: u64,
        abort: Option<&AbortHandle>,
        headers: Option<&TileRequestHeaders>,
    ) -> Result<Vec<u8>, FetchError> {
        check_abort(abort)?;
        match self {
            ByteSource::Mem(buf) => {
                let size = buf.len() as u64;
                let end = start
                    .checked_add(len)
                    .filter(|&e| e <= size)
                    .ok_or(FetchError::OutOfRange { start, len, size })?;
                Ok(buf[start as usize..end as usize].to_vec())
            }
            ByteSource::File(path) => {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(path)
                    .map_err(|e| FetchError::Io(format!("{}: {e}", path.display())))?;
                f.seek(SeekFrom::Start(start))
                    .map_err(|e| FetchError::Io(e.to_string()))?;
                let mut out = vec![0u8; len as usize];
                f.read_exact(&mut out)
                    .map_err(|e| FetchError::Io(format!("short read at {start}+{len}: {e}")))?;
                Ok(out)
            }
            ByteSource::Http(url) => http_range(url, start, len, abort, headers).await,
            #[cfg(test)]
            ByteSource::Counting(inner, hits) => {
                hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let size = inner.len() as u64;
                let end = start
                    .checked_add(len)
                    .filter(|&e| e <= size)
                    .ok_or(FetchError::OutOfRange { start, len, size })?;
                Ok(inner[start as usize..end as usize].to_vec())
            }
        }
    }

    /// Read the FIRST `n` bytes, clamped to the source size — the speculative
    /// half of the two-request `.3tz` open (see [`super::archive::Archive3tz`]).
    /// One request on HTTP; a short read is expected, not an error, when the
    /// source is smaller than `n` (Azure/S3 answer an explicit range past EOF
    /// with `206` + the available bytes).
    pub async fn read_prefix(&self, n: u64) -> Result<Vec<u8>, FetchError> {
        self.read_prefix_with(n, None).await
    }

    /// [`Self::read_prefix`] with the request headers of an HTTP source.
    pub(crate) async fn read_prefix_with(
        &self,
        n: u64,
        headers: Option<&TileRequestHeaders>,
    ) -> Result<Vec<u8>, FetchError> {
        match self {
            ByteSource::Mem(buf) => Ok(buf[..buf.len().min(n as usize)].to_vec()),
            ByteSource::File(path) => {
                use std::io::Read;
                let f = std::fs::File::open(path)
                    .map_err(|e| FetchError::Io(format!("{}: {e}", path.display())))?;
                let mut out = Vec::new();
                f.take(n)
                    .read_to_end(&mut out)
                    .map_err(|e| FetchError::Io(e.to_string()))?;
                Ok(out)
            }
            ByteSource::Http(url) => match http_range(url, 0, n, None, headers).await {
                // A range-less dev server 200s the whole body and the strict
                // slice in http_range rejects short files — take ≤ n instead.
                Err(FetchError::OutOfRange { .. }) => {
                    let mut all = self.read_all_with(None, headers).await?;
                    all.truncate(n as usize);
                    Ok(all)
                }
                other => other.map(|mut b| {
                    b.truncate(n as usize);
                    b
                }),
            },
            #[cfg(test)]
            ByteSource::Counting(inner, hits) => {
                hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(inner[..inner.len().min(n as usize)].to_vec())
            }
        }
    }

    /// Read the last `n` bytes, returning `(tail_bytes, total_size)`. One
    /// request on HTTP (suffix range); the tail may be shorter than `n` when
    /// the source itself is.
    pub async fn read_suffix(&self, n: u64) -> Result<(Vec<u8>, u64), FetchError> {
        self.read_suffix_with(n, None).await
    }

    /// [`Self::read_suffix`] with the request headers of an HTTP source.
    pub(crate) async fn read_suffix_with(
        &self,
        n: u64,
        headers: Option<&TileRequestHeaders>,
    ) -> Result<(Vec<u8>, u64), FetchError> {
        match self {
            ByteSource::Http(url) => http_suffix(url, n, headers).await,
            #[cfg(test)]
            ByteSource::Counting(inner, hits) => {
                hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let size = inner.len() as u64;
                let n = n.min(size) as usize;
                Ok((inner[inner.len() - n..].to_vec(), size))
            }
            _ => {
                let size = self.size().await?;
                let n = n.min(size);
                let bytes = self.read(size - n, n).await?;
                Ok((bytes, size))
            }
        }
    }

    /// Read the whole source (exploded-tileset entries; plain GET on HTTP),
    /// with an optional cancellation token.
    pub async fn read_all_abortable(
        &self,
        abort: Option<&AbortHandle>,
    ) -> Result<Vec<u8>, FetchError> {
        self.read_all_with(abort, None).await
    }

    /// [`Self::read_all_abortable`] with the request headers of an HTTP source.
    pub(crate) async fn read_all_with(
        &self,
        abort: Option<&AbortHandle>,
        headers: Option<&TileRequestHeaders>,
    ) -> Result<Vec<u8>, FetchError> {
        check_abort(abort)?;
        match self {
            #[cfg(test)]
            ByteSource::Counting(inner, hits) => {
                hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(inner.as_ref().clone())
            }
            ByteSource::Mem(buf) => Ok(buf.as_ref().clone()),
            ByteSource::File(path) => {
                std::fs::read(path).map_err(|e| FetchError::Io(format!("{}: {e}", path.display())))
            }
            ByteSource::Http(url) => http_get_all(url, abort, headers).await,
        }
    }
}

// ── Root query and request headers ───────────────────────────────────────────

/// A URL fit for a log line, an error or a `Debug` print: cut at the first
/// `?` or `#`, and without a `user:password@` in the authority. The authority
/// starts after a leading run of two or more `/` or `\` (a browser reads
/// `\\h` and `/\h` as `//h`), or after a scheme of two or more characters
/// and its `:` and a run of `/` or `\`, a run that may be empty for `http`
/// and `https` (a browser reads `https:\\h`, `https:/h` and `https:h` as
/// `https://h`). A one-letter scheme is a Windows drive, so a path such as
/// `C:\a@b\x` stays as it is. Like a browser, it first drops leading control
/// bytes and spaces and every tab, CR and LF (` https://u@h` and
/// `ht\ttps://u@h` carry a userinfo too).
pub(crate) fn redact_url(url: &str) -> Cow<'_, str> {
    let url = url.trim_start_matches(|c: char| c <= ' ');
    if url.contains(['\t', '\n', '\r']) {
        let clean: String = url
            .chars()
            .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
            .collect();
        return Cow::Owned(redact_url(&clean).into_owned());
    }
    let cut = &url[..url.find(['?', '#']).unwrap_or(url.len())];
    let slashes = |s: &str| s.len() - s.trim_start_matches(['/', '\\']).len();
    let lead = slashes(cut);
    let host_start = if lead >= 2 {
        Some(lead)
    } else {
        cut.find(':').and_then(|colon| {
            let scheme = &cut[..colon];
            let n = slashes(&cut[colon + 1..]);
            (scheme.len() >= 2
                && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
                && (n > 0
                    || scheme.eq_ignore_ascii_case("http")
                    || scheme.eq_ignore_ascii_case("https")))
            .then_some(colon + 1 + n)
        })
    };
    if let Some(host_start) = host_start {
        let host_end = cut[host_start..]
            .find(['/', '\\'])
            .map_or(cut.len(), |i| host_start + i);
        if let Some(user) = cut[host_start..host_end].rfind('@') {
            return Cow::Owned(format!(
                "{}{}",
                &cut[..host_start],
                &cut[host_start + user + 1..]
            ));
        }
    }
    Cow::Borrowed(cut)
}

/// `(url without fragment and query, query)`. The fragment is cut first, so
/// a `?` behind a `#` is not a query. An empty query is `None`.
fn split_query(url: &str) -> (&str, Option<&str>) {
    let url = &url[..url.find('#').unwrap_or(url.len())];
    match url.split_once('?') {
        Some((path, query)) => (path, Some(query).filter(|q| !q.is_empty())),
        None => (url, None),
    }
}

/// The query of an entry request: the root query, byte for byte, minus every
/// root pair whose name the entry query also sets, then the entry query. So
/// the entry's value wins, a repeated root name (`a=1&a=2`) keeps all its
/// values, and nothing is decoded or re-encoded. Names compare as raw bytes.
fn merge_query(root: &str, entry: Option<&str>) -> String {
    let Some(entry) = entry else {
        return root.to_string();
    };
    fn name(pair: &str) -> &str {
        pair.split('=').next().unwrap_or(pair)
    }
    let overridden: Vec<&str> = entry
        .split('&')
        .map(name)
        .filter(|n| !n.is_empty())
        .collect();
    let mut out = root
        .split('&')
        .filter(|pair| !overridden.contains(&name(pair)))
        .collect::<Vec<_>>()
        .join("&");
    if !out.is_empty() {
        out.push('&');
    }
    out.push_str(entry);
    out
}

/// The origin of a URL the way a browser reads it, or `None` when it cannot
/// be told (the caller then sends no credential). `Some("")` is the page's
/// own origin (a path-relative or root-relative URL); an absolute `http(s)`
/// URL gives `scheme://authority`, lowercased. Like a browser: tab, LF and CR
/// are dropped, leading spaces are dropped and `\` reads as `/`. Any other
/// control byte, a protocol-relative `//host`, another scheme, or an empty
/// authority is `None`.
fn origin(url: &str) -> Option<String> {
    let mut clean = String::with_capacity(url.len());
    for c in url.chars() {
        match c {
            '\t' | '\n' | '\r' => {}
            '\\' => clean.push('/'),
            c if c.is_ascii_control() => return None,
            c => clean.push(c),
        }
    }
    let clean = clean.trim_start_matches(' ');
    if let Some(colon) = clean.find([':', '/', '?', '#'])
        && clean[colon..].starts_with(':')
    {
        let scheme = &clean[..colon];
        let scheme_shaped = scheme.starts_with(|c: char| c.is_ascii_alphabetic())
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
        if scheme_shaped {
            let scheme = scheme.to_ascii_lowercase();
            let rest = clean[colon + 1..].strip_prefix("//")?;
            let authority = &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())];
            if !matches!(scheme.as_str(), "http" | "https") || authority.is_empty() {
                return None;
            }
            return Some(format!("{scheme}://{}", authority.to_ascii_lowercase()));
        }
    }
    if clean.starts_with("//") {
        return None;
    }
    Some(String::new())
}

/// Whether `url` has the same scheme, host and port as `root` (see
/// [`origin`]; a different spelling of the same authority, such as an
/// explicit default port or a userinfo, counts as different). Fails closed.
pub(crate) fn same_origin(root: &str, url: &str) -> bool {
    matches!((origin(root), origin(url)), (Some(a), Some(b)) if a == b)
}

/// Header names the crate refuses from a host: the ones a browser forbids
/// scripts to set (so native and web behave alike), and `Range`, which the
/// crate owns. Compared ASCII case-insensitively.
const RESERVED_HEADERS: &[&str] = &[
    "accept-charset",
    "accept-encoding",
    "access-control-request-headers",
    "access-control-request-method",
    "connection",
    "content-length",
    "cookie",
    "cookie2",
    "date",
    "dnt",
    "expect",
    "host",
    "keep-alive",
    "origin",
    "range",
    "referer",
    "set-cookie",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "via",
];

/// The longest header name the crate sends (the native HTTP stack's limit).
const MAX_HEADER_NAME_LEN: usize = u16::MAX as usize;

/// Call the host's header hook for one request and check what it returned.
/// A bad header is a terminal [`FetchError::Io`] that names the header but
/// never its value (an unusable name is named by its length only).
pub(crate) fn checked_headers(
    hook: &TileRequestHeaders,
    url: &str,
) -> Result<Vec<(String, String)>, FetchError> {
    let headers = (hook.0)(url);
    let tchar = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
    let reject = |why: &str, name: &str| {
        FetchError::Io(format!("request header rejected: {why} ('{name}')"))
    };
    for (i, (name, value)) in headers.iter().enumerate() {
        // The native HTTP stack refuses a longer name with an error that
        // looks like a transport failure, which would be retried.
        if name.is_empty() || name.len() > MAX_HEADER_NAME_LEN || !name.bytes().all(tchar) {
            return Err(FetchError::Io(format!(
                "request header rejected: a name of {} bytes is not an HTTP token",
                name.len()
            )));
        }
        let lower = name.to_ascii_lowercase();
        if RESERVED_HEADERS.contains(&lower.as_str())
            || lower.starts_with("proxy-")
            || lower.starts_with("sec-")
        {
            return Err(reject("the name is reserved", name));
        }
        if headers[..i]
            .iter()
            .any(|(n, _)| n.eq_ignore_ascii_case(name))
        {
            return Err(reject("the name repeats", name));
        }
        if !value
            .bytes()
            .all(|b| b == b'\t' || (b' '..=b'~').contains(&b))
        {
            return Err(reject(
                "the value has a byte outside visible ASCII, space and tab",
                name,
            ));
        }
    }
    Ok(headers)
}

/// The exploded base for a tileset spec. A URL (`is_url`) loses its fragment
/// and keeps its query behind the base path (`https://h/dir?sig=…`); a
/// native directory path is taken as it is, `#` and `?` included.
pub(crate) fn exploded_base(spec: &str, is_url: bool) -> ExplodedBase {
    let base_of = |path: &str| {
        path.strip_suffix("tileset.json")
            .unwrap_or(path)
            .trim_end_matches('/')
            .to_string()
    };
    if !is_url {
        return ExplodedBase::Dir(base_of(spec).into());
    }
    let (path, query) = split_query(spec);
    let base = base_of(path);
    ExplodedBase::Url(match query {
        Some(query) => format!("{base}?{query}"),
        None => base,
    })
}

// ── Live sessioned sources (Google P3DT) ─────────────────────────────────────

/// Per-day budget of **billable session-opening (root) requests** for a live
/// source. Google meters Photorealistic 3D Tiles on root tileset requests
/// only — requests carrying a `session` token are free and unmetered — so
/// that is the unit counted here (charging every fetch tripped a 2000 cap in
/// one world load). The denormalized `daily_request_cap` from the layer row is
/// a HARD client-side stop (a guard against runaway API cost); `cap == 0`
/// means no client-side limit. On wasm the count persists across reloads in
/// `localStorage` under a UTC-date key, so "daily" survives a refresh.
#[derive(Debug)]
pub struct BudgetCounter {
    used: std::sync::atomic::AtomicU32,
    cap: u32,
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    persist_key: Option<String>,
}

impl BudgetCounter {
    pub fn new(cap: u32, persist_label: Option<&str>) -> Self {
        let persist_key = persist_label.map(|l| format!("tt-p3dt-budget:{l}:{}", utc_date()));
        let used = persist_key
            .as_deref()
            .and_then(local_storage_get_u32)
            .unwrap_or(0);
        Self {
            used: std::sync::atomic::AtomicU32::new(used),
            cap,
            persist_key,
        }
    }

    /// Count one request. `Err(cap)` when the budget is exhausted — the
    /// request must not be issued.
    pub fn try_acquire(&self) -> Result<u32, u32> {
        use std::sync::atomic::Ordering;
        if self.cap > 0 && self.used.load(Ordering::Relaxed) >= self.cap {
            return Err(self.cap);
        }
        let now = self.used.fetch_add(1, Ordering::Relaxed) + 1;
        #[cfg(target_arch = "wasm32")]
        if let Some(key) = &self.persist_key {
            local_storage_set_u32(key, now);
        }
        Ok(now)
    }

    pub fn used(&self) -> u32 {
        self.used.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn exhausted(&self) -> bool {
        self.cap > 0 && self.used() >= self.cap
    }

    pub fn cap(&self) -> u32 {
        self.cap
    }
}

/// Today's UTC date as `YYYY-MM-DD` (browser clock on wasm, system on native).
fn utc_date() -> String {
    #[cfg(target_arch = "wasm32")]
    {
        let iso: String = js_sys::Date::new_0().to_iso_string().into();
        iso.chars().take(10).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Days-since-epoch → civil date (Howard Hinnant's algorithm) — no
        // chrono dependency for a log label.
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let z = secs as i64 / 86_400 + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = if m <= 2 { y + 1 } else { y };
        format!("{y:04}-{m:02}-{d:02}")
    }
}

#[cfg(target_arch = "wasm32")]
fn local_storage_get_u32(key: &str) -> Option<u32> {
    web_sys::window()?
        .local_storage()
        .ok()??
        .get_item(key)
        .ok()?
        .and_then(|v| v.parse().ok())
}

#[cfg(not(target_arch = "wasm32"))]
fn local_storage_get_u32(_key: &str) -> Option<u32> {
    None
}

#[cfg(target_arch = "wasm32")]
fn local_storage_set_u32(key: &str, value: u32) {
    if let Some(storage) = web_sys::window().and_then(|w| w.local_storage().ok().flatten()) {
        let _ = storage.set_item(key, &value.to_string());
    }
}

/// A live, sessioned, budget-capped tileset endpoint — Google Photorealistic
/// 3D Tiles. Every entry request carries the org's API key and the
/// session token (extracted from the first content URI the root tileset
/// returns; all subsequent requests must echo it). Content is **never**
/// CAS-cached and never stored — the ToS forbids persistence; the renderer
/// honours per-fetch in-memory use only.
///
/// `Debug` prints the base and the budget, never the key or the session.
pub struct LiveSession {
    /// Scheme + host of the root URL (e.g. `https://tile.googleapis.com`).
    base: String,
    key: String,
    session: std::sync::Mutex<Option<String>>,
    budget: BudgetCounter,
}

impl std::fmt::Debug for LiveSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveSession")
            .field("base", &self.base)
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

impl LiveSession {
    /// `root_url` = the full root-tileset URL; the key is appended per
    /// request (never stored inside entry URIs).
    pub fn new(root_url: &str, key: String, budget: BudgetCounter) -> Self {
        let base = root_url
            .find("://")
            .and_then(|at| {
                root_url[at + 3..]
                    .find('/')
                    .map(|slash| &root_url[..at + 3 + slash])
            })
            .unwrap_or(root_url)
            .to_string();
        Self {
            base,
            key,
            session: std::sync::Mutex::new(None),
            budget,
        }
    }

    pub fn budget(&self) -> &BudgetCounter {
        &self.budget
    }

    /// Adopt the session token discovered in a tileset's content URIs.
    pub fn set_session(&self, token: String) {
        *self.session.lock().unwrap() = Some(token);
    }

    pub fn has_session(&self) -> bool {
        self.session.lock().unwrap().is_some()
    }

    /// Resolve an entry URI to the full request URL: absolute URLs pass
    /// through, absolute paths join the base host; `key` (and `session`,
    /// once known) are appended unless the URI already carries them.
    fn entry_url(&self, uri: &str) -> String {
        let mut url = if uri.starts_with("http://") || uri.starts_with("https://") {
            uri.to_string()
        } else {
            format!("{}/{}", self.base, uri.trim_start_matches('/'))
        };
        let mut append = |k: &str, v: &str| {
            let marker = format!("{k}=");
            let has = url
                .split_once('?')
                .map(|(_, q)| q.split('&').any(|p| p.starts_with(&marker)))
                .unwrap_or(false);
            if !has {
                url.push(if url.contains('?') { '&' } else { '?' });
                url.push_str(&marker);
                url.push_str(v);
            }
        };
        append("key", &self.key);
        let session = self.session.lock().unwrap().clone();
        if let Some(session) = session {
            append("session", &session);
        }
        url
    }
}

/// Whether a resolved request URL carries a `session` query parameter — the
/// marker that Google serves it unmetered inside a root request's session.
fn has_session_param(url: &str) -> bool {
    url.split_once('?')
        .map(|(_, q)| q.split('&').any(|p| p.starts_with("session=")))
        .unwrap_or(false)
}

/// Extract the `session` query parameter from a (relative or absolute) URI.
pub fn extract_session_param(uri: &str) -> Option<String> {
    let (_, query) = uri.split_once('?')?;
    let query = query.split('#').next().unwrap_or(query);
    query
        .split('&')
        .find_map(|p| p.strip_prefix("session="))
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Where a tileset's entries come from: a directory/base-URL of loose files
/// (`tileset.json` + relative content URIs), a packed `.3tz` archive
/// (range-streamed; see [`super::archive::Archive3tz`]), or a live sessioned
/// endpoint (Google P3DT — keyed, budget-capped, never cached).
#[derive(Debug, Clone)]
pub enum TilesetSource {
    /// Base location; entry `uri`s resolve relative to it.
    Exploded(ExplodedBase),
    Archive(Arc<super::archive::Archive3tz>),
    Live(Arc<LiveSession>),
}

/// Base for an exploded tileset: a native directory or an HTTP base URL.
///
/// `Debug` prints a URL without its query, fragment or userinfo.
#[derive(Clone)]
pub enum ExplodedBase {
    Dir(PathBuf),
    /// The base path WITHOUT a trailing slash (the entry join inserts it),
    /// then optionally `?` and the root query, which the entry requests that
    /// pass the origin check carry.
    Url(String),
}

impl std::fmt::Debug for ExplodedBase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExplodedBase::Dir(dir) => f.debug_tuple("Dir").field(dir).finish(),
            ExplodedBase::Url(base) => f.debug_tuple("Url").field(&redact_url(base)).finish(),
        }
    }
}

impl ExplodedBase {
    /// The request for one entry, and whether the tileset's credentials (its
    /// root query, its request headers) ride on it. An entry is joined as a
    /// path under the base. With credentials to carry, the entry loses its
    /// fragment, its query is merged into the root query ([`merge_query`]),
    /// and the result must pass [`same_origin`] against the base; when it
    /// does not, the plain join is requested with no credential. With nothing
    /// to carry, the plain join is the request, as it always was.
    fn request(&self, rel: &str, has_headers: bool) -> (ByteSource, bool) {
        let rel = rel.trim_start_matches('/');
        let base = match self {
            ExplodedBase::Dir(dir) => return (ByteSource::File(dir.join(rel)), false),
            ExplodedBase::Url(base) => base,
        };
        let (path, root_query) = match base.split_once('?') {
            Some((path, query)) => (path, Some(query).filter(|q| !q.is_empty())),
            None => (base.as_str(), None),
        };
        let path = path.trim_end_matches('/');
        let plain = format!("{path}/{rel}");
        if root_query.is_none() && !has_headers {
            return (ByteSource::Http(plain), false);
        }
        let (rel_path, rel_query) = split_query(rel);
        let query = match root_query {
            Some(root) => Some(merge_query(root, rel_query)),
            None => rel_query.map(str::to_string),
        };
        let url = match query {
            Some(query) => format!("{path}/{rel_path}?{query}"),
            None => format!("{path}/{rel_path}"),
        };
        if same_origin(path, &url) {
            (ByteSource::Http(url), true)
        } else {
            (ByteSource::Http(plain), false)
        }
    }
}

impl TilesetSource {
    /// Fetch one entry (e.g. `"tileset.json"`, `"content/3/2/1.glb"`) by its
    /// tileset-relative URI.
    pub async fn read_entry(&self, uri: &str) -> Result<Vec<u8>, FetchError> {
        self.read_entry_raw(uri, None, None).await
    }

    async fn read_entry_raw(
        &self,
        uri: &str,
        abort: Option<&AbortHandle>,
        headers: Option<&TileRequestHeaders>,
    ) -> Result<Vec<u8>, FetchError> {
        match self {
            TilesetSource::Exploded(base) => {
                let (source, credentials) = base.request(uri, headers.is_some());
                let headers = headers.filter(|_| credentials);
                source.read_all_with(abort, headers).await
            }
            TilesetSource::Archive(ar) => {
                ar.read_entry_abortable(uri, abort)
                    .await
                    .map_err(|e| match e {
                        super::archive::ArchiveError::Fetch(FetchError::Aborted) => {
                            FetchError::Aborted
                        }
                        e => FetchError::Io(format!("3tz entry {uri}: {e}")),
                    })
            }
            TilesetSource::Live(live) => {
                let url = live.entry_url(uri);
                // Google meters P3DT on root tileset requests only; a request
                // carrying a `session` token is served free within that root
                // request's session. Charge the daily budget for
                // session-opening requests alone, so the cap is denominated
                // in the billable unit.
                if !has_session_param(&url) {
                    live.budget
                        .try_acquire()
                        .map_err(FetchError::BudgetExhausted)?;
                }
                ByteSource::Http(url).read_all_abortable(abort).await
            }
        }
    }

    /// [`Self::read_entry`] through the content-addressed Cache Storage layer
    /// (wasm; a pass-through elsewhere), with optional cancellation.
    ///
    /// Cache key = SAS-stripped source URL + `/` + entry path. Asset blobs are
    /// hash-named (`…/whole/<hash>.3tz`) and mirror prefixes are
    /// version-scoped, so the key is content-addressed and survives SAS
    /// rotation — same scheme as the host's whole-file asset cache.
    pub async fn read_entry_cached(
        &self,
        uri: &str,
        abort: Option<&AbortHandle>,
    ) -> Result<Vec<u8>, FetchError> {
        self.read_entry_cached_with(uri, abort, None).await
    }

    /// [`Self::read_entry_cached`] with the request headers of an exploded
    /// source (an archive carries its own, from [`Archive3tz::open_with`]). A
    /// read with headers never touches the cache.
    ///
    /// [`Archive3tz::open_with`]: super::archive::Archive3tz::open_with
    pub(crate) async fn read_entry_cached_with(
        &self,
        uri: &str,
        abort: Option<&AbortHandle>,
        headers: Option<&TileRequestHeaders>,
    ) -> Result<Vec<u8>, FetchError> {
        // Live sources (Google P3DT) BYPASS the CAS entirely: the ToS forbids
        // persisting tile content — a test pins this, don't "optimize".
        if matches!(self, TilesetSource::Live(_)) {
            return self.read_entry_raw(uri, abort, None).await;
        }
        // Content fetched with a credential is never cached: a later attach
        // without that credential must not be served it.
        let key = self.cache_key(uri, headers.is_some());
        #[cfg(target_arch = "wasm32")]
        if let Some(key) = &key
            && let Some(bytes) = cache_get(key).await
        {
            return Ok(bytes);
        }
        // Bounded transient-fault retry. Every runtime tile fetch (root open,
        // external-tileset graft, content) funnels through here, and a failure
        // that escapes marks the tile terminally `Failed` — so a CDN 502 or a
        // dropped connection must get a second chance before that verdict.
        // Terminal-by-design stays terminal: non-transient errors (404 …),
        // aborts, and Live sources (each attempt would double-count the
        // daily budget; Google's infra isn't the flaky origin this guards).
        const BACKOFF_MS: [u32; 2] = [300, 1200];
        let mut attempt = 0;
        let bytes = loop {
            match self.read_entry_raw(uri, abort, headers).await {
                Ok(bytes) => break bytes,
                Err(e) => {
                    let retry = !matches!(self, TilesetSource::Live(_))
                        && e.is_transient()
                        && attempt < BACKOFF_MS.len();
                    if !retry {
                        return Err(e);
                    }
                    bevy::log::warn!(
                        "tiles3d: transient fetch failure for {uri} \
                         (attempt {}/{}): {e} — retrying",
                        attempt + 1,
                        BACKOFF_MS.len() + 1,
                    );
                    backoff_sleep(BACKOFF_MS[attempt]).await;
                    check_abort(abort)?;
                    attempt += 1;
                }
            }
        };
        #[cfg(target_arch = "wasm32")]
        if let Some(key) = key {
            cache_store_bytes(key, &bytes);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = key;
        Ok(bytes)
    }

    /// [`Self::entry_cache_key`], and `None` for a read with headers.
    fn cache_key(&self, uri: &str, has_headers: bool) -> Option<String> {
        if has_headers {
            None
        } else {
            self.entry_cache_key(uri)
        }
    }

    /// Stable cache key for one entry, or `None` when the source isn't an
    /// absolute HTTP URL (the Cache Storage API requires URL keys; local
    /// fixtures and `Mem` sources don't need caching).
    ///
    /// No key either for a source with credentials (an exploded root query,
    /// which keeps `?v=1` and `?v=2` apart, or archive request headers), or
    /// for an entry URI that the Cache Storage API would normalise onto
    /// another entry's key: `..` or `%2e`, `\`, control bytes, and for an
    /// archive (whose entry lookup is literal) also `#` (the Cache API ignores
    /// a fragment), `%` (an escape the Cache API would make from another
    /// name), a space (the Cache API drops a trailing one) and a `.` segment.
    /// The source URL loses its query and fragment.
    fn entry_cache_key(&self, uri: &str) -> Option<String> {
        let base = match self {
            TilesetSource::Archive(ar) => match ar.source() {
                ByteSource::Http(url) if !ar.has_request_headers() => url.as_str(),
                _ => return None,
            },
            TilesetSource::Exploded(ExplodedBase::Url(base)) if !base.contains('?') => {
                base.as_str()
            }
            TilesetSource::Exploded(_) => return None,
            // Live content must never get a cache key (ToS — see above).
            TilesetSource::Live(_) => return None,
        };
        if uri.contains("..")
            || uri.to_ascii_lowercase().contains("%2e")
            || uri.contains('\\')
            || uri.chars().any(|c| c.is_ascii_control())
        {
            return None;
        }
        if matches!(self, TilesetSource::Archive(_))
            && (uri.contains(['#', '%', ' ']) || uri.split('/').any(|s| s == "."))
        {
            return None;
        }
        if !(base.starts_with("https://") || base.starts_with("http://")) {
            return None;
        }
        let stripped = base
            .split(['?', '#'])
            .next()
            .unwrap_or(base)
            .trim_end_matches('/');
        Some(format!("{stripped}/{}", uri.trim_start_matches('/')))
    }
}

/// Cache Storage bucket shared with the host's whole-file asset path — one
/// CAS, one invalidation knob.
#[cfg(target_arch = "wasm32")]
const CONTENT_CACHE: &str = "tt-asset-cas-v1";

/// Look up `key` in the CAS bucket; `None` on miss or unavailable storage.
#[cfg(target_arch = "wasm32")]
async fn cache_get(key: &str) -> Option<Vec<u8>> {
    use js_sys::Uint8Array;
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    let caches = web_sys::window()?.caches().ok()?;
    let cache: web_sys::Cache = JsFuture::from(caches.open(CONTENT_CACHE))
        .await
        .ok()?
        .dyn_into()
        .ok()?;
    let matched = JsFuture::from(cache.match_with_str(key)).await.ok()?;
    if matched.is_undefined() {
        return None;
    }
    let resp: web_sys::Response = matched.dyn_into().ok()?;
    let buf = JsFuture::from(resp.array_buffer().ok()?).await.ok()?;
    Some(Uint8Array::new(&buf).to_vec())
}

/// Persist decoded entry bytes under `key`, fire-and-forget (best-effort —
/// quota/denied storage only costs future-session speed).
#[cfg(target_arch = "wasm32")]
fn cache_store_bytes(key: String, bytes: &[u8]) {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::{JsFuture, spawn_local};

    let mut owned = bytes.to_vec();
    spawn_local(async move {
        let Some(caches) = web_sys::window().and_then(|w| w.caches().ok()) else {
            return;
        };
        let Ok(opened) = JsFuture::from(caches.open(CONTENT_CACHE)).await else {
            return;
        };
        let Ok(cache) = opened.dyn_into::<web_sys::Cache>() else {
            return;
        };
        // The constructor copies into the JS heap; `owned` frees at task end.
        let Ok(response) = web_sys::Response::new_with_opt_u8_array(Some(owned.as_mut_slice()))
        else {
            return;
        };
        if JsFuture::from(cache.put_with_str(&key, &response))
            .await
            .is_err()
        {
            bevy::log::debug!("tiles3d: cache store failed for {key} (non-fatal)");
        }
    });
}

/// Spawn a fire-and-forget IO task. wasm: `spawn_local` on the single-threaded
/// executor (the future yields at every `.await` — never blocks). Native: a
/// worker thread driving the future to completion, so file/HTTP IO stays off
/// the frame loop just like on wasm.
#[cfg(target_arch = "wasm32")]
pub fn spawn_io<F: std::future::Future<Output = ()> + 'static>(fut: F) {
    wasm_bindgen_futures::spawn_local(fut);
}

#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_io<F: std::future::Future<Output = ()> + Send + 'static>(fut: F) {
    std::thread::spawn(move || bevy::tasks::block_on(fut));
}

// ── HTTP backends ────────────────────────────────────────────────────────────

/// Parse the total from a `Content-Range: bytes <start>-<end>/<total>` header.
fn parse_content_range_total(value: &str) -> Option<u64> {
    value
        .trim()
        .strip_prefix("bytes")?
        .trim()
        .rsplit_once('/')?
        .1
        .trim()
        .parse()
        .ok()
}

/// A GET request for `url` with the host's headers for it, if any. The web
/// fills in `Referer` (the page) and follows redirects itself.
#[cfg(target_arch = "wasm32")]
fn http_get(
    url: &str,
    headers: Option<&TileRequestHeaders>,
) -> Result<gloo_net::http::RequestBuilder, FetchError> {
    let mut request = gloo_net::http::Request::get(url);
    if let Some(hook) = headers {
        // Checked first: gloo throws on an invalid header instead of erroring.
        for (name, value) in checked_headers(hook, url)? {
            request = request.header(&name, &value);
        }
    }
    Ok(request)
}

/// Total size from an **explicit** 1-byte range (`bytes=0-0` → `206` with
/// `Content-Range: bytes 0-0/TOTAL`).
///
/// 🔴 Not HEAD, and no longer a suffix probe. HEAD is out because some CDN/CORS
/// configs omit `Content-Length` on it while still sending `Content-Range` on a
/// 206. The suffix probe is out because a suffix range is the ONE range form an
/// origin may legally decline, and how it declines is not portable:
///
/// * Azure Blob answers `200` + the FULL body, immediately — recoverable, and
///   what [`http_suffix`]'s cancel-and-re-ask was built for.
/// * Azure **Front Door** in front of that same blob answers **nothing at all**
///   — no status, no headers, the request just hangs (measured 2026-08-11:
///   `bytes=-1024` hung >30 s with zero bytes, while `bytes=0-0` on the same
///   URL returned 206 in 0.5 s). There is no status to react to, so the
///   fallback never fires and `.send().await` waits forever.
///
/// An explicit range is answered correctly by every origin and CDN we have
/// measured, so asking only ever in that form removes the whole class.
#[cfg(target_arch = "wasm32")]
async fn http_size(url: &str, headers: Option<&TileRequestHeaders>) -> Result<u64, FetchError> {
    let resp = http_get(url, headers)?
        .header("Range", "bytes=0-0")
        .send()
        .await
        .map_err(|e| map_gloo_error(e, url, None))?;
    match resp.status() {
        206 => resp
            .headers()
            .get("content-range")
            .as_deref()
            .and_then(parse_content_range_total)
            .ok_or_else(|| {
                FetchError::Http(format!(
                    "206 without a parseable Content-Range for {} — \
                     is Content-Range in the CORS ExposedHeaders?",
                    redact_url(url)
                ))
            }),
        // A server that ignores ranges entirely (dev fixtures) hands back the
        // whole body; its length IS the total.
        200 => Ok(resp
            .binary()
            .await
            .map_err(|e| map_gloo_error(e, url, None))?
            .len() as u64),
        s => Err(FetchError::Http(format!(
            "status {s} for size probe {}",
            redact_url(url)
        ))),
    }
}

/// Map a gloo fetch error, recognizing user-triggered aborts. The browser's
/// message is dropped: it can quote the whole request URL, query and
/// userinfo included.
#[cfg(target_arch = "wasm32")]
fn map_gloo_error(e: gloo_net::Error, url: &str, abort: Option<&AbortHandle>) -> FetchError {
    if abort.is_some_and(|a| a.is_triggered()) {
        return FetchError::Aborted;
    }
    match e {
        gloo_net::Error::JsError(js) => browser_error(&js.name, url),
        _ => browser_error("fetch error", url),
    }
}

/// A browser fetch failure, named by the JS error name and the URL without
/// its query, fragment or userinfo. It has no HTTP status, so it is retried.
#[cfg(any(target_arch = "wasm32", test))]
fn browser_error(name: &str, url: &str) -> FetchError {
    FetchError::Http(format!("{name} for url ({})", redact_url(url)))
}

#[cfg(target_arch = "wasm32")]
async fn http_range(
    url: &str,
    start: u64,
    len: u64,
    abort: Option<&AbortHandle>,
    headers: Option<&TileRequestHeaders>,
) -> Result<Vec<u8>, FetchError> {
    let end = start + len - 1;
    let resp = http_get(url, headers)?
        .header("Range", &format!("bytes={start}-{end}"))
        .abort_signal(abort.map(|a| a.signal()).as_ref())
        .send()
        .await
        .map_err(|e| map_gloo_error(e, url, abort))?;
    match resp.status() {
        206 => resp
            .binary()
            .await
            .map_err(|e| map_gloo_error(e, url, abort)),
        // Server ignored the Range header (no range support): take the whole
        // body and slice. Degraded but correct — matters only for dev servers.
        200 => {
            let body = resp
                .binary()
                .await
                .map_err(|e| map_gloo_error(e, url, abort))?;
            let size = body.len() as u64;
            let end = start
                .checked_add(len)
                .filter(|&e| e <= size)
                .ok_or(FetchError::OutOfRange { start, len, size })?;
            Ok(body[start as usize..end as usize].to_vec())
        }
        s => Err(FetchError::Http(format!(
            "status {s} for ranged GET {}",
            redact_url(url)
        ))),
    }
}

/// The last `n` bytes, and the total size.
///
/// 🔴 Asks with an EXPLICIT range only, never `bytes=-n`. A suffix range is the
/// one form an origin may decline, and Azure Front Door declines it by never
/// answering at all — no status, no headers (measured 2026-08-11: >30 s, zero
/// bytes, while `bytes=0-0` on the same URL returned 206 in 0.5 s). The old
/// cancel-and-re-ask fallback only triggers on a `200`, so a silent origin left
/// `.send().await` hanging and every `.3tz` open stalled before its first tile.
///
/// Costs one extra small request against origins that DO honour suffix ranges.
/// That is the right trade: Azure never honoured them anyway (it answers 200 +
/// full body), so this path already cost two requests everywhere we deploy.
#[cfg(target_arch = "wasm32")]
async fn http_suffix(
    url: &str,
    n: u64,
    headers: Option<&TileRequestHeaders>,
) -> Result<(Vec<u8>, u64), FetchError> {
    let total = http_size(url, headers).await?;
    if total == 0 {
        return Ok((Vec::new(), 0));
    }
    let n = n.min(total);
    let bytes = http_range(url, total - n, n, None, headers).await?;
    Ok((bytes, total))
}

#[cfg(target_arch = "wasm32")]
async fn http_get_all(
    url: &str,
    abort: Option<&AbortHandle>,
    headers: Option<&TileRequestHeaders>,
) -> Result<Vec<u8>, FetchError> {
    let resp = http_get(url, headers)?
        .abort_signal(abort.map(|a| a.signal()).as_ref())
        .send()
        .await
        .map_err(|e| map_gloo_error(e, url, abort))?;
    if !resp.ok() {
        return Err(FetchError::Http(format!(
            "status {} for GET {}",
            resp.status(),
            redact_url(url)
        )));
    }
    resp.binary()
        .await
        .map_err(|e| map_gloo_error(e, url, abort))
}

// Native HTTP: blocking reqwest on the worker thread `spawn_io` already runs
// us on (dev/test convenience — production tile streaming is the wasm path).

/// Whether a native redirect from `first` (the URL the request was made for)
/// to `next` may keep the host's headers: the same scheme, host and port.
#[cfg(not(target_arch = "wasm32"))]
fn redirect_keeps_credentials(first: &reqwest::Url, next: &reqwest::Url) -> bool {
    first.origin() == next.origin()
}

/// A GET request for `url` with the host's headers for it, if any. It never
/// sends `Referer` (a redirect would carry the previous URL, query and all),
/// and with headers it does not follow a redirect to another origin: the
/// `3xx` comes back as the answer.
#[cfg(not(target_arch = "wasm32"))]
fn http_get(
    url: &str,
    headers: Option<&TileRequestHeaders>,
) -> Result<reqwest::blocking::RequestBuilder, FetchError> {
    let extra = headers.map(|hook| checked_headers(hook, url)).transpose()?;
    let mut client = reqwest::blocking::Client::builder().referer(false);
    if extra.is_some() {
        client = client.redirect(reqwest::redirect::Policy::custom(|attempt| {
            let keep = attempt
                .previous()
                .first()
                .is_some_and(|first| redirect_keeps_credentials(first, attempt.url()));
            if attempt.previous().len() > 10 {
                attempt.error("too many redirects")
            } else if keep {
                attempt.follow()
            } else {
                attempt.stop()
            }
        }));
    }
    let mut request = client.build().map_err(|e| http_error(e, url))?.get(url);
    for (name, value) in extra.into_iter().flatten() {
        request = request.header(name, value);
    }
    Ok(request)
}

/// A transport error, naming the URL without its query.
#[cfg(not(target_arch = "wasm32"))]
fn http_error(e: reqwest::Error, url: &str) -> FetchError {
    FetchError::Http(format!("{} for url ({})", e.without_url(), redact_url(url)))
}

/// Native twin of the wasm [`http_size`] — explicit 1-byte range, never a
/// suffix probe. See the wasm one for why.
#[cfg(not(target_arch = "wasm32"))]
async fn http_size(url: &str, headers: Option<&TileRequestHeaders>) -> Result<u64, FetchError> {
    let resp = http_get(url, headers)?
        .header("Range", "bytes=0-0")
        .send()
        .map_err(|e| http_error(e, url))?;
    let status = resp.status().as_u16();
    let content_range = resp
        .headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    match status {
        206 => content_range
            .as_deref()
            .and_then(parse_content_range_total)
            .ok_or_else(|| {
                FetchError::Http(format!("206 without Content-Range for {}", redact_url(url)))
            }),
        200 => Ok(resp.bytes().map_err(|e| http_error(e, url))?.len() as u64),
        s => Err(FetchError::Http(format!(
            "status {s} for size probe {}",
            redact_url(url)
        ))),
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn http_range(
    url: &str,
    start: u64,
    len: u64,
    abort: Option<&AbortHandle>,
    headers: Option<&TileRequestHeaders>,
) -> Result<Vec<u8>, FetchError> {
    check_abort(abort)?;
    let end = start + len - 1;
    let resp = http_get(url, headers)?
        .header("Range", format!("bytes={start}-{end}"))
        .send()
        .map_err(|e| http_error(e, url))?;
    let status = resp.status().as_u16();
    let body = resp.bytes().map_err(|e| http_error(e, url))?;
    match status {
        206 => Ok(body.to_vec()),
        200 => {
            let size = body.len() as u64;
            let end = start
                .checked_add(len)
                .filter(|&e| e <= size)
                .ok_or(FetchError::OutOfRange { start, len, size })?;
            Ok(body[start as usize..end as usize].to_vec())
        }
        s => Err(FetchError::Http(format!(
            "status {s} for ranged GET {}",
            redact_url(url)
        ))),
    }
}

/// The last `n` bytes, and the total size.
///
/// 🔴 Asks with an EXPLICIT range only, never `bytes=-n`. A suffix range is the
/// one form an origin may decline, and Azure Front Door declines it by never
/// answering at all — no status, no headers (measured 2026-08-11: >30 s, zero
/// bytes, while `bytes=0-0` on the same URL returned 206 in 0.5 s). The old
/// cancel-and-re-ask fallback only triggers on a `200`, so a silent origin left
/// `.send().await` hanging and every `.3tz` open stalled before its first tile.
///
/// Costs one extra small request against origins that DO honour suffix ranges.
/// That is the right trade: Azure never honoured them anyway (it answers 200 +
/// full body), so this path already cost two requests everywhere we deploy.
#[cfg(not(target_arch = "wasm32"))]
async fn http_suffix(
    url: &str,
    n: u64,
    headers: Option<&TileRequestHeaders>,
) -> Result<(Vec<u8>, u64), FetchError> {
    let total = http_size(url, headers).await?;
    if total == 0 {
        return Ok((Vec::new(), 0));
    }
    let n = n.min(total);
    let bytes = http_range(url, total - n, n, None, headers).await?;
    Ok((bytes, total))
}

#[cfg(not(target_arch = "wasm32"))]
async fn http_get_all(
    url: &str,
    abort: Option<&AbortHandle>,
    headers: Option<&TileRequestHeaders>,
) -> Result<Vec<u8>, FetchError> {
    check_abort(abort)?;
    let resp = http_get(url, headers)?
        .send()
        .map_err(|e| http_error(e, url))?;
    if !resp.status().is_success() {
        return Err(FetchError::Http(format!(
            "status {} for GET {}",
            resp.status(),
            redact_url(url)
        )));
    }
    resp.bytes()
        .map(|b| b.to_vec())
        .map_err(|e| http_error(e, url))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Retry classification: transport + 5xx/408/429 retry; 4xx (a real
    /// server answer) and every non-HTTP variant stay terminal.
    #[test]
    fn transient_classification() {
        let http = |m: &str| FetchError::Http(m.to_string());
        // This file's own error formats:
        assert!(http("status 502 for GET https://x/t.glb").is_transient());
        assert!(http("status 503 for ranged GET https://x").is_transient());
        assert!(http("status 429 for GET x").is_transient());
        assert!(http("status 408 for suffix GET x").is_transient());
        assert!(!http("status 404 for GET https://x/t.glb").is_transient());
        assert!(!http("status 403 for GET x").is_transient());
        // No status marker = the request never got an HTTP answer (DNS,
        // connection reset, gloo transport error) = transient.
        assert!(http("error sending request for url (https://x)").is_transient());
        // Non-HTTP variants never retry.
        assert!(!FetchError::Aborted.is_transient());
        assert!(!FetchError::Io("corrupt".into()).is_transient());
        assert!(!FetchError::BudgetExhausted(5).is_transient());
        assert!(
            !FetchError::OutOfRange {
                start: 0,
                len: 1,
                size: 0
            }
            .is_transient()
        );
    }

    #[test]
    fn status_code_parsing() {
        assert_eq!(parse_status_code("status 502 for GET x"), Some(502));
        assert_eq!(parse_status_code("prefix: status 200"), Some(200));
        assert_eq!(parse_status_code("no code here"), None);
        assert_eq!(parse_status_code("status "), None);
    }

    #[test]
    fn content_range_total_parses() {
        assert_eq!(parse_content_range_total("bytes 100-199/4096"), Some(4096));
        assert_eq!(parse_content_range_total(" bytes 0-0/12"), Some(12));
        assert_eq!(parse_content_range_total("bytes */512"), Some(512));
        assert_eq!(parse_content_range_total("garbage"), None);
    }

    #[test]
    fn session_param_extraction() {
        assert_eq!(
            extract_session_param("/v1/3dtiles/datasets/abc/files/x.json?session=TOK-123"),
            Some("TOK-123".to_string())
        );
        assert_eq!(
            extract_session_param("https://tile.googleapis.com/x.glb?a=1&session=Z&b=2"),
            Some("Z".to_string())
        );
        assert_eq!(extract_session_param("content/0.glb"), None);
        assert_eq!(extract_session_param("x.json?session="), None);
    }

    #[test]
    fn live_session_url_building() {
        let live = LiveSession::new(
            "https://tile.googleapis.com/v1/3dtiles/root.json",
            "KEY1".into(),
            BudgetCounter::new(0, None),
        );
        // Before a session exists: key only; absolute paths join the host.
        assert_eq!(
            live.entry_url("/v1/3dtiles/datasets/a/files/b.json"),
            "https://tile.googleapis.com/v1/3dtiles/datasets/a/files/b.json?key=KEY1"
        );
        // The full root URL passes through.
        assert_eq!(
            live.entry_url("https://tile.googleapis.com/v1/3dtiles/root.json"),
            "https://tile.googleapis.com/v1/3dtiles/root.json?key=KEY1"
        );
        live.set_session("SESH".into());
        // Session appended once known; an existing session param is kept.
        assert_eq!(
            live.entry_url("/x.glb"),
            "https://tile.googleapis.com/x.glb?key=KEY1&session=SESH"
        );
        assert_eq!(
            live.entry_url("/x.glb?session=OTHER"),
            "https://tile.googleapis.com/x.glb?session=OTHER&key=KEY1"
        );
    }

    #[test]
    fn budget_counter_hard_stops_at_cap() {
        let b = BudgetCounter::new(3, None);
        assert_eq!(b.try_acquire(), Ok(1));
        assert_eq!(b.try_acquire(), Ok(2));
        assert_eq!(b.try_acquire(), Ok(3));
        assert!(b.exhausted());
        assert_eq!(b.try_acquire(), Err(3));
        assert_eq!(b.used(), 3);
        // cap 0 = unlimited (provider default), never exhausts.
        let unlimited = BudgetCounter::new(0, None);
        for _ in 0..100 {
            assert!(unlimited.try_acquire().is_ok());
        }
        assert!(!unlimited.exhausted());
    }

    /// The CAS-bypass guard (Google ToS): a Live source never produces a cache
    /// key, and a budget-exhausted source refuses a session-OPENING request
    /// outright (no session adopted yet ⇒ the request would be billable).
    #[test]
    fn live_source_bypasses_cas_and_enforces_budget() {
        let live = Arc::new(LiveSession::new(
            "https://tile.googleapis.com/v1/3dtiles/root.json",
            "K".into(),
            BudgetCounter::new(1, None),
        ));
        let source = TilesetSource::Live(live.clone());
        assert!(source.entry_cache_key("anything.glb").is_none());
        live.budget().try_acquire().unwrap(); // burn the budget
        let res = bevy::tasks::block_on(source.read_entry("x.glb"));
        assert!(
            matches!(res, Err(FetchError::BudgetExhausted(1))),
            "{res:?}"
        );
    }

    /// The budget charges the billable unit only: a URL that carries a
    /// `session` token is unmetered by Google, so an exhausted budget must
    /// not block it. The charge decision is `has_session_param(entry_url)`.
    #[test]
    fn exhausted_budget_spares_sessioned_requests() {
        assert!(!has_session_param(
            "https://tile.googleapis.com/v1/3dtiles/root.json?key=K"
        ));
        assert!(has_session_param(
            "https://tile.googleapis.com/x.glb?key=K&session=S"
        ));
        assert!(has_session_param("https://t/x.json?session=S&key=K"));
        // `session=` in the path is not a token.
        assert!(!has_session_param("https://t/session=fake/x.glb"));

        let live = Arc::new(LiveSession::new(
            "https://tile.googleapis.com/v1/3dtiles/root.json",
            "K".into(),
            BudgetCounter::new(1, None),
        ));
        live.budget().try_acquire().unwrap(); // burn the budget
        assert!(live.budget().exhausted());
        live.set_session("S".into());
        // Every entry now resolves sessioned ⇒ exempt from the charge.
        assert!(has_session_param(&live.entry_url("x.glb")));
        assert!(has_session_param(&live.entry_url("/v1/3dtiles/sub.json")));
    }

    #[test]
    fn utc_date_is_iso_shaped() {
        let d = utc_date();
        assert_eq!(d.len(), 10, "{d}");
        assert_eq!(d.as_bytes()[4], b'-');
        assert_eq!(d.as_bytes()[7], b'-');
        assert!(d.starts_with("20"), "{d}");
    }

    #[test]
    fn mem_source_range_and_suffix() {
        let src = ByteSource::Mem(Arc::new((0u8..=99).collect()));
        let bytes = bevy::tasks::block_on(src.read(10, 5)).unwrap();
        assert_eq!(bytes, vec![10, 11, 12, 13, 14]);
        let (tail, total) = bevy::tasks::block_on(src.read_suffix(3)).unwrap();
        assert_eq!(total, 100);
        assert_eq!(tail, vec![97, 98, 99]);
        assert!(bevy::tasks::block_on(src.read(99, 2)).is_err());
    }
    // ── Root query and request headers ───────────────────────────────────────

    use bevy::tasks::block_on;
    use test_http::{bearer, fixed, ok, ranged, serve};

    fn url_of(source: ByteSource) -> String {
        match source {
            ByteSource::Http(url) => url,
            other => panic!("not an HTTP source: {other:?}"),
        }
    }

    /// `(request URL, credentials)` for one entry of a spec's exploded base.
    fn entry(spec: &str, rel: &str, has_headers: bool) -> (String, bool) {
        let (source, credentials) = exploded_base(spec, true).request(rel, has_headers);
        (url_of(source), credentials)
    }

    /// Content URIs a hostile tileset JSON may carry to send a request (and
    /// with it a credential) to another host.
    const HOSTILE: &[&str] = &[
        "https://evil.example/x",
        "HTTPS://EVIL.example/x",
        "http://evil.example:443/x",
        "//evil.example/x",
        "///evil.example/x",
        "/\\evil.example/x",
        "\\\\evil.example/x",
        "\\evil.example",
        "\\/evil.example",
        "/\t/evil.example/x",
        "\t//evil.example/x",
        "/\r\n/evil.example/x",
        "\n\\evil.example",
        "/ \t/evil.example/x",
        " //evil.example/x",
        "a@evil.example/x",
        "@evil.example/x",
        "https://tiles.example@evil.example/x",
        "%2F%2Fevil.example/x",
        "/%2f%2fevil.example",
        "%5C%5Cevil.example/x",
        "../../../evil.example/x",
        "..\\..\\evil.example",
        "\u{0}//evil.example",
        "\u{7f}//evil.example",
        "https:evil.example/x",
        "https:/evil.example/x",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "?x=//evil.example",
        "#//evil.example",
        "x.glb?next=https://evil.example/",
    ];

    /// Entry value wins, root bytes unchanged, repeats kept, empty pairs kept.
    #[test]
    fn merge_query_keeps_root_bytes_and_entry_wins() {
        assert_eq!(merge_query("sig=a%2Fb%3D&se=x", None), "sig=a%2Fb%3D&se=x");
        assert_eq!(
            merge_query("sig=a%2Fb%3D&v=1", Some("v=2")),
            "sig=a%2Fb%3D&v=2"
        );
        assert_eq!(merge_query("a=1&a=2", Some("b=3")), "a=1&a=2&b=3");
        assert_eq!(merge_query("a=1&b=2&a=3", Some("a=9")), "b=2&a=9");
        assert_eq!(merge_query("v=1", Some("v=2&v=3")), "v=2&v=3");
        assert_eq!(merge_query("a=1&&b", Some("c")), "a=1&&b&c");
        assert_eq!(merge_query("flag&x=1", Some("flag")), "x=1&flag");
        // Names compare as raw bytes: an encoded name is another name.
        assert_eq!(merge_query("sig=S", Some("%73ig=T")), "sig=S&%73ig=T");
    }

    /// The root query reaches every entry, external tilesets included.
    #[test]
    fn root_query_reaches_every_entry() {
        let spec = "https://tiles.example/a/tileset.json?sig=A%2FB%3D&v=1";
        let root = "https://tiles.example/a";
        for (rel, want) in [
            ("tileset.json", "tileset.json?sig=A%2FB%3D&v=1"),
            ("c/1.glb", "c/1.glb?sig=A%2FB%3D&v=1"),
            ("/c/1.glb", "c/1.glb?sig=A%2FB%3D&v=1"),
            ("c/1.glb?v=2", "c/1.glb?sig=A%2FB%3D&v=2"),
            ("c/1.glb?x=y", "c/1.glb?sig=A%2FB%3D&v=1&x=y"),
            ("x.glb#frag", "x.glb?sig=A%2FB%3D&v=1"),
            ("x.glb#f?v=9", "x.glb?sig=A%2FB%3D&v=1"),
            ("x.glb?v=2#f", "x.glb?sig=A%2FB%3D&v=2"),
            // An external tileset's children, rebased onto its directory.
            ("sub/tileset.json", "sub/tileset.json?sig=A%2FB%3D&v=1"),
            ("sub/child.glb?v=3", "sub/child.glb?sig=A%2FB%3D&v=3"),
            ("my tile.glb", "my tile.glb?sig=A%2FB%3D&v=1"),
        ] {
            for has_headers in [false, true] {
                assert_eq!(
                    entry(spec, rel, has_headers),
                    (format!("{root}/{want}"), true),
                    "{rel}"
                );
            }
        }
        // A repeated root name keeps every value.
        assert_eq!(
            entry("https://h/t/tileset.json?a=1&a=2", "x.glb", false).0,
            "https://h/t/x.glb?a=1&a=2"
        );
        // A `?` behind the fragment is no query; the fragment is never sent.
        assert_eq!(
            entry("https://h/t/tileset.json#a?b=1", "x.glb", false),
            ("https://h/t/x.glb".to_string(), false)
        );
        assert_eq!(
            entry("https://h/t/tileset.json?s=1#frag", "x.glb", false).0,
            "https://h/t/x.glb?s=1"
        );
        // A bare base with a query.
        assert_eq!(
            entry("https://h/t?s=1", "tileset.json", false).0,
            "https://h/t/tileset.json?s=1"
        );
    }

    /// With no root query and no headers, the request is the plain join,
    /// exactly as before this feature.
    #[test]
    fn no_query_no_headers_is_the_plain_join() {
        for (rel, want) in [
            ("tileset.json", "https://h/t/tileset.json"),
            ("/a/b.glb", "https://h/t/a/b.glb"),
            ("x?y=1", "https://h/t/x?y=1"),
            ("x#f", "https://h/t/x#f"),
            ("../x", "https://h/t/../x"),
            ("https://o/x", "https://h/t/https://o/x"),
            ("\\evil", "https://h/t/\\evil"),
        ] {
            assert_eq!(
                entry("https://h/t/tileset.json", rel, false),
                (want.to_string(), false),
                "{rel}"
            );
        }
        assert_eq!(
            entry("tileset.json", "c/1.glb", false),
            ("/c/1.glb".to_string(), false)
        );
        // Headers alone: same URL, now with credentials.
        assert_eq!(
            entry("https://h/t/tileset.json", "c/1.glb?v=2", true),
            ("https://h/t/c/1.glb?v=2".to_string(), true)
        );
    }

    /// An absolute root: whatever the content URI, the request stays on the
    /// root's host, and a request without credentials carries no root query.
    #[test]
    fn hostile_uris_on_an_absolute_root_stay_on_its_host() {
        let spec = "https://tiles.example/a/tileset.json?sig=SECRET";
        for rel in HOSTILE {
            for has_headers in [false, true] {
                let (url, credentials) = entry(spec, rel, has_headers);
                let parsed = reqwest::Url::parse(&url).unwrap();
                assert_eq!(parsed.host_str(), Some("tiles.example"), "{rel:?} → {url}");
                assert_eq!(parsed.port(), None, "{rel:?} → {url}");
                assert_eq!(parsed.scheme(), "https", "{rel:?} → {url}");
                assert_eq!(credentials, url.contains("SECRET"), "{rel:?} → {url}");
                // Every URI keeps its credentials on the root's host, except
                // one with a control byte other than tab, CR or LF.
                let control = rel
                    .chars()
                    .any(|c| c.is_ascii_control() && !matches!(c, '\t' | '\n' | '\r'));
                assert_eq!(credentials, !control, "{rel:?} → {url}");
            }
        }
    }

    /// A relative root (the web, where the origin is the page): a request
    /// that leaves the page's host never carries a credential.
    #[test]
    fn hostile_uris_on_a_relative_root_carry_no_credential_off_the_page() {
        let page = reqwest::Url::parse("https://page.example/app/").unwrap();
        for spec in [
            "tileset.json?sig=SECRET",
            "/tileset.json?sig=SECRET",
            "dir/tileset.json?sig=SECRET",
            "/dir/sub/tileset.json?sig=SECRET",
        ] {
            for rel in HOSTILE {
                for has_headers in [false, true] {
                    let (url, credentials) = entry(spec, rel, has_headers);
                    let host = page
                        .join(&url)
                        .ok()
                        .and_then(|u| u.host_str().map(str::to_string));
                    if credentials {
                        assert_eq!(
                            host.as_deref(),
                            Some("page.example"),
                            "{spec} {rel:?} → {url}"
                        );
                    }
                    if host.as_deref() != Some("page.example") {
                        assert!(!credentials, "{spec} {rel:?} → {url}");
                        assert!(!url.contains("SECRET"), "{spec} {rel:?} → {url}");
                    }
                }
            }
        }
        // The paths a browser turns into `//evil.example` on an empty base:
        // still requested there, as before, but with no credential.
        let root = reqwest::Url::parse("https://page.example/").unwrap();
        for rel in ["/\\evil.example/x", "\t/evil.example/x", "\\\\evil.example"] {
            let (url, credentials) = entry("tileset.json?s=1", rel, true);
            assert!(!credentials, "{rel:?}");
            let host = root.join(&url).unwrap().host_str().map(str::to_string);
            assert_eq!(host.as_deref(), Some("evil.example"), "{rel:?} → {url:?}");
        }
        // A space cannot move the host: it keeps its credentials.
        assert_eq!(
            entry("tileset.json?s=1", " //evil.example/x", true),
            ("/ //evil.example/x?s=1".to_string(), true)
        );
        assert_eq!(
            entry("tileset.json?s=1", "my tile.glb", false),
            ("/my tile.glb?s=1".to_string(), true)
        );
    }

    /// The origin rule fails closed.
    #[test]
    fn same_origin_table() {
        let yes = [
            ("https://h.example/a", "https://h.example/b?x"),
            ("HTTPS://H.Example/a", "https://h.example/b"),
            ("https://h.example:8443/a", "https://h.example:8443/b"),
            ("", "/x"),
            ("dir", "dir/x"),
            ("", "/ //x"),
        ];
        for (a, b) in yes {
            assert!(same_origin(a, b), "{a} vs {b}");
        }
        let no = [
            ("https://h.example/a", "https://h.example:443/a"),
            ("https://h.example/a", "http://h.example/a"),
            ("https://h.example/a", "https://u@h.example/a"),
            ("https://h.example/a", "https://h.example./a"),
            ("https://h.example/a", "/a"),
            ("", "https://page.example/a"),
            ("", "//x/a"),
            ("", "/\\x/a"),
            ("", "/\t/x/a"),
            ("", "\\\\x"),
            ("", "/\u{1}x"),
            ("", "/\u{7f}x"),
            ("", "ftp://x/a"),
            ("", "https:x"),
            ("", "https:///x"),
            ("//cdn.example", "//cdn.example/x"),
        ];
        for (a, b) in no {
            assert!(!same_origin(a, b), "{a:?} vs {b:?}");
        }
    }

    /// A native directory path is never split on `#` or `?`.
    #[test]
    fn native_paths_keep_hash_and_question_mark() {
        let dir = |spec| match exploded_base(spec, false) {
            ExplodedBase::Dir(dir) => dir,
            other => panic!("{other:?}"),
        };
        assert_eq!(dir("data/t#1/tileset.json"), PathBuf::from("data/t#1"));
        assert_eq!(dir("a?b/tileset.json"), PathBuf::from("a?b"));
        assert_eq!(dir("a?b#c/"), PathBuf::from("a?b#c"));
        #[cfg(unix)]
        {
            let root = std::env::temp_dir().join(format!("tiles3d-path-{}", std::process::id()));
            let set = root.join("t#1?x");
            std::fs::create_dir_all(&set).unwrap();
            std::fs::write(set.join("tileset.json"), b"{}").unwrap();
            let spec = format!("{}/tileset.json", set.display());
            let source = TilesetSource::Exploded(exploded_base(&spec, false));
            let read = block_on(source.read_entry("tileset.json"));
            std::fs::remove_dir_all(&root).unwrap();
            assert_eq!(read.unwrap(), b"{}");
        }
    }

    /// A bad header is a terminal error that never names its value.
    #[test]
    fn checked_headers_rejects_bad_headers_without_naming_the_value() {
        let bad: &[(&str, &str)] = &[
            ("X-Token", "SECRET\r\nX-Evil: 1"),
            ("X-Token", "SECRET\n"),
            ("X-Token", "SECRET\0"),
            ("X-Token", "SECRÉT"),
            ("X-Token", "SECRET\u{7f}"),
            ("", "SECRET"),
            ("a b", "SECRET"),
            ("a:b", "SECRET"),
            ("X-Tökén", "SECRET"),
            ("Range", "bytes=0-0"),
            ("range", "bytes=0-0"),
            ("Host", "evil.example"),
            ("cookie", "SECRET"),
            ("Content-Length", "0"),
            ("Referer", "x"),
            ("Origin", "x"),
            ("Connection", "close"),
            ("Transfer-Encoding", "chunked"),
            ("Proxy-Authorization", "SECRET"),
            ("Sec-Fetch-Mode", "cors"),
        ];
        for (name, value) in bad {
            let (hook, calls) = fixed(vec![(name.to_string(), value.to_string())]);
            let err = checked_headers(&hook, "https://h/x").unwrap_err();
            assert!(matches!(err, FetchError::Io(_)), "{name}: {err:?}");
            assert!(!err.is_transient(), "{name}");
            assert!(!err.to_string().contains("SECRET"), "{err}");
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        }
        // A token name longer than the HTTP stack takes is refused here, not
        // turned into a retried transport error; the longest one passes.
        let (hook, _) = fixed(vec![("a".repeat(70_000), "SECRET".into())]);
        let err = checked_headers(&hook, "u").unwrap_err();
        assert!(
            matches!(err, FetchError::Io(_)) && !err.is_transient(),
            "{err:?}"
        );
        let (hook, _) = fixed(vec![("a".repeat(MAX_HEADER_NAME_LEN), "v".into())]);
        assert!(checked_headers(&hook, "u").is_ok());
        // A repeated name, in any case.
        let (hook, _) = fixed(vec![
            ("X-Key".into(), "1".into()),
            ("x-key".into(), "SECRET".into()),
        ]);
        assert!(matches!(
            checked_headers(&hook, "u"),
            Err(FetchError::Io(_))
        ));
        // Good headers pass in order; tab and space are allowed in a value.
        let good = vec![
            (
                "Authorization".to_string(),
                "Bearer a.b-c_d~e+f/g=".to_string(),
            ),
            ("X-Api-Key".to_string(), "k\tv w".to_string()),
        ];
        let (hook, _) = fixed(good.clone());
        assert_eq!(checked_headers(&hook, "u").unwrap(), good);
        let (hook, _) = fixed(Vec::new());
        assert!(checked_headers(&hook, "u").unwrap().is_empty());
    }

    /// No secret in `Debug` or in a redacted URL.
    #[test]
    fn debug_and_redaction_hide_secrets() {
        assert_eq!(redact_url("https://h/t/x.glb?sig=S#f"), "https://h/t/x.glb");
        assert_eq!(redact_url("https://h/t#f?sig=S"), "https://h/t");
        assert_eq!(redact_url("https://user:pw@h:8/t?x"), "https://h:8/t");
        assert_eq!(redact_url("https://user@h"), "https://h");
        assert_eq!(redact_url("https://h/a@b"), "https://h/a@b");
        assert_eq!(redact_url("tileset.json?sig=S"), "tileset.json");
        assert_eq!(redact_url("data/t/tileset.json"), "data/t/tileset.json");
        // The other spellings a browser reads as an authority.
        assert_eq!(
            redact_url("//user:pw@h/t/tileset.json?sig=S"),
            "//h/t/tileset.json"
        );
        assert_eq!(
            redact_url("https:\\\\user:pw@h/t/tileset.json"),
            "https:\\\\h/t/tileset.json"
        );
        assert_eq!(
            redact_url("https:/user:pw@h/t/tileset.json"),
            "https:/h/t/tileset.json"
        );
        assert_eq!(redact_url("\\\\user:pw@h/t?q"), "\\\\h/t");
        assert_eq!(redact_url("/\\user:pw@h/t"), "/\\h/t");
        assert_eq!(redact_url("\\/user:pw@h/t"), "\\/h/t");
        assert_eq!(redact_url("HTTPS:user:pw@h/t"), "HTTPS:h/t");
        assert_eq!(redact_url("https://user:pw@h\\t\\x"), "https://h\\t\\x");
        // A browser drops leading spaces and controls, and tab, CR and LF.
        assert_eq!(redact_url(" https://user:pw@h/t"), "https://h/t");
        assert_eq!(redact_url("\thttps://user:pw@h/t"), "https://h/t");
        assert_eq!(redact_url("ht\ttps://user:pw@h/t"), "https://h/t");
        assert_eq!(redact_url("https://us\ner:pw@h/t?s"), "https://h/t");
        // Native file paths are left as they are.
        for path in [
            "/srv/a@b/tileset.json",
            "./a@b/tileset.json",
            "C:\\a@b\\tileset.json",
            "C:/a@b/tileset.json",
        ] {
            assert_eq!(redact_url(path), path);
        }

        let (hook, _) = fixed(vec![("Authorization".into(), "Bearer SECRET".into())]);
        assert_eq!(format!("{hook:?}"), "TileRequestHeaders(..)");
        let http = ByteSource::Http("https://u:SECRET@h/a.3tz?sig=SECRET".into());
        assert_eq!(format!("{http:?}"), r#"Http("https://h/a.3tz")"#);
        let mem = ByteSource::Mem(Arc::new(vec![7; 3]));
        assert_eq!(format!("{mem:?}"), "Mem(3 bytes)");
        let base = exploded_base("https://h/t/tileset.json?sig=SECRET", true);
        assert_eq!(format!("{base:?}"), r#"Url("https://h/t")"#);
        let source = TilesetSource::Exploded(base);
        assert!(!format!("{source:?}").contains("SECRET"));
        let live = LiveSession::new(
            "https://h/v1/root.json",
            "SECRET".into(),
            BudgetCounter::new(0, None),
        );
        live.set_session("SECRET".into());
        assert!(!format!("{:?}", TilesetSource::Live(Arc::new(live))).contains("SECRET"));
    }

    /// A root query or headers keep an exploded source out of the cache,
    /// and an entry URI the Cache API would normalise gets no key.
    #[test]
    fn cache_keys_never_mix_queries_or_credentials() {
        let exploded = |spec| TilesetSource::Exploded(exploded_base(spec, true));
        assert_eq!(
            exploded("https://h/t/tileset.json").entry_cache_key("c/1.glb"),
            Some("https://h/t/c/1.glb".to_string())
        );
        assert_eq!(
            exploded("https://h/t/tileset.json").cache_key("c/1.glb", false),
            Some("https://h/t/c/1.glb".to_string())
        );
        for spec in [
            "https://h/t/tileset.json?v=1",
            "https://h/t/tileset.json?v=2",
        ] {
            assert_eq!(exploded(spec).entry_cache_key("c/1.glb"), None, "{spec}");
        }
        assert_eq!(
            exploded("https://h/t/tileset.json").cache_key("c/1.glb", true),
            None
        );
        for uri in [
            "../b/c.glb",
            "a/%2E%2e/c.glb",
            "a\\..\\c",
            "a/%2e/c",
            "a\tb",
        ] {
            assert_eq!(
                exploded("https://h/t/tileset.json").entry_cache_key(uri),
                None,
                "{uri:?}"
            );
        }
    }

    /// The server sees the root query merged byte for
    /// byte, the hook header on every request, and no `Referer`; the hook runs
    /// once per request. Without a query or a hook the requests are plain.
    #[test]
    fn exploded_requests_carry_query_and_headers() {
        let (base, seen) = serve(|_| ok(b"{}"));
        let (hook, calls) = bearer("T0K");
        let spec = format!("{base}/t/tileset.json?sig=A%2FB&v=1");
        let source = TilesetSource::Exploded(exploded_base(&spec, true));
        block_on(source.read_entry_cached_with("tileset.json", None, Some(&hook))).unwrap();
        block_on(source.read_entry_cached_with("c/1.glb?v=2", None, Some(&hook))).unwrap();
        let seen: Vec<_> = seen.try_iter().collect();
        let targets: Vec<_> = seen.iter().map(|s| s.target.as_str()).collect();
        assert_eq!(
            targets,
            ["/t/tileset.json?sig=A%2FB&v=1", "/t/c/1.glb?sig=A%2FB&v=2"]
        );
        for s in &seen {
            assert_eq!(s.header("authorization"), Some("Bearer T0K"));
            assert_eq!(s.header("referer"), None);
        }
        assert_eq!(
            *calls.lock().unwrap(),
            [
                format!("{base}/t/tileset.json?sig=A%2FB&v=1"),
                format!("{base}/t/c/1.glb?sig=A%2FB&v=2")
            ]
        );

        // Headers without a query: the URLs are the plain ones.
        let (base, seen) = serve(|_| ok(b"{}"));
        let (hook, calls) = bearer("T1");
        let source =
            TilesetSource::Exploded(exploded_base(&format!("{base}/t/tileset.json"), true));
        block_on(source.read_entry_cached_with("tileset.json", None, Some(&hook))).unwrap();
        block_on(source.read_entry_cached_with("c/1.glb", None, Some(&hook))).unwrap();
        let seen: Vec<_> = seen.try_iter().collect();
        assert_eq!(seen[0].target, "/t/tileset.json");
        assert_eq!(seen[1].target, "/t/c/1.glb");
        assert!(
            seen.iter()
                .all(|s| s.header("authorization") == Some("Bearer T1"))
        );
        assert_eq!(calls.lock().unwrap().len(), 2);

        // Neither: the request is what it always was.
        let (base, seen) = serve(|_| ok(b"{}"));
        let source =
            TilesetSource::Exploded(exploded_base(&format!("{base}/t/tileset.json"), true));
        block_on(source.read_entry_cached("tileset.json", None)).unwrap();
        let seen: Vec<_> = seen.try_iter().collect();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].target, "/t/tileset.json");
        assert_eq!(seen[0].header("authorization"), None);
        assert_eq!(seen[0].header("referer"), None);
    }

    /// A range-ignoring server makes `read_prefix` fall back
    /// to a whole GET, and that GET still carries the headers and the query.
    #[test]
    fn prefix_fallback_keeps_headers() {
        let body: Vec<u8> = (0u8..100).collect();
        let served = body.clone();
        let (base, seen) = serve(move |_| ok(&served));
        let (hook, calls) = bearer("P");
        let source = ByteSource::Http(format!("{base}/a.3tz?sig=S"));
        assert_eq!(
            block_on(source.read_prefix_with(1000, Some(&hook))).unwrap(),
            body
        );
        let seen: Vec<_> = seen.try_iter().collect();
        assert_eq!(seen.len(), 2, "the range, then the whole-body fallback");
        assert_eq!(seen[0].header("range"), Some("bytes=0-999"));
        assert_eq!(seen[1].header("range"), None);
        for s in &seen {
            assert_eq!(s.target, "/a.3tz?sig=S");
            assert_eq!(s.header("authorization"), Some("Bearer P"));
        }
        assert_eq!(calls.lock().unwrap().len(), 2);
    }

    /// Native never sends `Referer`, and with headers it does not follow
    /// a redirect to another origin; a same-origin redirect keeps them.
    #[test]
    fn redirects_keep_headers_on_their_origin() {
        let (other, other_seen) = serve(|_| ok(b"other"));
        let to_other = other.clone();
        let (base, seen) = serve(move |s| {
            if s.target.starts_with("/away") {
                let location = format!("{to_other}/x");
                (
                    "302 Found".into(),
                    vec![("Location".into(), location)],
                    Vec::new(),
                )
            } else if s.target.starts_with("/here") {
                (
                    "302 Found".into(),
                    vec![("Location".into(), "/done".into())],
                    Vec::new(),
                )
            } else {
                ok(b"done")
            }
        });
        let (hook, _) = bearer("R");

        let err = block_on(
            ByteSource::Http(format!("{base}/away?sig=SECRET")).read_all_with(None, Some(&hook)),
        )
        .unwrap_err();
        assert!(err.to_string().contains("302"), "{err}");
        assert!(!err.to_string().contains("SECRET"), "{err}");
        assert!(!err.is_transient());
        assert_eq!(
            other_seen.try_iter().count(),
            0,
            "the other origin got nothing"
        );

        // Without headers the redirect is followed as before, with no Referer.
        let body =
            block_on(ByteSource::Http(format!("{base}/away?sig=SECRET")).read_all_abortable(None))
                .unwrap();
        assert_eq!(body, b"other");
        let hop: Vec<_> = other_seen.try_iter().collect();
        assert_eq!(hop.len(), 1);
        assert_eq!(hop[0].header("referer"), None);

        // Same origin: followed, headers on both hops.
        seen.try_iter().count();
        let body =
            block_on(ByteSource::Http(format!("{base}/here")).read_all_with(None, Some(&hook)))
                .unwrap();
        assert_eq!(body, b"done");
        let hops: Vec<_> = seen.try_iter().collect();
        assert_eq!(hops.len(), 2);
        assert!(
            hops.iter()
                .all(|s| s.header("authorization") == Some("Bearer R"))
        );
        assert!(hops.iter().all(|s| s.header("referer").is_none()));
    }

    /// The native redirect rule compares parsed origins with the URL the
    /// request was made for.
    #[test]
    fn redirect_origin_rule() {
        let url = |s: &str| reqwest::Url::parse(s).unwrap();
        let keeps = |a: &str, b: &str| redirect_keeps_credentials(&url(a), &url(b));
        assert!(keeps("https://h.example/a", "https://h.example/b?x"));
        assert!(keeps("https://h.example/a", "https://h.example:443/b"));
        assert!(keeps("https://H.example/a", "https://h.example/b"));
        assert!(keeps("http://[::1]:8080/a", "http://[0:0::1]:8080/b"));
        assert!(!keeps("https://h.example/a", "http://h.example/a"));
        assert!(!keeps("https://h.example/a", "https://h.example:8443/a"));
        assert!(!keeps("https://h.example/a", "https://h.example./a"));
        assert!(!keeps("https://h.example/a", "https://evil.example/a"));
    }

    /// A bad header fails at once: no request is sent and it is not
    /// retried.
    #[test]
    fn bad_header_fails_before_any_request() {
        let (base, seen) = serve(|_| ok(b"{}"));
        let (hook, calls) = fixed(vec![("X-Token".into(), "x\r\ny".into())]);
        let source =
            TilesetSource::Exploded(exploded_base(&format!("{base}/t/tileset.json"), true));
        let err =
            block_on(source.read_entry_cached_with("tileset.json", None, Some(&hook))).unwrap_err();
        assert!(matches!(err, FetchError::Io(_)), "{err:?}");
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        let source = ByteSource::Http(format!("{base}/a.3tz"));
        assert!(block_on(source.read_suffix_with(10, Some(&hook))).is_err());
        assert_eq!(seen.try_iter().count(), 0);
    }

    /// Errors name a URL without its query.
    #[test]
    fn errors_never_name_the_query() {
        let (base, _seen) = serve(|_| ("404 Not Found".into(), Vec::new(), Vec::new()));
        let err =
            block_on(ByteSource::Http(format!("{base}/x.glb?sig=SECRET")).read_all_abortable(None))
                .unwrap_err();
        assert!(err.to_string().contains("404"), "{err}");
        assert!(!err.to_string().contains("SECRET"), "{err}");
        let err =
            block_on(ByteSource::Http(format!("{base}/a.3tz?sig=SECRET")).size()).unwrap_err();
        assert!(!err.to_string().contains("SECRET"), "{err}");

        // A server that closes every connection unanswered: a transport error.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || listener.incoming().for_each(drop));
        let url = format!("http://user:SECRET@{addr}/x.glb?sig=SECRET");
        let err = block_on(ByteSource::Http(url).read_all_abortable(None)).unwrap_err();
        assert!(!err.to_string().contains("SECRET"), "{err}");
        assert!(err.is_transient(), "{err}");

        // A browser failure keeps the JS error name, never its message.
        let err = browser_error("TypeError", "https://user:SECRET@h/t.json?sig=SECRET#x");
        assert_eq!(
            err.to_string(),
            "http error: TypeError for url (https://h/t.json)"
        );
        assert!(err.is_transient());
    }

    /// An entry that fails the origin check on a relative web root never
    /// reaches the hook, so its headers cannot go to another host.
    #[test]
    fn hostile_relative_entry_never_calls_the_hook() {
        for rel in [
            "/\\evil.example/x",
            "\t/evil.example/x",
            "\\\\evil.example/x",
        ] {
            let (hook, calls) = bearer("SECRET");
            let source = TilesetSource::Exploded(exploded_base("tileset.json?sig=S", true));
            let _ = block_on(source.read_entry_raw(rel, None, Some(&hook)));
            assert!(calls.lock().unwrap().is_empty(), "{rel:?}");
        }
    }

    /// The archive's slower read paths (a follow-up data read when the data
    /// outruns its span, then the header-then-data fallback) send the headers
    /// and the query too, each with an exact `Range`.
    #[test]
    fn archive_fallback_reads_carry_query_and_headers() {
        let (body, fallback_ranges) = crate::archive::tests_support::oversized_entry_archive();
        let served = body.clone();
        let (base, seen) = serve(move |s| ranged(&served, s));
        let (hook, _) = bearer("F");
        let ar = block_on(crate::archive::Archive3tz::open_with(
            ByteSource::Http(format!("{base}/a.3tz?sig=S")),
            Some(hook),
        ))
        .unwrap();
        let opened = seen.try_iter().count();
        // The entry claims more data than the archive holds: every path is
        // tried, then the read fails.
        assert!(block_on(ar.read_entry("content/far.glb")).is_err());
        let seen: Vec<_> = seen.try_iter().collect();
        let ranges: Vec<_> = seen.iter().map(|s| s.header("range").unwrap()).collect();
        assert_eq!(ranges, fallback_ranges, "after {opened} open requests");
        for s in &seen {
            assert_eq!(s.target, "/a.3tz?sig=S");
            assert_eq!(s.header("authorization"), Some("Bearer F"));
        }
    }

    /// Headers and the archive URL's query reach every
    /// ranged request with an exact `Range`.
    #[test]
    fn archive_ranged_requests_carry_query_and_headers() {
        let (body, far, far_range) = crate::archive::tests_support::far_entry_archive();
        let total = body.len();
        let served = body.clone();
        let (base, seen) = serve(move |s| ranged(&served, s));
        let (hook, calls) = bearer("A");
        let url = format!("{base}/a.3tz?sig=S%2F1");
        let ar = block_on(crate::archive::Archive3tz::open_with(
            ByteSource::Http(url.clone()),
            Some(hook.clone()),
        ))
        .unwrap();
        assert_eq!(block_on(ar.read_entry("content/far.glb")).unwrap(), far);
        let seen: Vec<_> = seen.try_iter().collect();
        let ranges: Vec<_> = seen.iter().map(|s| s.header("range").unwrap()).collect();
        let tail = 512 * 1024;
        assert_eq!(
            ranges,
            [
                "bytes=0-0".to_string(),
                format!("bytes={}-{}", total - tail, total - 1),
                format!("bytes=0-{}", tail - 1),
                far_range,
            ]
        );
        for s in &seen {
            assert_eq!(s.target, "/a.3tz?sig=S%2F1");
            assert_eq!(s.header("authorization"), Some("Bearer A"));
        }
        assert_eq!(calls.lock().unwrap().len(), seen.len());
        assert!(calls.lock().unwrap().iter().all(|u| *u == url));
        // With headers the archive gets no cache key; without, its key keeps
        // today's rule (the query cut off).
        let with = TilesetSource::Archive(Arc::new(ar));
        assert_eq!(with.entry_cache_key("x.glb"), None);
        let without = TilesetSource::Archive(Arc::new(
            block_on(crate::archive::Archive3tz::open(ByteSource::Http(url))).unwrap(),
        ));
        assert_eq!(
            without.entry_cache_key("x.glb"),
            Some(format!("{base}/a.3tz/x.glb"))
        );
        // Archive lookup is literal, so a name the Cache API would match to
        // another entry's key (fragment ignored, `%20` vs space, a trailing
        // space dropped, `./`) gets no key; nor does the archive URL's
        // fragment reach a key.
        for uri in [
            "a#1.glb",
            "a%20b.glb",
            "a b%.glb",
            "x.glb ",
            "a b.glb",
            "./x.glb",
            "c/./x.glb",
        ] {
            assert_eq!(without.entry_cache_key(uri), None, "{uri:?}");
        }
        let fragment = TilesetSource::Archive(Arc::new(
            block_on(crate::archive::Archive3tz::open(ByteSource::Http(format!(
                "{base}/a.3tz#v"
            ))))
            .unwrap(),
        ));
        assert_eq!(
            fragment.entry_cache_key("x.glb"),
            Some(format!("{base}/a.3tz/x.glb"))
        );
    }
}

/// A tiny HTTP/1.1 server on `127.0.0.1:0` for the request tests: one thread,
/// one request per connection, every request recorded before it is answered.
#[cfg(test)]
pub(crate) mod test_http {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};

    use crate::api::TileRequestHeaders;

    /// One request as the server saw it.
    #[derive(Debug, Clone)]
    pub struct Seen {
        /// The request target (`/t/tileset.json?sig=…`), byte for byte.
        pub target: String,
        /// Header lines, names lowercased.
        pub headers: Vec<(String, String)>,
    }

    impl Seen {
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.as_str())
        }
    }

    /// `(status line, extra header lines, body)`.
    pub type Answer = (String, Vec<(String, String)>, Vec<u8>);

    /// Start a server; returns `http://127.0.0.1:<port>` and the recorded
    /// requests. A request is on the channel before its answer is written, so
    /// once a client call returns, every request it made can be read with
    /// `try_iter`.
    pub fn serve(
        answer: impl Fn(&Seen) -> Answer + Send + 'static,
    ) -> (String, mpsc::Receiver<Seen>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                while !raw.windows(4).any(|w| w == b"\r\n\r\n") {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => raw.extend_from_slice(&buf[..n]),
                    }
                }
                let text = String::from_utf8_lossy(&raw).into_owned();
                let mut lines = text.split("\r\n");
                let target = lines
                    .next()
                    .and_then(|l| l.split(' ').nth(1))
                    .unwrap_or_default()
                    .to_string();
                let headers = lines
                    .filter_map(|l| l.split_once(": "))
                    .map(|(n, v)| (n.to_ascii_lowercase(), v.to_string()))
                    .collect();
                let seen = Seen { target, headers };
                let (status, extra, body) = answer(&seen);
                let _ = tx.send(seen);
                let mut out = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    body.len()
                );
                for (n, v) in extra {
                    out.push_str(&format!("{n}: {v}\r\n"));
                }
                out.push_str("\r\n");
                let _ = stream.write_all(out.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        (base, rx)
    }

    pub fn ok(body: &[u8]) -> Answer {
        ("200 OK".into(), Vec::new(), body.to_vec())
    }

    /// Answer a `Range: bytes=a-b` with `206` (clamped to the body), and
    /// anything else with the whole body.
    pub fn ranged(body: &[u8], seen: &Seen) -> Answer {
        let range = seen
            .header("range")
            .and_then(|r| r.strip_prefix("bytes="))
            .and_then(|r| r.split_once('-'))
            .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)));
        match range {
            Some((a, b)) if a < body.len() => {
                let b = b.min(body.len() - 1);
                (
                    "206 Partial Content".into(),
                    vec![(
                        "Content-Range".into(),
                        format!("bytes {a}-{b}/{}", body.len()),
                    )],
                    body[a..=b].to_vec(),
                )
            }
            _ => ok(body),
        }
    }

    /// A hook that sends `Authorization: Bearer <token>` and records every URL
    /// it was called with.
    pub fn bearer(token: &'static str) -> (TileRequestHeaders, Arc<Mutex<Vec<String>>>) {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let seen = calls.clone();
        let hook = TileRequestHeaders(Arc::new(move |url: &str| {
            seen.lock().unwrap().push(url.to_string());
            vec![("Authorization".to_string(), format!("Bearer {token}"))]
        }));
        (hook, calls)
    }

    /// A hook that returns `headers` and counts its calls.
    pub fn fixed(headers: Vec<(String, String)>) -> (TileRequestHeaders, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let hook = TileRequestHeaders(Arc::new(move |_: &str| {
            count.fetch_add(1, Ordering::Relaxed);
            headers.clone()
        }));
        (hook, calls)
    }
}
