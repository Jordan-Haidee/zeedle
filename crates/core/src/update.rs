//! Shared GitHub release checking and installer downloading.
//!
//! The release version is the frontend's own `CARGO_PKG_VERSION` (kept in
//! lockstep across frontends by `packager/package.py --sync-version`), not
//! zeedle-core's crate version. Asset file names follow the packager
//! convention (`packager/package.py: filename`), so a release is selected
//! purely by `gui` id + host OS/arch with no extra manifest to maintain.
//! Frontends only invoke this on Windows for now; the HTTP logic itself is
//! platform-agnostic and synchronous so it can run on a plain thread in
//! every frontend regardless of its async runtime.

use std::{
    fmt,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::Deserialize;

/// GitHub API endpoint for the newest stable release, unless overridden.
pub const DEFAULT_LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/Jordan-Haidee/Zeedle/releases/latest";

/// Environment variable that replaces the endpoint above (dev/testing).
pub const API_URL_ENV: &str = "ZEEDLE_UPDATE_API_URL";

/// Minimum gap between two automatic checks (manual checks ignore this).
pub const AUTO_CHECK_INTERVAL_SECS: u64 = 24 * 60 * 60;

#[derive(Debug)]
pub enum UpdateError {
    Http(String),
    Json(String),
    Io(std::io::Error),
    InvalidVersion(String),
    AssetNotFound(String),
    /// This operation is only implemented on the host platform family.
    UnsupportedPlatform,
    /// Spawning the downloaded installer failed.
    Launch(String),
}

impl fmt::Display for UpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(message) => write!(f, "update request failed: {message}"),
            Self::Json(message) => write!(f, "invalid release response: {message}"),
            Self::Io(error) => write!(f, "update file error: {error}"),
            Self::InvalidVersion(version) => write!(f, "invalid version: {version}"),
            Self::AssetNotFound(name) => write!(f, "release asset not found: {name}"),
            Self::UnsupportedPlatform => write!(f, "unsupported platform"),
            Self::Launch(message) => write!(f, "failed to launch installer: {message}"),
        }
    }
}

impl std::error::Error for UpdateError {}

impl From<std::io::Error> for UpdateError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<ureq::Error> for UpdateError {
    fn from(error: ureq::Error) -> Self {
        Self::Http(error.to_string())
    }
}

/// A newer release plus the download asset for this frontend and platform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub version: String,
    pub html_url: String,
    pub asset_name: String,
    pub asset_url: String,
    pub asset_size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateOutcome {
    UpToDate,
    Available(ReleaseInfo),
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    html_url: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

/// Parse an `x.y.z` version, tolerating a leading `v` on release tags.
#[must_use]
pub fn parse_version(text: &str) -> Option<(u32, u32, u32)> {
    let text = text.strip_prefix(['v', 'V']).unwrap_or(text);
    let mut parts = text.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Whether `candidate` is a strictly newer numeric `x.y.z` version.
#[must_use]
pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (parse_version(candidate), parse_version(current)) {
        (Some(candidate), Some(current)) => candidate > current,
        // Unparseable input is never an automatic update (packager also
        // enforces numeric x.y.z release versions).
        _ => false,
    }
}

/// The release asset file name the packager produces for one target.
#[must_use]
pub fn asset_name_for(gui: &str, version: &str, os: &str, arch: &str) -> Option<String> {
    match os {
        "windows" => {
            let arch = match arch {
                "x86_64" => "x64",
                "aarch64" => "arm64",
                _ => return None,
            };
            Some(format!("zeedle-{gui}-{version}-windows-{arch}-setup.exe"))
        }
        "macos" => {
            let arch = match arch {
                "x86_64" => "x64",
                "aarch64" => "arm64",
                _ => return None,
            };
            Some(format!("zeedle-{gui}-{version}-macos-{arch}.dmg"))
        }
        "linux" => {
            let arch = match arch {
                "x86_64" => "amd64",
                "aarch64" => "arm64",
                _ => return None,
            };
            Some(format!("zeedle-{gui}_{version}_{arch}.deb"))
        }
        _ => None,
    }
}

/// Asset name for the build host; `None` on an arch the packager skips.
#[must_use]
pub fn host_asset_name(gui: &str, version: &str) -> Option<String> {
    asset_name_for(gui, version, std::env::consts::OS, std::env::consts::ARCH)
}

#[must_use]
pub fn latest_release_url() -> String {
    std::env::var(API_URL_ENV)
        .ok()
        .filter(|url| !url.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_LATEST_RELEASE_URL.to_string())
}

#[must_use]
pub fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Whether an automatic check is due: never checked, or the interval passed.
#[must_use]
pub fn should_auto_check(now_secs: u64, last_checked_secs: u64) -> bool {
    last_checked_secs == 0 || now_secs.saturating_sub(last_checked_secs) >= AUTO_CHECK_INTERVAL_SECS
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(timeout)).build().new_agent()
}

/// Turn a GitHub latest-release JSON body into an outcome for `gui`.
fn parse_latest(
    body: &str,
    gui: &str,
    current_version: &str,
    os: &str,
    arch: &str,
) -> Result<UpdateOutcome, UpdateError> {
    let release: GhRelease =
        serde_json::from_str(body).map_err(|e| UpdateError::Json(e.to_string()))?;
    if release.draft || release.prerelease {
        return Ok(UpdateOutcome::UpToDate);
    }
    let version =
        release.tag_name.strip_prefix(['v', 'V']).unwrap_or(&release.tag_name).to_string();
    if parse_version(&version).is_none() {
        return Err(UpdateError::InvalidVersion(release.tag_name));
    }
    if !is_newer(&version, current_version) {
        return Ok(UpdateOutcome::UpToDate);
    }
    let expected =
        asset_name_for(gui, &version, os, arch).ok_or(UpdateError::UnsupportedPlatform)?;
    let asset = release
        .assets
        .iter()
        .find(|asset| asset.name == expected)
        .ok_or_else(|| UpdateError::AssetNotFound(expected.clone()))?;
    Ok(UpdateOutcome::Available(ReleaseInfo {
        version,
        html_url: release.html_url,
        asset_name: asset.name.clone(),
        asset_url: asset.browser_download_url.clone(),
        asset_size: asset.size,
    }))
}

/// Check the latest stable GitHub release for this frontend.
///
/// Blocking: callers should run this on a background thread.
pub fn check_for_update(gui: &str, current_version: &str) -> Result<UpdateOutcome, UpdateError> {
    check_for_update_at(gui, current_version, &latest_release_url())
}

pub fn check_for_update_at(
    gui: &str,
    current_version: &str,
    url: &str,
) -> Result<UpdateOutcome, UpdateError> {
    let user_agent = format!("Zeedle/{gui}/{current_version}");
    let mut response = agent(Duration::from_secs(30))
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .header("User-Agent", user_agent)
        .call()?;
    let mut body = String::new();
    response.body_mut().as_reader().read_to_string(&mut body).map_err(UpdateError::from)?;
    parse_latest(&body, gui, current_version, std::env::consts::OS, std::env::consts::ARCH)
}

/// Download the release asset to `dest`, reporting `(downloaded, total)`
/// byte counts after every chunk. Partial files are removed on error.
/// Blocking: callers should run this on a background thread.
pub fn download_update(
    info: &ReleaseInfo,
    dest: &Path,
    mut on_progress: impl FnMut(u64, u64),
) -> Result<PathBuf, UpdateError> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let result = download_to(info, dest, &mut on_progress);
    if result.is_err() {
        let _ = std::fs::remove_file(dest);
    }
    result.map(|()| dest.to_path_buf())
}

fn download_to(
    info: &ReleaseInfo,
    dest: &Path,
    on_progress: &mut dyn FnMut(u64, u64),
) -> Result<(), UpdateError> {
    let mut response = agent(Duration::from_secs(600))
        .get(&info.asset_url)
        .header("Accept", "application/octet-stream")
        .call()?;
    let total = info.asset_size;
    let mut file = std::fs::File::create(dest)?;
    let mut reader = response.body_mut().as_reader();
    let mut buffer = vec![0_u8; 64 * 1024].into_boxed_slice();
    let mut downloaded = 0_u64;
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])?;
        downloaded += read as u64;
        on_progress(downloaded, total);
    }
    Ok(())
}

/// Default download destination inside the system temp directory.
#[must_use]
pub fn download_path_for(info: &ReleaseInfo) -> PathBuf {
    std::env::temp_dir().join(&info.asset_name)
}

/// Launch a downloaded Windows installer (Inno Setup), detached.
///
/// The wizard is shown normally instead of `/SILENT` on purpose: the
/// installer's `[Run] postinstall` entry uses `skipifsilent`, so a silent
/// install would leave the user with no running app afterwards. The
/// caller is expected to quit right after this returns so the installer
/// can replace the application files (`CloseApplications=yes`).
#[cfg(windows)]
pub fn launch_installer(path: &Path) -> Result<(), UpdateError> {
    std::process::Command::new(path)
        .spawn()
        .map_err(|error| UpdateError::Launch(error.to_string()))?;
    Ok(())
}

#[cfg(not(windows))]
pub fn launch_installer(_path: &Path) -> Result<(), UpdateError> {
    Err(UpdateError::UnsupportedPlatform)
}

#[cfg(test)]
mod tests {
    use super::{
        ReleaseInfo, UpdateOutcome, asset_name_for, download_update, host_asset_name, is_newer,
        parse_latest, parse_version, should_auto_check,
    };

    /// Serve one HTTP response on a loopback port; returns (base_url, thread).
    fn serve_once(body: &str, content_type: &str) -> (String, std::thread::JoinHandle<()>) {
        use std::{
            io::{Read, Write},
            net::TcpListener,
            thread,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = body.to_string();
        let content_type = content_type.to_string();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let _ = stream.read(&mut buf);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });
        (format!("http://127.0.0.1:{port}"), handle)
    }

    #[test]
    fn versions_parse_and_compare() {
        assert_eq!(parse_version("v0.9.1"), Some((0, 9, 1)));
        assert_eq!(parse_version("0.9.1"), Some((0, 9, 1)));
        assert_eq!(parse_version("V1.0.0"), Some((1, 0, 0)));
        assert_eq!(parse_version("1.0"), None);
        assert_eq!(parse_version("1.0.0.1"), None);
        assert_eq!(parse_version("nightly"), None);
        assert!(is_newer("0.9.0", "0.8.4"));
        assert!(is_newer("v1.0.0", "0.9.9"));
        assert!(!is_newer("0.8.4", "0.8.4"));
        assert!(!is_newer("0.8.3", "0.8.4"));
        assert!(!is_newer("bogus", "0.8.4"));
    }

    #[test]
    fn asset_names_match_the_packager_convention() {
        assert_eq!(
            asset_name_for("slint", "0.9.0", "windows", "x86_64").as_deref(),
            Some("zeedle-slint-0.9.0-windows-x64-setup.exe")
        );
        assert_eq!(
            asset_name_for("iced", "0.9.0", "windows", "aarch64").as_deref(),
            Some("zeedle-iced-0.9.0-windows-arm64-setup.exe")
        );
        assert_eq!(
            asset_name_for("qt", "0.9.0", "linux", "x86_64").as_deref(),
            Some("zeedle-qt_0.9.0_amd64.deb")
        );
        assert_eq!(
            asset_name_for("nsh", "0.9.0", "linux", "aarch64").as_deref(),
            Some("zeedle-nsh_0.9.0_arm64.deb")
        );
        assert_eq!(
            asset_name_for("gpui", "0.9.0", "macos", "aarch64").as_deref(),
            Some("zeedle-gpui-0.9.0-macos-arm64.dmg")
        );
        assert_eq!(asset_name_for("slint", "0.9.0", "windows", "x86"), None);
        assert_eq!(asset_name_for("slint", "0.9.0", "freebsd", "x86_64"), None);
    }

    #[test]
    fn host_asset_name_is_some_on_packager_arches() {
        if cfg!(any(all(target_arch = "x86_64"), all(target_arch = "aarch64"))) {
            assert!(host_asset_name("slint", "0.9.0").is_some());
        }
    }

    #[test]
    fn auto_check_throttle() {
        assert!(should_auto_check(1_000_000, 0));
        assert!(should_auto_check(1_000_000 + 86_400, 1_000_000));
        assert!(!should_auto_check(1_000_000 + 86_399, 1_000_000));
        assert!(!should_auto_check(500, 1_000_000));
    }

    const RELEASE_JSON: &str = r#"{
        "tag_name": "v0.9.0",
        "html_url": "https://github.com/Jordan-Haidee/Zeedle/releases/tag/v0.9.0",
        "draft": false,
        "prerelease": false,
        "assets": [
            {"name": "zeedle-slint-0.9.0-windows-x64-setup.exe",
             "browser_download_url": "https://example.invalid/slint.exe", "size": 42},
            {"name": "zeedle-slint-0.9.0-windows-arm64-setup.exe",
             "browser_download_url": "https://example.invalid/slint-arm.exe", "size": 43}
        ]
    }"#;

    #[test]
    fn parse_latest_finds_the_matching_asset() {
        let outcome = parse_latest(RELEASE_JSON, "slint", "0.8.4", "windows", "x86_64").unwrap();
        let UpdateOutcome::Available(info) = outcome else {
            panic!("expected an available update");
        };
        assert_eq!(info.version, "0.9.0");
        assert_eq!(info.asset_name, "zeedle-slint-0.9.0-windows-x64-setup.exe");
        assert_eq!(info.asset_size, 42);
    }

    #[test]
    fn parse_latest_reports_up_to_date_and_missing_assets() {
        let outcome = parse_latest(RELEASE_JSON, "slint", "0.9.0", "windows", "x86_64").unwrap();
        assert_eq!(outcome, UpdateOutcome::UpToDate);

        // Newer release but no asset for this gui/platform: surface it
        // instead of falsely claiming the app is current.
        let missing = parse_latest(RELEASE_JSON, "qt", "0.8.4", "linux", "x86_64");
        assert!(matches!(missing, Err(super::UpdateError::AssetNotFound(_))));

        let prerelease = RELEASE_JSON.replace("\"prerelease\": false", "\"prerelease\": true");
        let outcome = parse_latest(&prerelease, "slint", "0.8.4", "windows", "x86_64").unwrap();
        assert_eq!(outcome, UpdateOutcome::UpToDate);
    }

    #[test]
    fn download_writes_the_asset_and_reports_progress() {
        let (base, server) = serve_once("hello", "application/octet-stream");
        let info = ReleaseInfo {
            version: "0.9.0".into(),
            html_url: String::new(),
            asset_name: "zeedle-slint-0.9.0-windows-x64-setup.exe".into(),
            asset_url: format!("{base}/asset.exe"),
            asset_size: 5,
        };
        let dest =
            std::env::temp_dir().join(format!("zeedle-update-test-{}.exe", std::process::id()));
        let mut seen = Vec::new();
        let path = download_update(&info, &dest, |done, total| seen.push((done, total))).unwrap();
        server.join().unwrap();
        assert_eq!(path, dest);
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
        assert_eq!(seen.last(), Some(&(5, 5)));
        assert!(seen.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        std::fs::remove_file(dest).unwrap();
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn check_against_a_local_release_endpoint() {
        use super::check_for_update_at;

        let (base, server) = serve_once(RELEASE_JSON, "application/json");
        let outcome =
            check_for_update_at("slint", "0.8.4", &format!("{base}/releases/latest")).unwrap();
        server.join().unwrap();
        let UpdateOutcome::Available(info) = outcome else {
            panic!("expected an available update");
        };
        assert_eq!(info.version, "0.9.0");
        assert_eq!(info.asset_name, "zeedle-slint-0.9.0-windows-x64-setup.exe");
    }

    #[test]
    fn parse_latest_rejects_bad_json_and_versions() {
        assert!(parse_latest("not json", "slint", "0.1.0", "windows", "x86_64").is_err());
        let bad_tag = RELEASE_JSON.replace("v0.9.0", "nightly");
        assert!(matches!(
            parse_latest(&bad_tag, "slint", "0.1.0", "windows", "x86_64"),
            Err(super::UpdateError::InvalidVersion(_))
        ));
    }
}
