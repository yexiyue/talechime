//! Immutable model aliases. They never participate in cache or plan identity.
use super::HubResource;
use hf_hub::repository::pinned::{Platform, PlatformFile};
use serde::Deserialize;
use std::sync::LazyLock;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Weight<'a> {
    repo: &'a str,
    revision: &'a str,
    filename: &'a str,
    size: u64,
    sha256: &'a str,
    sample_sha256: &'a str,
    #[serde(borrow)]
    routes: Vec<Location<'a>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Location<'a> {
    platform: Platform,
    repo: &'a str,
    revision: &'a str,
    filename: &'a str,
}

static WEIGHTS: LazyLock<Vec<Weight<'static>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("platforms.json")).expect("validated platform inventory")
});

pub(super) fn routes(file: HubResource<'_>) -> Vec<PlatformFile<'static>> {
    let Some(weight) = WEIGHTS.iter().find(|w| {
        w.repo == file.repo
            && w.revision == file.revision
            && w.filename == file.filename
            && w.size == file.size
            && w.sha256 == file.sha256
    }) else {
        return Vec::new();
    };
    weight
        .routes
        .iter()
        .map(|r| PlatformFile {
            platform: r.platform,
            repo: r.repo,
            revision: r.revision,
            filename: r.filename,
            sample_sha256: weight.sample_sha256,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::downloads::{DownloadConfig, Downloads};
    use crate::{PinnedFile, PinnedManifest};
    use std::collections::BTreeSet;

    #[test]
    fn catalog_is_unique_and_binds_every_identity_field() {
        let mut keys = BTreeSet::new();
        let mut counts = [0; 3];
        for w in WEIGHTS.iter() {
            assert!(keys.insert((w.repo, w.revision, w.filename)));
            let f = HubResource {
                repo: w.repo,
                revision: w.revision,
                filename: w.filename,
                size: w.size,
                sha256: w.sha256,
            };
            assert!(super::super::git_blob(f.repo, f.revision, f.filename).is_none());
            assert!(w.size >= 8 * 1024 * 1024 + 65536);
            for hash in [w.sha256, w.sample_sha256] {
                assert_eq!(hex::decode(hash).unwrap().len(), 32);
            }
            let candidates = routes(f);
            assert!(!candidates.is_empty());
            for (i, r) in candidates.iter().enumerate() {
                assert!(
                    candidates[..i]
                        .iter()
                        .all(|prev| prev.platform != r.platform)
                );
                assert_eq!(hex::decode(r.revision).unwrap().len(), 20);
                counts[match r.platform {
                    Platform::ModelScope => 0,
                    Platform::GitCode => 1,
                    Platform::Modelers => 2,
                }] += 1;
            }
            for other in [
                HubResource {
                    repo: "other/model",
                    ..f
                },
                HubResource {
                    revision: "other",
                    ..f
                },
                HubResource {
                    filename: "other",
                    ..f
                },
                HubResource {
                    size: f.size + 1,
                    ..f
                },
                HubResource {
                    sha256: w.sample_sha256,
                    ..f
                },
            ] {
                assert!(routes(other).is_empty());
            }
        }
        assert_eq!(keys.len(), 29);
        assert_eq!(counts, [27, 24, 14]);
    }

    #[test]
    fn routing_requires_anonymous_opt_in_and_http_permission() {
        use crate::downloads::{DownloadOptions, DownloadTransport};
        let root = tempfile::tempdir().unwrap();
        for (token, transport, expected) in [
            (None, DownloadTransport::Auto, true),
            (None, DownloadTransport::Http, true),
            (None, DownloadTransport::Xet, false),
            (Some("synthetic".to_owned()), DownloadTransport::Auto, false),
        ] {
            let mut client = Downloads::with_options(
                &DownloadConfig {
                    cache_dir: root.path().into(),
                    endpoint: None,
                    token,
                },
                DownloadOptions {
                    transport,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(!client.automatic_weights);
            client.automatic_weights(true);
            assert_eq!(client.automatic_weights, expected);
            assert!(
                !client
                    .clone()
                    .observed(false, tokio::sync::watch::channel(Default::default()).0)
                    .plain_files
            );
            client.automatic_weights(false);
            assert!(!client.automatic_weights);
        }
    }

    #[tokio::test]
    #[ignore = "downloads a public 88 MB weight"]
    async fn live_platform_plan_uses_anonymous_route_and_reuses_snapshot() {
        const MANIFEST: PinnedManifest = PinnedManifest {
            repo: "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano",
            revision: "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68",
            files: &[PinnedFile {
                name: "model-00001-of-00001.safetensors",
                size: 87922568,
                sha256: "34d9880d805eecb21bde975202b1c256dbd0eb98c8680b9d3aeffd2bc6ac2f67",
            }],
        };
        let root = tempfile::tempdir().unwrap();
        let downloads = Downloads::new(&DownloadConfig {
            cache_dir: root.path().into(),
            endpoint: Some("http://127.0.0.1:9".into()),
            token: None,
        })
        .unwrap();
        let plan = MANIFEST.plan(&downloads).await.unwrap();
        let (tx, rx) = tokio::sync::watch::channel(Default::default());
        plan.with_automatic_weight_sources(true)
            .prepare_observed(false, tx)
            .await
            .unwrap();
        let last = rx.borrow()[MANIFEST.files[0].name];
        eprintln!(
            "platform={:?}, covered={}, verified={}",
            last.platform, last.covered, last.verified
        );
        assert!(last.platform.is_some());
        assert_eq!(last.verified, MANIFEST.files[0].size);
        assert_eq!(
            MANIFEST
                .plan(&downloads)
                .await
                .unwrap()
                .inventory()
                .missing_bytes,
            0
        );
    }
}
