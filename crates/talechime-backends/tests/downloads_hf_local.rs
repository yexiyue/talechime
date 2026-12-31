//! End-to-end download tests against an in-process HTTP mock standing in for
//! the Hub. Never touches the network; pinned commit revisions avoid revision
//! resolution requests.
use talechime_backends::downloads::{
    DownloadConfig, DownloadFailure, DownloadOptions, DownloadTransport, Downloads,
    FileProgressBridge, HubResource,
};

const REPO: &str = "example-team/example-model";
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const FILENAME: &str = "model.bin";

fn bridge(resource: &str, size: u64) -> FileProgressBridge {
    FileProgressBridge::new(tokio::sync::mpsc::channel(1).0, resource.into(), size)
}

fn resource() -> HubResource<'static> {
    HubResource {
        repo: REPO,
        revision: REVISION,
        filename: FILENAME,
        size: 13,
        sha256: "958fc29fabc266c3dbf13432936e396cfc6fe2b50c33a77457888896858e1463",
    }
}

fn downloads(endpoint: &str, cache_dir: std::path::PathBuf) -> Downloads {
    Downloads::with_options(
        &DownloadConfig {
            cache_dir,
            endpoint: Some(endpoint.to_owned()),
            token: None,
        },
        DownloadOptions {
            transport: DownloadTransport::Http,
            ..Default::default()
        },
    )
    .expect("local-hub downloads client")
}

#[tokio::test]
async fn auto_falls_back_when_mirror_advertises_xet_without_a_token_endpoint() {
    let payload = b"model-payload";
    let hash = sha256_hex(payload);
    let server = httpmock::MockServer::start();
    server.mock(|when, then| {
        when.method("HEAD").path_includes(FILENAME);
        then.status(200)
            .header("ETag", format!("\"{hash}\""))
            .header("X-Repo-Commit", REVISION)
            .header("X-Xet-Hash", "a".repeat(64))
            .header("Content-Length", "13");
    });
    let token = server.mock(|when, then| {
        when.method("GET").path_includes("/xet-read-token/");
        then.status(404);
    });
    let body = server.mock(|when, then| {
        when.method("GET").path_includes(FILENAME);
        then.status(200).body(payload.as_slice());
    });
    let root = tempfile::tempdir().unwrap();
    let client = Downloads::new(&DownloadConfig {
        cache_dir: root.path().join("cache"),
        endpoint: Some(server.base_url()),
        token: None,
    })
    .unwrap();
    let path = client
        .ensure_resource(resource(), bridge(FILENAME, 13))
        .await
        .unwrap();
    assert_eq!(std::fs::read(path).unwrap(), payload);
    token.assert_calls(1);
    body.assert_calls(1);
}

#[tokio::test]
async fn direct_cache_download_reuses_valid_and_repairs_corrupt_content() {
    let payload = b"model-payload".to_vec();
    let etag = format!("\"{}\"", sha256_hex(&payload));
    let server = httpmock::MockServer::start();
    let mock = server.mock(|when, then| {
        when.path_includes(format!("/{REVISION}/{FILENAME}"));
        then.status(200)
            .header("ETag", &etag)
            .header("X-Repo-Commit", REVISION)
            .body(payload.clone());
    });
    let root = tempfile::tempdir().unwrap();
    let client = downloads(&server.base_url(), root.path().join("hf-cache"));
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let download = client.ensure_resource(
        resource(),
        FileProgressBridge::new(tx, "test/model.bin".into(), 13),
    );
    let collect = async move {
        let mut values = Vec::new();
        while let Some(talechime_protocol::Event::ModelProgress {
            downloaded, total, ..
        }) = rx.recv().await
        {
            assert_eq!(total, 13);
            values.push(downloaded);
        }
        values
    };
    let (result, values) = tokio::join!(download, collect);
    let path = result.unwrap();
    assert!(path.starts_with(root.path().join("hf-cache").canonicalize().unwrap()));
    assert_eq!(std::fs::read(&path).unwrap(), payload);
    assert_eq!(values.last(), Some(&13));
    assert!(values.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(mock.calls(), 2);
    let again = client
        .ensure_resource(resource(), bridge(FILENAME, 13))
        .await
        .unwrap();
    assert_eq!(again, path);
    assert_eq!(mock.calls(), 2);
    // Isolated cache only: corruption of the same size must be detected by hash.
    // On Windows the snapshot is a separate copy. Damage both to force a refetch.
    let blob = root
        .path()
        .join("hf-cache/models--example-team--example-model/blobs")
        .join(resource().sha256);
    std::fs::write(&path, b"wrong-payload").unwrap();
    std::fs::write(&blob, b"wrong-payload").unwrap();
    let repaired = client
        .ensure_resource(resource(), bridge(FILENAME, 13))
        .await
        .unwrap();
    assert_eq!(std::fs::read(repaired).unwrap(), payload);
    assert_eq!(std::fs::read(blob).unwrap(), payload);
    assert!(mock.calls() > 2);
    assert!(!root.path().join("engine").exists());
}

#[tokio::test]
async fn ensure_reports_server_errors() {
    let server = httpmock::MockServer::start();
    let mock = server.mock(|when, then| {
        when.path_includes(format!("/{REVISION}/{FILENAME}"));
        then.status(404);
    });
    let root = tempfile::tempdir().expect("tempdir");
    let client = downloads(&server.base_url(), root.path().join("hf-cache"));
    let error = client
        .ensure_resource(resource(), bridge("test/missing.bin", 13))
        .await
        .expect_err("404 must fail");
    assert!(error.to_string().contains("download failed"), "{error}");
    assert!(!root.path().join("engine").exists());
    assert!(mock.calls() >= 1, "the server was asked");
}

#[tokio::test]
async fn gateway_failure_is_reported_as_network_error() {
    let server = httpmock::MockServer::start();
    server.mock(|when, then| {
        when.path_includes(format!("/{REVISION}/{FILENAME}"));
        then.status(502).body("private-response");
    });
    let root = tempfile::tempdir().unwrap();
    let error = downloads(&server.base_url(), root.path().join("hf-cache"))
        .ensure_resource(resource(), bridge("test/model.bin", 13))
        .await
        .unwrap_err();
    let message = format!("{error:#}");
    for private in [&server.base_url(), "private-response", REVISION, FILENAME] {
        assert!(!message.contains(private));
    }
    assert!(matches!(
        error.downcast_ref::<DownloadFailure>(),
        Some(DownloadFailure::Network(_))
    ));
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(bytes))
}

// Exercise the real HTTP cache path even when the Hub advertises Xet.
#[tokio::test]
async fn http_resume_validates_ranges_status_and_length_before_publication() {
    for case in [
        "resume",
        "ignored-range",
        "bad-range",
        "short-body",
        "forbidden",
    ] {
        let payload = b"model-payload";
        let hash = sha256_hex(payload);
        let server = httpmock::MockServer::start();
        server.mock(|when, then| {
            when.method("HEAD").path_includes(FILENAME);
            then.status(200)
                .header("ETag", format!("\"{hash}\""))
                .header("X-Repo-Commit", REVISION)
                .header("X-Xet-Hash", "unused")
                .header("Content-Length", "13");
        });
        let get = server.mock(|when, then| {
            when.method("GET")
                .path_includes(FILENAME)
                .header("range", "bytes=4-12");
            match case {
                "resume" => {
                    then.status(206)
                        .header("Content-Range", "bytes 4-12/13")
                        .body(&payload[4..]);
                }
                "ignored-range" => {
                    then.status(200).body(payload.as_slice());
                }
                "bad-range" => {
                    then.status(206)
                        .header("Content-Range", "bytes 0-8/13")
                        .body(&payload[4..]);
                }
                "short-body" => {
                    then.status(206)
                        .header("Content-Range", "bytes 4-12/13")
                        .body(&payload[..3]);
                }
                _ => {
                    then.status(403).body("forbidden");
                }
            }
        });
        let ignored = server.mock(|when, then| {
            when.method("GET")
                .path_includes(FILENAME)
                .header_missing("range");
            then.status(200).body(payload.as_slice());
        });
        let root = tempfile::tempdir().unwrap();
        let cache = root.path().join("hf-cache");
        let blobs = cache.join("models--example-team--example-model/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let incomplete = blobs.join(format!("{hash}.incomplete"));
        std::fs::write(&incomplete, &payload[..4]).unwrap();
        std::fs::write(
            blobs.join(format!("{hash}.incomplete.ranges.json")),
            serde_json::to_vec(&serde_json::json!({
                "version": 1, "total": 13, "chunk": 4 * 1024 * 1024, "etag": hash, "completed": [4]
            }))
            .unwrap(),
        )
        .unwrap();
        let result = downloads(&server.base_url(), cache)
            .ensure_resource(resource(), bridge(FILENAME, 13))
            .await;
        if case == "resume" || case == "ignored-range" {
            assert_eq!(std::fs::read(result.unwrap()).unwrap(), payload);
            assert!(!incomplete.exists());
        } else {
            assert!(result.is_err(), "{case}");
            assert!(
                !root.path().join("engine").exists(),
                "{case}: must not publish"
            );
            assert!(
                !blobs.join(&hash).exists(),
                "{case}: must not finalize cache"
            );
            assert!(incomplete.exists());
        }
        get.assert_calls(1);
        ignored.assert_calls(usize::from(case == "ignored-range"));
    }
}

#[tokio::test]
async fn mirror_absolute_metadata_redirect_drops_credentials_across_origins() {
    let payload = b"model-payload";
    let hub = httpmock::MockServer::start();
    let mirror = httpmock::MockServer::start();
    let mirror_request = mirror.mock(|when, then| {
        when.path_includes(FILENAME)
            .header("authorization", "Bearer diagnostic-test-token");
        then.status(308)
            .header("location", format!("{}/{FILENAME}", hub.base_url()));
    });
    let hub_request = hub.mock(|when, then| {
        when.path(format!("/{FILENAME}"))
            .header_missing("authorization");
        then.status(200)
            .header("ETag", format!("\"{}\"", sha256_hex(payload)))
            .header("X-Repo-Commit", REVISION)
            .body(payload.as_slice());
    });
    let root = tempfile::tempdir().unwrap();
    let client = Downloads::new(&DownloadConfig {
        cache_dir: root.path().join("cache"),
        endpoint: Some(mirror.base_url()),
        token: Some("diagnostic-test-token".into()),
    })
    .unwrap();
    let path = client
        .ensure_resource(resource(), bridge(FILENAME, 13))
        .await
        .unwrap();
    assert_eq!(std::fs::read(path).unwrap(), payload);
    mirror_request.assert_calls(1);
    hub_request.assert_calls(2);
}

#[tokio::test]
async fn metadata_bearing_redirect_does_not_head_the_cdn() {
    let payload = b"model-payload";
    let hub = httpmock::MockServer::start();
    let cdn = httpmock::MockServer::start();
    let head = hub.mock(|when, then| {
        when.method("HEAD").path_includes(FILENAME);
        then.status(302)
            .header("location", format!("{}/{FILENAME}", cdn.base_url()))
            .header("X-Linked-Etag", format!("\"{}\"", sha256_hex(payload)))
            .header("X-Linked-Size", "13")
            .header("X-Repo-Commit", REVISION);
    });
    let cdn_head = cdn.mock(|when, then| {
        when.method("HEAD");
        then.status(500);
    });
    let get = cdn.mock(|when, then| {
        when.method("GET").path_includes(FILENAME);
        then.status(200).body(payload.as_slice());
    });
    let root = tempfile::tempdir().unwrap();
    let path = downloads(&hub.base_url(), root.path().join("cache"))
        .ensure_resource(resource(), bridge(FILENAME, 13))
        .await
        .unwrap();
    assert_eq!(std::fs::read(path).unwrap(), payload);
    head.assert_calls(1);
    get.assert_calls(1);
    cdn_head.assert_calls(0);
}

#[tokio::test]
async fn anonymous_static_plan_reports_final_coverage_and_preserves_selection() {
    use talechime_backends::downloads::TransferPhase;
    use talechime_backends::{PinnedFile, PinnedManifest};
    let root = tempfile::tempdir().unwrap();
    let server = httpmock::MockServer::start();
    let head = server.mock(|when, then| {
        when.method("HEAD")
            .path_includes("nested/a.bin")
            .header_missing("authorization");
        then.status(405);
    });
    let body = server.mock(|when, then| {
        when.method("GET")
            .path_includes("nested/a.bin")
            .header_missing("authorization");
        then.status(200).body("abc");
    });
    let client = downloads(&server.base_url(), root.path().to_owned());
    const A: PinnedFile = PinnedFile {
        name: "nested/a.bin",
        size: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };
    let manifest = PinnedManifest {
        repo: REPO,
        revision: REVISION,
        files: &[A],
    };
    let replacement = PinnedManifest {
        files: &[PinnedFile {
            name: "nested/b.bin",
            ..A
        }],
        ..manifest
    };
    let plan = manifest.plan(&client).await.unwrap();
    let ids = plan.missing_identities();
    assert!(
        !replacement
            .plan(&client)
            .await
            .unwrap()
            .missing_identities()
            .is_subset(&ids)
    );
    head.assert_calls(0);
    let (tx, rx) = tokio::sync::watch::channel(Default::default());
    plan.prepare_observed(true, tx).await.unwrap();
    let last = rx.borrow()["nested/a.bin"];
    assert_eq!(last.phase, TransferPhase::Complete);
    assert_eq!(
        (last.covered, last.durable, last.verified, last.network),
        (3, 3, 3, Some(3))
    );
    assert!(
        manifest
            .plan(&client)
            .await
            .unwrap()
            .missing_identities()
            .is_empty()
    );
    head.assert_calls(1);
    body.assert_calls(1);
}

#[tokio::test]
async fn plain_git_object_keeps_its_hub_name_and_is_removable_offline() -> anyhow::Result<()> {
    use talechime_backends::{PinnedFile, PinnedManifest, Registry, RemovalTarget};
    let root = tempfile::tempdir()?;
    let server = httpmock::MockServer::start();
    let head = server.mock(|when, then| {
        when.method("HEAD");
        then.status(501);
    });
    let body = server.mock(|when, then| {
        when.method("GET");
        then.status(200)
            .body("Ref to https://github.com/modelscope/FunASR?tab=readme-ov-file#license\n");
    });
    let manifest = PinnedManifest {
        repo: "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        revision: "2365baeacb507f821a0c8120fcee3d484dba7a07",
        files: &[PinnedFile {
            name: "LICENSE",
            size: 71,
            sha256: "221c6df10b0931a5629adad671ea48fb7747e034c414b6d2bfa275bc3dd4ea17",
        }],
    };
    let config = DownloadConfig {
        cache_dir: root.path().join("hub"),
        endpoint: Some(server.base_url()),
        token: None,
    };
    let registry = Registry::with_storage_paths(
        root.path().join("data"),
        root.path().join("cache"),
        &config,
        Default::default(),
    )?;
    let plan = manifest.plan(registry.downloads()).await?;
    plan.prepare_observed(true, tokio::sync::watch::channel(Default::default()).0)
        .await?;
    let blob = config.cache_dir.join(format!(
        "models--{}/blobs/b5aafcccf5cfd5f7293c710bd6588dc6544eef2b",
        manifest.repo.replace('/', "--")
    ));
    assert!(blob.is_file());
    assert!(
        manifest
            .plan(registry.downloads())
            .await?
            .missing_identities()
            .is_empty()
    );
    let plan = registry
        .removal_plan(RemovalTarget::Pinned(manifest), &[manifest])
        .await?;
    assert!(registry.execute_removal(&plan).await?.complete);
    assert!(!blob.exists());
    head.assert_calls(1);
    body.assert_calls(1);
    Ok(())
}

#[tokio::test]
async fn plain_transfer_reopens_a_cancelled_process_checkpoint() -> anyhow::Result<()> {
    use talechime_backends::{PinnedFile, PinnedManifest, Registry, RemovalTarget};
    const CHILD: &str = "TALECHIME_TEST_RESUME_CACHE";
    let root = tempfile::tempdir()?;
    let inherited = std::env::var_os(CHILD);
    let cache = inherited
        .as_ref()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.path().join("hub"));
    if inherited.is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "plain_transfer_reopens_a_cancelled_process_checkpoint",
            ])
            .env(CHILD, &cache)
            .status()?;
        assert!(status.success());
    }
    let manifest = PinnedManifest {
        repo: REPO,
        revision: REVISION,
        files: &[PinnedFile {
            name: FILENAME,
            size: 13,
            sha256: "958fc29fabc266c3dbf13432936e396cfc6fe2b50c33a77457888896858e1463",
        }],
    };
    let (tx, mut rx) = tokio::sync::watch::channel(Default::default());
    if inherited.is_some() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let client = downloads(&format!("http://{}", listener.local_addr()?), cache);
        let task = tokio::spawn(async move {
            for response in [
                "HTTP/1.1 405 Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                "HTTP/1.1 206 OK\r\nContent-Range: bytes 0-12/13\r\nContent-Length: 13\r\n\r\nmodel",
            ] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = String::new();
                while !request.ends_with("\r\n\r\n") {
                    request.push(socket.read_u8().await.unwrap() as char);
                }
                socket.write_all(response.as_bytes()).await.unwrap();
                if response.ends_with("model") {
                    std::future::pending::<()>().await;
                }
            }
        });
        let plan = manifest.plan(&client).await?;
        tokio::select! {
            result=plan.prepare_observed(true,tx)=>panic!("unexpected completion: {result:?}"),
            _=tokio::time::sleep(std::time::Duration::from_secs(5))=>panic!("no partial bytes"),
            _=async {while rx.changed().await.is_ok(){if rx.borrow().get(FILENAME).is_some_and(|f|f.covered==5){break;}}}=>{}
        }
        task.abort();
        assert!(!client.checkpoint_failed());
        assert_eq!(rx.borrow()[FILENAME].durable, 5);
        return Ok(());
    }
    let server = httpmock::MockServer::start();
    let head = server.mock(|when, then| {
        when.method("HEAD");
        then.status(405);
    });
    let body = server.mock(|when, then| {
        when.method("GET").header("range", "bytes=5-12");
        then.status(206)
            .header("content-range", "bytes 5-12/13")
            .body("-payload");
    });
    let client = downloads(&server.base_url(), cache.clone());
    manifest
        .plan(&client)
        .await?
        .prepare_observed(true, tx)
        .await?;
    let final_file = rx.borrow()[FILENAME];
    assert_eq!(
        (final_file.baseline, final_file.network, final_file.verified),
        (5, Some(8), 13)
    );
    assert!(
        manifest
            .plan(&client)
            .await?
            .missing_identities()
            .is_empty()
    );
    let offline = Registry::with_storage_paths(
        root.path().join("data"),
        root.path().join("cache"),
        &DownloadConfig {
            cache_dir: cache,
            endpoint: Some("http://127.0.0.1:1".into()),
            token: None,
        },
        Default::default(),
    )?;
    let ready = manifest.plan(offline.downloads()).await?;
    assert!(ready.missing_identities().is_empty());
    ready
        .prepare_observed(true, tokio::sync::watch::channel(Default::default()).0)
        .await?;
    let plan = offline
        .removal_plan(RemovalTarget::Pinned(manifest), &[manifest])
        .await?;
    assert!(offline.execute_removal(&plan).await?.complete);
    assert_eq!(
        manifest
            .plan(offline.downloads())
            .await?
            .inventory()
            .missing_bytes,
        13
    );
    head.assert_calls(1);
    body.assert_calls(1);
    Ok(())
}

#[tokio::test]
async fn static_compatibility_never_retries_a_denial_or_publishes_bad_bytes() {
    for code in [401, 404, 429, 405] {
        let server = httpmock::MockServer::start();
        let root = tempfile::tempdir().unwrap();
        let head = server.mock(|when, then| {
            when.method("HEAD").header_missing("authorization");
            then.status(code);
        });
        let get = server.mock(|when, then| {
            when.method("GET").header_missing("authorization");
            then.status(200).body("model-payloae");
        });
        let client = downloads(&server.base_url(), root.path().into())
            .observed(true, tokio::sync::watch::channel(Default::default()).0);
        let error = client
            .ensure_resource(resource(), bridge(FILENAME, 13))
            .await
            .unwrap_err();
        let failure = error.downcast_ref::<DownloadFailure>().unwrap();
        assert!(
            matches!(
                (code, failure),
                (405, DownloadFailure::Integrity)
                    | (401, DownloadFailure::Auth(_))
                    | (429, DownloadFailure::RateLimited)
                    | (404, DownloadFailure::NotFound(_))
            ),
            "{code} {failure:?}"
        );
        head.assert_calls(1);
        get.assert_calls(usize::from(code == 405));
        let repo = root.path().join("models--example-team--example-model");
        assert!(
            !repo
                .join("snapshots")
                .join(REVISION)
                .join(FILENAME)
                .exists()
        );
        assert!(!repo.join("blobs").join(resource().sha256).exists());
    }
}
