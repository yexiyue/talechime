use super::{DialogueIsolator, IsolationError::*, signal};
use std::{cell::Cell, path::PathBuf, time::Instant};

#[test]
fn manifest_is_pinned_and_missing_cache_is_offline() {
    fn assert_send<T: Send>() {}
    assert_send::<DialogueIsolator>();
    let root = tempfile::tempdir().unwrap();
    let manifest = DialogueIsolator::manifest();
    assert_eq!(manifest.files.len(), 1);
    assert_eq!(manifest.revision.len(), 40);
    assert_eq!(manifest.files[0].sha256.len(), 64);
    assert_eq!(manifest.files[0].size, 80_780_627);
    assert!(matches!(
        DialogueIsolator::load(root.path()),
        Err(ResourceUnavailable)
    ));
    assert!(root.path().read_dir().unwrap().next().is_none());
}

#[test]
fn rejects_bad_inputs_without_inference() {
    for (input, rate) in [
        (&[][..], 48000),
        (&[f32::NAN], 48000),
        (&[f32::INFINITY], 16000),
        (&[-1.1], 44100),
        (&[0.5], 7999),
        (&[1.], 192001),
        (&vec![0.; 480001], 8000),
    ] {
        assert_eq!(
            signal::process(input, rate, &|| false, |_| unreachable!()),
            Err(InvalidInput)
        );
    }
    let silent = vec![0.; 480000];
    assert_eq!(
        signal::process(&silent, 8000, &|| false, |_| unreachable!()).unwrap(),
        silent
    );
}

#[test]
fn identity_stft_preserves_tails_impulses_and_overlap() {
    let mut fft = signal::Transform::new();
    for len in [1, 20, 512, 1024, 1025, 144000, 144001, 264001, 384000] {
        let mut x: Vec<_> = (0..len).map(|i| 0.3 * (i as f32 * 0.173).sin()).collect();
        for i in [0, 119999, 120000, 143999, 144000, len - 1] {
            if i < len {
                x[i] = 0.95;
            }
        }
        let mut count = 0;
        let y = signal::process(&x, 48000, &|| false, |part| {
            assert!(part.len() <= 144000);
            count += 1;
            fft.filter(part, Ok)
        })
        .unwrap();
        assert_eq!(count, 1 + len.saturating_sub(144000).div_ceil(120000));
        assert_eq!(x.len(), y.len());
        let error = x
            .iter()
            .zip(y)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(error < 2e-6, "len={len} error={error}");
    }
}

#[test]
fn non_native_rates_retain_original_sample_count_and_origin() {
    for rate in [8000, 16000, 22050, 44100, 96000, 192000] {
        for len in [1, 103, 4097] {
            let mut x = vec![0.; len];
            x[len / 2] = 0.8;
            let y = signal::process(&x, rate, &|| false, |a| Ok(a.to_vec())).unwrap();
            assert_eq!(y.len(), len);
            let peak = y
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0;
            assert!(
                peak.abs_diff(len / 2) <= 1,
                "rate={rate} len={len} peak={peak}"
            );
        }
    }
}

#[test]
fn cancellation_and_failure_never_return_partial_pcm() {
    let calls = Cell::new(0);
    let x = vec![0.25; 150000];
    for limit in [0, 1, 2] {
        calls.set(0);
        let r = signal::process(&x, 48000, &|| calls.get() >= limit, |a| {
            calls.set(calls.get() + 1);
            Ok(a.to_vec())
        });
        assert_eq!(r, Err(Cancelled));
        assert_eq!(calls.get(), limit);
    }
    for bad in [Ok(vec![]), Ok(vec![f32::NAN]), Err(InferenceFailed)] {
        let result = signal::process(&[1.], 48000, &|| false, |_| bad.clone());
        assert!(matches!(result, Err(InvalidOutput | InferenceFailed)));
    }
    let mut fft = signal::Transform::new();
    assert_eq!(fft.filter(&[1.], |_| Ok(vec![])), Err(InvalidOutput));
    assert_eq!(
        fft.filter(&[1.], |mut v| {
            v[0] = f32::NAN;
            Ok(v)
        }),
        Err(InvalidOutput)
    );
    assert_eq!(
        signal::process(&x, 48000, &|| false, |a| Ok(a.to_vec())).unwrap(),
        x
    );
}

#[test]
#[ignore = "requires TALECHIME_TEST_HUB, never downloads"]
fn offline_bandit_reuses_session_and_rejects_changed_cache() -> anyhow::Result<()> {
    let cache = PathBuf::from(std::env::var_os("TALECHIME_TEST_HUB").expect("TALECHIME_TEST_HUB"));
    let t = Instant::now();
    let mut session = DialogueIsolator::load(&cache)?;
    eprintln!("cold load {:?}", t.elapsed());
    let signal: Vec<_> = (0..48001).map(|i| 0.2 * (0.15 * i as f32).sin()).collect();
    let first = session.isolate(&cache, &signal, 48000, || false)?;
    assert_eq!(first.len(), signal.len());
    let start = Instant::now();
    let polls = Cell::new(0);
    let result = session.isolate(&cache, &vec![0.25; 60 * 48000], 48000, || {
        polls.set(polls.get() + 1);
        polls.get() >= 4
    });
    assert_eq!(result, Err(Cancelled));
    eprintln!("cancel after first window {:?}", start.elapsed());
    let next = session.isolate(&cache, &signal, 48000, || false)?;
    assert!(first.iter().zip(next).all(|(a, b)| (a - b).abs() < 1e-5));
    let empty = tempfile::tempdir()?;
    assert_eq!(
        session.isolate(empty.path(), &signal, 48000, || false),
        Err(ResourceChanged)
    );
    // Exercise replacement only on a private copy. The original caller's
    // cached blob and links are never modified by these tests.
    let manifest = DialogueIsolator::manifest();
    let file = manifest.files[0];
    let dir = empty
        .path()
        .join(format!("models--{}", manifest.repo.replace('/', "--")))
        .join("snapshots")
        .join(manifest.revision);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(file.name);
    let source = manifest.verified_path(&cache, file.name)?.unwrap();
    std::fs::copy(&source, &path)?;
    let mut other = DialogueIsolator::load(empty.path())?;
    drop(session);
    let output = other.isolate(empty.path(), &signal, 48000, || false)?;
    assert_eq!(output.len(), first.len());
    std::fs::rename(&path, dir.join("old"))?;
    std::fs::File::create(&path)?.set_len(file.size)?;
    assert_eq!(
        other.isolate(empty.path(), &signal, 48000, || false),
        Err(ResourceChanged)
    );
    assert!(matches!(
        DialogueIsolator::load(empty.path()),
        Err(ResourceUnavailable)
    ));
    drop(other);
    std::fs::remove_file(&path)?;
    std::fs::rename(dir.join("old"), &path)?;
    let mut restored = DialogueIsolator::load(empty.path())?;
    std::fs::remove_file(&path)?;
    assert_eq!(
        restored.isolate(empty.path(), &signal, 48000, || false),
        Err(ResourceChanged)
    );
    Ok(())
}

#[test]
#[ignore = "requires TALECHIME_TEST_HUB and local authorized f32le fixtures"]
fn offline_bandit_matches_reference() -> anyhow::Result<()> {
    let cache = PathBuf::from(std::env::var_os("TALECHIME_TEST_HUB").expect("TALECHIME_TEST_HUB"));
    let dir = PathBuf::from(std::env::var_os("TALECHIME_DIALOGUE_FIXTURES").expect("fixture dir"));
    let mut session = DialogueIsolator::load(&cache)?;
    for n in 0..4 {
        let read = |suffix: &str| -> anyhow::Result<Vec<f32>> {
            let data = std::fs::read(dir.join(format!("{n}.{suffix}")))?;
            assert_eq!(data.len(), 384000 * 4);
            Ok(data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect())
        };
        let input = read("mix")?;
        let reference = read("reference")?;
        let clean = read("clean")?;
        let t = Instant::now();
        let out = session.isolate(&cache, &input, 48000, || false)?;
        let time = t.elapsed();
        assert_eq!(out.len(), input.len());
        let max_err = out
            .iter()
            .zip(&reference)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| x as f64 * y as f64)
                .sum::<f64>()
        };
        let projected = dot(&out, &clean).powi(2) / dot(&clean, &clean);
        let score = 10. * (projected / (dot(&out, &out) - projected)).log10();
        eprintln!("fixture={n} time={time:?} max_abs={max_err} si_sdr={score:.2} dB");
        assert!(max_err < 1e-3 && score > 12.);
    }
    Ok(())
}
