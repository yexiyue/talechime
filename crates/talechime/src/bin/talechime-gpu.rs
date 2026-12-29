//! Standalone GPU engine. The parent provides a private, disposable directory.
#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let scratch = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing staging directory"))?;
    anyhow::ensure!(args.next().is_none(), "unexpected arguments");
    talechime::run_local(talechime::isolated::serve(
        std::path::Path::new(&scratch),
        talechime::Device::Cuda,
    ))
    .await
}
