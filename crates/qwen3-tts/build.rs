// Local Vulkan experiments require the matching Candle checkout.
// Keep the pinned release build independent of unreleased symbols.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(candle_frame)");
    println!("cargo::rerun-if-env-changed=TALECHIME_CANDLE_FRAME");
    if std::env::var_os("TALECHIME_CANDLE_FRAME").is_some_and(|x| x == "1") {
        println!("cargo::rustc-cfg=candle_frame");
    }
}
