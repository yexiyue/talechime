use std::{path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    // ORT's static CoreML objects call __isPlatformVersionAtLeast. Rust's
    // -nodefaultlibs omits the compiler runtime that normally provides it.
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    let clang = Command::new("xcrun")
        .args(["--sdk", "macosx", "clang", "--print-resource-dir"])
        .output()
        .expect("macOS builds require Xcode or Command Line Tools");
    assert!(clang.status.success(), "cannot locate the macOS Clang SDK");
    let resources = String::from_utf8(clang.stdout).expect("invalid Clang resource path");
    let dir = PathBuf::from(resources.trim()).join("lib/darwin");
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
