// ort's prebuilt static ONNX Runtime (with CoreML objects) references ___isPlatformVersionAtLeast, which lives in
// clang's compiler-rt, not in rust's compiler_builtins. Link clang_rt.osx on macOS.
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        if let Ok(o) = std::process::Command::new("cc")
            .arg("--print-resource-dir")
            .output()
        {
            let d = String::from_utf8_lossy(&o.stdout).trim().to_string();
            println!("cargo:rustc-link-search=native={d}/lib/darwin");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}
