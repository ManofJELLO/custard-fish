// whisper.cpp's Metal code asks which macOS it's on (`@available`), and what
// answers is in clang's own runtime library, in a folder of clang's that the
// linker doesn't look in by itself.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let said = std::process::Command::new("clang").arg("--print-search-dirs").output().expect("clang, to build whisper.cpp with");
    let said = String::from_utf8_lossy(&said.stdout);
    let folder = said.lines().find_map(|l| l.strip_prefix("libraries: =")).and_then(|l| l.split(':').next());
    println!("cargo:rustc-link-search={}/lib/darwin", folder.expect("clang names its libraries' folder"));
    println!("cargo:rustc-link-lib=clang_rt.osx");
}
