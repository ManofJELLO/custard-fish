#!/bin/sh
# Builds the app: the Rust core for the phone, its Kotlin side, then the app.
# Needs cargo with the aarch64-linux-android target, cargo-ndk, ANDROID_HOME
# and ANDROID_NDK_HOME, and Python. Arguments go to Gradle (default: assembleDebug).
set -eu
cd "$(dirname "$0")/.."
target=${CARGO_TARGET_DIR:-target}
cargo ndk -t arm64-v8a -P 31 -o android/app/src/main/jniLibs build -q -p fsc-phone --lib --release -j 6
android/licences.py android/app/src/main/licences/licences.txt
# The bindings are read from a build that still has its symbols.
cargo build -q -p fsc-phone --lib -j 6
cargo run -q -p fsc-phone --features bindgen --bin phone-bindgen -j 6 -- generate \
    --library "$target/debug/libfsc_phone.so" --language kotlin --no-format --out-dir android/app/src/main/java
cd android
exec ./gradlew --no-daemon "${@:-assembleDebug}"
