plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "io.github.manofjello.custardfish"
    compileSdk { version = release(37) }
    ndkVersion = "30.0.16248370"
    defaultConfig {
        applicationId = "io.github.manofjello.custardfish"
        // The on-device recognizer came with Android 12.
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "trial"
        ndk { abiFilters += "arm64-v8a" }
    }
    buildFeatures { compose = true }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.13.1")
    // How Kotlin calls the Rust core (`crates/fsc-phone`).
    implementation("net.java.dev.jna:jna:5.19.1@aar")
}
