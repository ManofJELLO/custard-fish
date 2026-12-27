plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "io.github.manofjello.custardfish"
    compileSdk { version = release(37) }
    ndkVersion = "30.0.16248370"
    // `-Pbeside`: another app beside the one on the phone, with pairing and
    // settings of its own, for tests.
    buildTypes {
        debug { if (project.hasProperty("beside")) applicationIdSuffix = ".beside" }
    }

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
    // The popup's font, and its licence.
    sourceSets["main"].assets.srcDir("../../crates/fsc-app/fonts")
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.activity:activity-compose:1.13.1")
    // To read the computer's code with the camera.
    implementation("androidx.camera:camera-camera2:1.7.0")
    implementation("androidx.camera:camera-lifecycle:1.7.0")
    implementation("androidx.camera:camera-view:1.7.0")
    implementation("com.google.zxing:core:3.6.0")
    testImplementation("junit:junit:4.13.2")
    // How Kotlin calls the Rust core (`crates/fsc-phone`).
    implementation("net.java.dev.jna:jna:5.19.1@aar")
}
