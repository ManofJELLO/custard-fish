import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

// The project's version, one for the computer's end and the phone's.
val numbers = rootDir.resolve("../Cargo.toml").readLines().firstNotNullOf { Regex("^version = \"(\\d+)\\.(\\d+)\\.(\\d+)\"").find(it) }
val (major, minor, patch) = numbers.destructured.toList().map(String::toInt)

// Who signs what's released: a file outside the repository, with storeFile,
// storePassword, keyAlias and keyPassword. Without it a release isn't signed.
val signer = System.getenv("CUSTARD_FISH_SIGNING")?.let { file -> Properties().apply { File(file).inputStream().use(::load) } }
val beside = hasProperty("beside")

android {
    namespace = "io.github.manofjello.custardfish"
    compileSdk { version = release(37) }
    ndkVersion = "30.0.16248370"
    signingConfigs {
        signer?.let {
            create("ours") {
                storeFile = File(it.getProperty("storeFile"))
                storePassword = it.getProperty("storePassword")
                keyAlias = it.getProperty("keyAlias")
                keyPassword = it.getProperty("keyPassword")
            }
        }
    }
    // `-Pbeside`: another app beside the one on the phone, with pairing and
    // settings of its own, for tests; the released one has no `.Trial` else.
    buildTypes {
        debug {
            buildConfigField("boolean", "TRIAL", "true")
            if (beside) applicationIdSuffix = ".beside"
        }
        release {
            buildConfigField("boolean", "TRIAL", "$beside")
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "keep.pro")
            signingConfig = signingConfigs.findByName("ours")
            if (beside) {
                applicationIdSuffix = ".beside"
                signingConfig = signingConfigs.getByName("debug")
            }
        }
    }
    if (beside) sourceSets["release"].manifest.srcFile("src/debug/AndroidManifest.xml")

    defaultConfig {
        applicationId = "io.github.manofjello.custardfish"
        // The on-device recognizer came with Android 12.
        minSdk = 31
        targetSdk = 36
        versionCode = major * 1_000_000 + minor * 1_000 + patch
        versionName = "$major.$minor.$patch"
        ndk { abiFilters += "arm64-v8a" }
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    // The popup's font, and everybody's licences (`licences.py`).
    sourceSets["main"].assets.srcDirs("../../crates/fsc-app/fonts", "src/main/licences")
    // cargo-ndk brings every library cargo made; ours has them in it.
    packaging { jniLibs.excludes += "**/libiroh*.so" }
    // (What Google can read of the libraries used, encrypted: not for others to check.)
    dependenciesInfo {
        includeInApk = false
        includeInBundle = false
    }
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
