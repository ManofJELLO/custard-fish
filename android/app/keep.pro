# What the released app keeps by name: all that the Rust core calls, or that JNA
# finds by its name.
-keep class com.sun.jna.** { *; }
-keep class * implements com.sun.jna.** { *; }
-keep class uniffi.** { *; }
-keep class io.github.manofjello.custardfish.Native { *; }
-dontwarn java.awt.**
# It's open source: a crash is to be readable.
-dontobfuscate
