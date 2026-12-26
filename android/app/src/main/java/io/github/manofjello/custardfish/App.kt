package io.github.manofjello.custardfish

import android.app.Application
import android.content.Context

class App : Application() {
    lateinit var talk: Talk

    override fun onCreate() {
        super.onCreate()
        System.loadLibrary("fsc_phone")
        Native.init(this)
        talk = Talk(this)
    }
}

/** What the Rust core needs besides what `uniffi` makes. */
object Native {
    @JvmStatic
    external fun init(context: Context)
}
