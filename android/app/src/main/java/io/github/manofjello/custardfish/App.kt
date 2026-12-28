package io.github.manofjello.custardfish

import android.app.Application
import android.content.Context

class App : Application() {
    lateinit var talk: Talk
    lateinit var looks: Looks

    override fun onCreate() {
        super.onCreate()
        System.loadLibrary("fsc_phone")
        Native.init(this)
        Texts.look()
        talk = Talk(this)
        looks = Looks(this)
    }
}

/** What the Rust core needs besides what `uniffi` makes. */
object Native {
    @JvmStatic
    external fun init(context: Context)
}
