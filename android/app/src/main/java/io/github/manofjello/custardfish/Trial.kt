package io.github.manofjello.custardfish

import android.content.Context
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** For trying it out: silent when asked from `adb`, and times that outlive Android's own log. */
object Trial {
    /** Goes through it all, and makes no sound. */
    @Volatile var quiet = false

    /** Shows what an unlocked phone does. (It still allows nothing.) */
    @Volatile var unlocked = false

    /** Times only, never what was said. */
    fun note(app: Context, what: String) {
        Log.i(Talk.TAG, what)
        if (!BuildConfig.TRIAL) return
        val file = File(app.filesDir, "times.txt")
        runCatching {
            if (file.length() > 200_000) file.delete()
            file.appendText("${SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.ROOT).format(Date())} $what\n")
        }
    }
}
