package io.github.manofjello.custardfish

import android.os.SystemClock
import android.util.Log
import java.io.File

/**
 * Trial only: hear the recordings in `files/clips` one after another and write
 * what each was heard as to `files/clips.txt`, to compare with the computer's.
 */
class Compare(private val app: App) {
    private val clips = File(app.filesDir, "clips").listFiles { f -> f.extension == "pcm" }.orEmpty().sorted()
    private val out = File(app.filesDir, "clips.txt")
    private var at = 0
    private var began = 0L
    private val hearing = Hearing(app, null, null, { true }, heard = ::heard)

    fun start() {
        out.writeText("")
        hearing.languages { Log.i(Talk.TAG, "languages: $it"); File(app.filesDir, "languages.txt").writeText(it) }
        next()
    }

    private fun next() {
        val clip = clips.getOrNull(at) ?: return Unit.also { Log.i(Talk.TAG, "clips done: $at") }
        began = SystemClock.elapsedRealtime()
        hearing.listen(clip)
    }

    private fun heard(h: Hearing.Heard) {
        val text = when (h) {
            is Hearing.Heard.Said -> h.text
            is Hearing.Heard.Failed -> "FAILED ${h.why}"
            else -> return
        }
        out.appendText("${clips[at].nameWithoutExtension}\t${SystemClock.elapsedRealtime() - began}\t$text\n")
        at += 1
        android.os.Handler(app.mainLooper).postDelayed(::next, 400)
    }
}
