package io.github.manofjello.custardfish

import android.content.Context
import android.os.Handler
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import uniffi.fsc_phone.Bars
import uniffi.fsc_phone.Event
import uniffi.fsc_phone.Phone
import uniffi.fsc_phone.Quiet
import uniffi.fsc_phone.Why

/** Who hears them: this phone (`Hearing`), or the computer (`Afar`). */
interface Ears {
    /** The microphone is off, and the last words are on their way. */
    val finishing: Boolean

    /** They're about to press the button: hear from here on. `listen` or `stop` follows. */
    fun open(file: File? = null)

    /**
     * `file`: a recording to hear in place of the microphone (16 kHz, mono, 16 bits, no header).
     * `before`: what they've said already, which this goes on from.
     */
    fun listen(file: File? = null, before: String = "")

    /** That was all: off with the microphone. `Said` follows once the last words are written. */
    fun finish()

    fun stop()
}

/**
 * The computer hears them: for a phone that can't, or not well enough. Their
 * voice goes there as it's said, and is kept until it's all arrived; the
 * computer says when they're done.
 */
class Afar(
    private val context: Context,
    private val headset: Headset,
    private val bars: Bars,
    private val phone: () -> Phone,
    private val language: () -> String,
    private val ends: () -> Boolean,
    private val patient: () -> Boolean,
    private val lost: (Why) -> String,
    private val heard: (Hearing.Heard) -> Unit,
) : Ears {
    private var microphone: Microphone? = null
    // Sound came in before `listen`.
    private var ready = false
    // The number it's heard with, while it is.
    private var id: ULong? = null
    private var before = ""
    private val main = Handler(context.mainLooper)
    override var finishing by mutableStateOf(false)
        private set

    private fun all(text: String) = listOf(before, text.trim()).filter { it.isNotEmpty() }.joinToString(" ")

    override fun open(file: File?) {
        if (file != null) close() else if (microphone != null) return
        var it: Microphone? = null
        it = Microphone(file, headset, Quiet(), bars, { context.mainExecutor.execute { if (microphone === it && id != null) heard(Hearing.Heard.Ready) else ready = true } })
        ready = false
        microphone = it
    }

    override fun listen(file: File?, before: String) {
        if (id != null) stop()
        this.before = Hearing.open(before)
        open(file)
        val mine = phone().hear(language(), ends(), patient())
        id = mine
        if (ready) heard(Hearing.Heard.Ready)
        microphone?.pour({ phone().spoken(mine, it) }, { phone().over(mine) })
    }

    override fun finish() {
        if (id == null || finishing) return
        finishing = true
        close()
        main.postDelayed({ failed("Your computer took too long to hear that.") }, LAST)
    }

    override fun stop() {
        if (id != null) phone().stop()
        over()
    }

    private fun close() {
        microphone?.close()
        microphone = null
    }

    private fun over() {
        close()
        id = null
        finishing = false
        main.removeCallbacksAndMessages(null)
    }

    /** It can't be heard. */
    fun failed(why: String) {
        if (id == null) return
        stop()
        heard(Hearing.Heard.Failed(why))
    }

    /** What came over the link, if it's about this. */
    fun linkHeard(e: Event) {
        when (e) {
            is Event.Hearing -> if (e.id == id) heard(Hearing.Heard.SoFar(all(e.text)))
            is Event.Quiet -> if (e.id == id) {
                close()
                finishing = true
                heard(Hearing.Heard.Ended)
            }
            is Event.Said -> if (e.id == id) {
                over()
                heard(Hearing.Heard.Said(all(e.text)))
            }
            is Event.Done -> if (e.id == id) failed(e.lost?.let(lost) ?: "Your computer couldn't hear you: ${e.error ?: "it doesn't say why."}")
            else -> {}
        }
    }

    private companion object {
        // In milliseconds: a slow computer needs a while for a long question.
        const val LAST = 20_000L
    }
}
