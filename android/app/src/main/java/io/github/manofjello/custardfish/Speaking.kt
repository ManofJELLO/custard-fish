package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.Locale
import uniffi.fsc_phone.Bars

/** Text to speech with the phone's own voices, sentence by sentence as the answer arrives. */
class Speaking(context: Context, private val bars: Bars, private val began: () -> Unit, private val lull: (Boolean) -> Unit, private val done: () -> Unit) {
    private var ready = false
    /** The sentences that aren't said yet, by number. */
    private val waiting = LinkedHashMap<String, String>()
    private val rest = StringBuilder()
    private var number = 0
    private var paused = false
    private var complete = false
    var voice by mutableStateOf("")
        private set
    private val kept = context.getSharedPreferences("app", Context.MODE_PRIVATE)
    /** The computer's voice that answers in place of this one, by its id. */
    var computers by mutableStateOf(kept.getString("computer voice", null))
        private set

    // Called on the main thread; its listener below isn't.
    private val main = context.mainExecutor
    private val tts: TextToSpeech = TextToSpeech(context) { status -> if (status == TextToSpeech.SUCCESS) main.execute { start() } }

    private fun start() {
        tts.setAudioAttributes(
            AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
        )
        tts.language = Locale.getDefault()
        val here = here()
        val picked = here.find { it.name == kept.getString("voice", null) }
        if (picked != null) tts.voice = picked
        else if (tts.voice == null || tts.voice !in here) here.maxByOrNull { it.quality }?.let { tts.voice = it }
        voice = tts.voice?.name.orEmpty()
        // (Not known until now, a moment after the app has started.)
        voices = here.map { it.name }.filterNot { it.endsWith("-language") }.sorted()
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String) {
                bars.begins(id)
                main.execute(began)
            }

            // It's made well before it's heard.
            override fun onBeginSynthesis(id: String, rate: Int, format: Int, channels: Int) {
                this.rate = if (format == AudioFormat.ENCODING_PCM_16BIT && channels == 1) rate else 0
            }

            override fun onAudioAvailable(id: String, audio: ByteArray) {
                if (rate > 0) bars.say(id, audio, rate.toUInt())
            }

            @Volatile private var rate = 0

            override fun onDone(id: String) = main.execute { one(id) }

            @Deprecated("", ReplaceWith(""))
            override fun onError(id: String) = main.execute { one(id) }
        })
        ready = true
        if (!paused) waiting.forEach(::queue)
    }

    /** The voices on this phone for its language that need no server. */
    var voices by mutableStateOf(listOf<String>())
        private set

    private fun here() = tts.voices.orEmpty().filter {
        it.locale == Locale.getDefault() && !it.isNetworkConnectionRequired && TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features
    }

    /** Use this one from now on, and hear it. */
    fun pick(name: String) {
        val v = here().find { it.name == name } ?: return
        stop()
        tts.voice = v
        voice = name
        computers = null
        kept.edit().putString("voice", name).remove("computer voice").apply()
        tts.speak(SAMPLE, TextToSpeech.QUEUE_FLUSH, null, "sample")
    }

    /** The computer is to answer with this one of its voices. */
    fun pickComputers(id: String) {
        stop()
        computers = id
        kept.edit().putString("computer voice", id).apply()
    }

    /** Back to the phone's own voice. */
    fun phones() {
        computers = null
        kept.edit().remove("computer voice").apply()
    }

    private fun one(id: String) {
        // (One that was cut short by a pause is said again.)
        if (paused || waiting.remove(id) == null) return
        if (waiting.isEmpty()) if (complete) done() else later.postDelayed(silence, LULL)
    }

    private val later = Handler(Looper.getMainLooper())
    private val silence = Runnable { if (waiting.isEmpty() && !complete && !paused) lull(true) }

    /** More of the answer: whole sentences are spoken at once. */
    fun add(text: String) {
        rest.append(text)
        while (true) {
            val end = SENTENCE.find(rest)?.range?.last ?: return
            say(rest.substring(0, end + 1))
            rest.delete(0, end + 1)
        }
    }

    /** That was all of it. */
    fun finish() {
        val last = rest.toString()
        rest.clear()
        complete = true
        if (last.isNotBlank()) say(last) else if (waiting.isEmpty()) done()
    }

    fun stop() {
        later.removeCallbacks(silence)
        rest.clear()
        waiting.clear()
        complete = false
        paused = false
        tts.stop()
    }

    /** Hold it, or go on: Android can't pause, so from the start of the sentence it was at. */
    fun pause(hold: Boolean) {
        if (hold == paused) return
        paused = hold
        if (hold) tts.stop() else if (ready) waiting.forEach(::queue)
    }

    private fun say(sentence: String) {
        number += 1
        later.removeCallbacks(silence)
        lull(false)
        waiting["$number"] = sentence.trim()
        if (ready && !paused) queue("$number", sentence.trim())
    }

    private fun queue(id: String, sentence: String) {
        val how = if (Trial.quiet) Bundle().apply { putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, 0f) } else null
        tts.speak(sentence, TextToSpeech.QUEUE_ADD, how, id)
    }

    companion object {
        /** So long without another word (ms), and they're at work rather than between two sentences. */
        const val LULL = 600L
        const val SAMPLE = "The cause of World War One was complicated. Alliances, rivalry and nationalism had built up for years, and one shot in Sarajevo set it off."
        val SENTENCE = Regex("""[.!?…:][)"'”’]?\s|[。！？]|\n""")
    }
}
