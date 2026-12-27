package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioAttributes
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.Locale

/** Text to speech with the phone's own voices, sentence by sentence as the answer arrives. */
class Speaking(context: Context, private val began: () -> Unit, private val done: () -> Unit) {
    private var ready = false
    private val waiting = ArrayList<String>()
    private val rest = StringBuilder()
    private var queued = 0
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
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String) = main.execute(began)
            override fun onDone(id: String) = main.execute { if (id != "sample") one() }

            @Deprecated("", ReplaceWith(""))
            override fun onError(id: String) = main.execute(::one)
        })
        ready = true
        waiting.forEach(::queue)
        waiting.clear()
    }

    /** The voices on this phone for its language that need no server. */
    fun voices() = here().map { it.name }.filterNot { it.endsWith("-language") }.sorted()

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

    private fun one() {
        queued -= 1
        if (queued == 0 && complete) done()
    }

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
        if (last.isNotBlank()) say(last) else if (queued == 0) done()
    }

    fun stop() {
        rest.clear()
        waiting.clear()
        queued = 0
        complete = false
        tts.stop()
    }

    private fun say(sentence: String) {
        queued += 1
        if (ready) queue(sentence.trim()) else waiting.add(sentence.trim())
    }

    private fun queue(sentence: String) {
        val how = if (Trial.quiet) Bundle().apply { putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, 0f) } else null
        tts.speak(sentence, TextToSpeech.QUEUE_ADD, how, "$queued")
    }

    companion object {
        const val SAMPLE = "The cause of World War One was complicated. Alliances, rivalry and nationalism had built up for years, and one shot in Sarajevo set it off."
        val SENTENCE = Regex("""[.!?…:][)"'”’]?\s|[。！？]|\n""")
    }
}
