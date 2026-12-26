package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale

/** Text to speech with the phone's own voices, sentence by sentence as the answer arrives. */
class Speaking(context: Context, private val began: () -> Unit, private val done: () -> Unit) {
    private var ready = false
    private val waiting = ArrayList<String>()
    private val rest = StringBuilder()
    private var queued = 0
    private var complete = false
    var voice = ""
        private set

    // Called on the main thread; its listener below isn't.
    private val main = context.mainExecutor
    private val tts: TextToSpeech = TextToSpeech(context) { status -> if (status == TextToSpeech.SUCCESS) main.execute { start() } }

    private fun start() {
        tts.setAudioAttributes(
            AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
        )
        tts.language = Locale.getDefault()
        // Only voices that need no server: `it.isNetworkConnectionRequired`.
        val here = tts.voices.orEmpty().filter {
            it.locale == Locale.getDefault() && !it.isNetworkConnectionRequired && TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features
        }
        if (tts.voice == null || tts.voice !in here) here.maxByOrNull { it.quality }?.let { tts.voice = it }
        voice = tts.voice?.name.orEmpty()
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String) = main.execute(began)
            override fun onDone(id: String) = main.execute(::one)

            @Deprecated("", ReplaceWith(""))
            override fun onError(id: String) = main.execute(::one)
        })
        ready = true
        waiting.forEach(::queue)
        waiting.clear()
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
        tts.speak(sentence, TextToSpeech.QUEUE_ADD, null, "$queued")
    }

    private companion object {
        val SENTENCE = Regex("""[.!?…:][)"'”’]?\s|[。！？]|\n""")
    }
}
