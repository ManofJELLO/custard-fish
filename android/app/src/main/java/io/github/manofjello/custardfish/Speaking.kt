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
import uniffi.fsc_phone.Bars
import uniffi.fsc_phone.Sentences
import uniffi.fsc_phone.sample

/** Text to speech with the phone's own voices, sentence by sentence as the answer arrives. */
class Speaking(context: Context, private val bars: Bars, private val began: () -> Unit, private val lull: (Boolean) -> Unit, private val done: () -> Unit) {
    private var ready = false
    /** The sentences that aren't said yet, by number. */
    private val waiting = LinkedHashMap<String, String>()
    private var answer = Sentences(Texts.tag)
    private var number = 0
    private var paused = false
    private var complete = false
    var voice by mutableStateOf("")
        private set
    /** This phone has no voice for their language. */
    var voiceless by mutableStateOf(false)
        private set
    private val kept = context.getSharedPreferences("app", Context.MODE_PRIVATE)
    /** What's picked is picked for the language. (English came first.) */
    private fun key(what: String) = Texts.locale.language.let { if (it == "en") what else "$what $it" }
    /** The computer's voice that answers in place of this one, by its id. */
    var computers by mutableStateOf(kept.getString(key("computer voice"), null))
        private set

    // Called on the main thread; its listener below isn't.
    private val main = context.mainExecutor
    private val tts: TextToSpeech = TextToSpeech(context) { status -> if (status == TextToSpeech.SUCCESS) main.execute { start() } }

    private fun start() {
        tts.setAudioAttributes(
            AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
        )
        voices()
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

    private fun voices() {
        tts.language = Texts.locale
        val here = here()
        val picked = here.find { it.name == kept.getString(key("voice"), null) }
        if (picked != null) tts.voice = picked
        else if (tts.voice == null || tts.voice !in here) here.maxByOrNull { it.quality }?.let { tts.voice = it }
        voiceless = here.isEmpty()
        voice = if (voiceless) "" else tts.voice?.name.orEmpty()
        voices = here.map { it.name }.filterNot { it.endsWith("-language") }.sorted()
    }

    /** They speak another language now, or may have added a voice. */
    fun look() {
        computers = kept.getString(key("computer voice"), null)
        if (ready) voices()
    }

    /** The voices on this phone for its language that need no server. */
    var voices by mutableStateOf(listOf<String>())
        private set

    /** (Of their country, if there are any.) */
    private fun here(): List<android.speech.tts.Voice> {
        val all = tts.voices.orEmpty().filter {
            languageOf(it.locale.toLanguageTag()) == languageOf(Texts.tag) && !it.isNetworkConnectionRequired && TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features
        }
        return all.filter { it.locale.country == Texts.locale.country }.ifEmpty { all }
    }

    /** The sample that's being said, by its number: each has its own, as the end of one may be told late. */
    private var sampled: String? = null

    /** Use this one from now on, and hear it: whether that began. */
    fun pick(name: String): Boolean {
        val v = here().find { it.name == name } ?: return false
        stop()
        tts.voice = v
        voice = name
        computers = null
        kept.edit().putString(key("voice"), name).remove(key("computer voice")).apply()
        number += 1
        val how = if (Trial.quiet) Bundle().apply { putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, 0f) } else null
        val begun = tts.speak(sample(Texts.tag), TextToSpeech.QUEUE_FLUSH, how, "$number") == TextToSpeech.SUCCESS
        sampled = if (begun) "$number" else null
        return begun
    }

    /** The computer is to answer with this one of its voices. */
    fun pickComputers(id: String) {
        stop()
        computers = id
        kept.edit().putString(key("computer voice"), id).apply()
    }

    /** Back to the phone's own voice. */
    fun phones() {
        computers = null
        kept.edit().remove(key("computer voice")).apply()
    }

    private fun one(id: String) {
        if (id == sampled) {
            sampled = null
            return done()
        }
        // (One that was cut short by a pause is said again.)
        if (paused || waiting.remove(id) == null) return
        if (waiting.isEmpty()) if (complete) done() else later.postDelayed(silence, LULL)
    }

    private val later = Handler(Looper.getMainLooper())
    private val silence = Runnable { if (waiting.isEmpty() && !complete && !paused) lull(true) }

    /** More of the answer: whole sentences are spoken at once. */
    fun add(text: String) {
        answer.push(text).forEach(::say)
    }

    /** Something besides the answer, at once. */
    fun ask(question: String) {
        answer.flush()?.let(::say)
        say(question)
    }

    /** That was all of it. */
    fun finish() {
        val last = answer.flush()
        complete = true
        if (last != null) say(last) else if (waiting.isEmpty()) done()
    }

    fun stop() {
        later.removeCallbacks(silence)
        answer = Sentences(Texts.tag)
        waiting.clear()
        sampled = null
        complete = false
        paused = false
        tts.stop()
        // (Android fetches one when it's first asked for, and doesn't say when it's there.)
        if (voiceless && ready) voices()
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
    }
}
