package io.github.manofjello.custardfish

import android.content.Context
import android.content.Intent
import android.media.AudioFormat
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognitionSupport
import android.speech.RecognitionSupportCallback
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import java.io.File
import java.util.Locale
import kotlin.concurrent.thread

/** Speech to text on the phone itself: never the kind that asks a server. */
class Hearing(private val context: Context, private val heard: (Heard) -> Unit) {
    sealed interface Heard {
        data object Ready : Heard
        data object Began : Heard
        data class SoFar(val text: String) : Heard
        /** They've stopped talking; the text follows. */
        data object Ended : Heard
        data class Said(val text: String) : Heard
        data class Failed(val why: String) : Heard
    }

    // Kept: one made anew for each question is still "busy" with the last.
    private var recognizer: SpeechRecognizer? = null
    private var listening = false
    private val pieces = ArrayList<String>()
    private var piece = ""

    private fun all() = (pieces + piece).filter { it.isNotBlank() }.joinToString(" ") { it.trim() }

    private fun make(): SpeechRecognizer {
        val r = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        r.setRecognitionListener(object : RecognitionListener {
            // Android may still call back after `stop`.
            private fun say(h: Heard) {
                if (!listening) return
                if (h is Heard.Said || h is Heard.Failed) listening = false
                heard(h)
            }

            override fun onReadyForSpeech(params: Bundle?) = say(Heard.Ready)
            override fun onBeginningOfSpeech() = say(Heard.Began)
            override fun onEndOfSpeech() = say(Heard.Ended)
            override fun onPartialResults(results: Bundle?) {
                piece = words(results) ?: return
                say(Heard.SoFar(all()))
            }

            // What came before a pause: more may follow.
            override fun onSegmentResults(results: Bundle) {
                piece = words(results) ?: piece
                pieces.add(piece)
                piece = ""
                say(Heard.SoFar(all()))
            }

            override fun onEndOfSegmentedSession() = say(Heard.Said(all()))

            // Empty at times, though words were heard.
            override fun onResults(results: Bundle?) {
                piece = words(results) ?: piece
                say(Heard.Said(all()))
            }

            override fun onError(error: Int) = when (error) {
                SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> say(Heard.Said(all()))
                else -> say(Heard.Failed("speech recognition failed ($error)"))
            }

            override fun onRmsChanged(rms: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEvent(type: Int, params: Bundle?) {}
        })
        return r
    }

    /** `file`: a recording to hear in place of the microphone (16 kHz, mono, 16 bits, no header). */
    fun listen(file: File? = null) {
        if (!SpeechRecognizer.isOnDeviceRecognitionAvailable(context)) {
            heard(Heard.Failed("this phone has no speech recognition of its own"))
            return
        }
        stop()
        val r = recognizer ?: make().also { recognizer = it }
        listening = true
        pieces.clear()
        piece = ""
        val intent = intent()
        if (file != null) {
            intent.putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, played(file))
                .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, 16000)
                .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
        }
        r.startListening(intent)
    }

    fun stop() {
        if (listening) recognizer?.cancel()
        listening = false
    }

    /** The recording as a microphone would give it: no faster than it's said. */
    private fun played(file: File): ParcelFileDescriptor {
        val (from, to) = ParcelFileDescriptor.createPipe()
        thread {
            // It closes its end once it has heard enough.
            runCatching {
                ParcelFileDescriptor.AutoCloseOutputStream(to).use { out ->
                    file.readBytes().asSequence().chunked(3200).forEach {
                        out.write(it.toByteArray())
                        Thread.sleep(100)
                    }
                }
            }
        }
        return from
    }

    /** Which languages it can do, and which it has. */
    fun languages(told: (String) -> Unit) {
        val r = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        r.checkRecognitionSupport(intent(), context.mainExecutor, object : RecognitionSupportCallback {
            override fun onSupportResult(s: RecognitionSupport) {
                told("installed ${s.installedOnDeviceLanguages}\npending ${s.pendingOnDeviceLanguages}\nsupported ${s.supportedOnDeviceLanguages}\nonline ${s.onlineLanguages}")
                r.destroy()
            }

            override fun onError(error: Int) {
                told("can't say which languages ($error)")
                r.destroy()
            }
        })
    }

    private fun intent() = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
        .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        .putExtra(RecognizerIntent.EXTRA_ENABLE_FORMATTING, RecognizerIntent.FORMATTING_OPTIMIZE_LATENCY)

    private fun words(results: Bundle?) =
        results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.takeIf { it.isNotBlank() }
}
