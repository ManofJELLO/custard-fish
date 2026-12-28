package io.github.manofjello.custardfish

import android.content.Context
import android.content.Intent
import android.media.AudioFormat
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognitionSupport
import android.speech.RecognitionSupportCallback
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.util.Locale
import uniffi.fsc_phone.Bars
import uniffi.fsc_phone.Quiet
import uniffi.fsc_phone.mayBeAll
import uniffi.fsc_phone.waitForMore

/**
 * Speech to text on the phone itself: never the kind that asks a server.
 * `ends`: going quiet is the end of a question; else only `finish` is.
 * `patient`: they may take a while to begin.
 */
class Hearing(
    private val context: Context,
    private val headset: Headset?,
    private val bars: Bars?,
    private val ends: () -> Boolean,
    private val patient: () -> Boolean = { false },
    private val heard: (Heard) -> Unit,
) : Ears {
    sealed interface Heard {
        data object Ready : Heard
        data object Began : Heard
        data class SoFar(val text: String) : Heard
        /** This may be all of it: `Said` follows if so, `SoFar` if not. */
        data class Perhaps(val text: String) : Heard
        /** They've stopped talking; the text follows. */
        data object Ended : Heard
        data class Said(val text: String) : Heard
        data class Failed(val why: String) : Heard
    }

    // Kept: one made anew for each question is still "busy" with the last.
    private var recognizer: SpeechRecognizer? = null
    private var listening = false
    private var spoke = false
    private var microphone: Microphone? = null
    // Sound came in before `listen`.
    private var ready = false
    private val main = Handler(context.mainLooper)
    private var quiet = Quiet()
    // When there were new words last.
    private var worded = 0L
    private val looking = Handler(context.mainLooper)
    override var finishing by mutableStateOf(false)
        private set
    // How often in a row the recognizer was started again for nothing.
    private var again = 0
    // How often it failed before it had heard a word.
    private var failed = 0
    // Android is being asked what it can hear. It ends whatever else it does for that.
    private var asking: SpeechRecognizer? = null
    private val checks = Handler(context.mainLooper)
    // What has to happen, whatever else does.
    private val rest = Handler(context.mainLooper)
    private val pieces = ArrayList<String>()
    private var piece = ""

    private fun all() = (pieces + piece).filter { it.isNotBlank() }.joinToString(" ") { it.trim() }

    private fun make(): SpeechRecognizer {
        val r = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        r.setRecognitionListener(object : RecognitionListener {
            // Android may still call back after `stop`.
            private fun say(h: Heard) {
                if (!listening) return
                if (h is Heard.Said || h is Heard.Failed) {
                    listening = false
                    finishing = false
                    close()
                    main.removeCallbacksAndMessages(null)
                }
                heard(h)
            }

            /** A sound: they may be going on, or it was only an "mmm" or a chair. */
            private fun sounds() {
                if (!spoke || finishing || SystemClock.elapsedRealtime() - worded > LONGEST) return
                endIn(maxOf(SOUND, waitForMore(all(), language()).toLong()))
            }

            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {
                sounds()
                say(Heard.Began)
            }

            override fun onEndOfSpeech() = say(Heard.Ended)
            override fun onPartialResults(results: Bundle?) {
                val more = words(results) ?: return
                if (more == piece) return
                // They've gone on: a pause it was, not the end.
                if (!finishing) main.removeCallbacksAndMessages(null)
                spoke = true
                piece = more
                say(Heard.SoFar(all()))
                worded = SystemClock.elapsedRealtime()
                again = 0
            }

            // What came before a pause. It's the end if nothing follows
            // soon: later when the words say more is coming ("what was the").
            override fun onSegmentResults(results: Bundle) {
                if (!listening) return
                piece = words(results) ?: piece
                if (piece.isBlank()) return
                spoke = true
                val wait = if (finishing) 200 else waitForMore(piece, language()).toLong()
                // Its question mark was a guess, if more comes.
                pieces.add(if (wait > 1000) open(piece) else piece)
                piece = ""
                say(Heard.SoFar(all()))
                endIn(wait)
                perhaps()
            }

            override fun onEndOfSegmentedSession() {
                if (!goOn()) say(Heard.Said(all()))
            }

            // Empty at times, though words were heard.
            override fun onResults(results: Bundle?) {
                piece = words(results) ?: piece
                if (!goOn()) say(Heard.Said(all()))
            }

            override fun onError(error: Int) = when {
                goOn() || retry(error) -> {}
                error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> say(Heard.Said(all()))
                else -> say(Heard.Failed(tr("This phone's speech recognition failed ({why}).", "why" to "$error")))
            }

            override fun onRmsChanged(rms: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEvent(type: Int, params: Bundle?) {}
        })
        return r
    }

    /** That's all of it, unless something comes first. */
    private fun endIn(wait: Long) {
        main.removeCallbacksAndMessages(null)
        if (finishing || ends()) main.postDelayed(::enough, wait)
    }

    /**
     * Android gives up after some 10 s of quiet. Where only `finish` ends a
     * question, or they haven't begun one, they may be thinking: hear on, with
     * the microphone as it is.
     */
    private fun goOn(): Boolean {
        val open = microphone
        if (!listening || finishing || open == null || !(if (spoke) !ends() else patient())) return false
        if (SystemClock.elapsedRealtime() - worded > THINKING || again > 9) return false
        again += 1
        if (piece.isNotBlank()) pieces.add(piece)
        piece = ""
        // (At once, it's still "busy".)
        main.postDelayed({ if (listening && !finishing && microphone === open) start(open) }, 100)
        return true
    }

    /** Its service was busy or went away: once more, with all that was said. */
    private fun retry(error: Int): Boolean {
        val open = microphone
        if (error != SpeechRecognizer.ERROR_SERVER_DISCONNECTED && error != SpeechRecognizer.ERROR_RECOGNIZER_BUSY) return false
        if (!listening || spoke || open == null || failed >= 3) return false
        failed += 1
        // (This one won't hear anything any more.)
        recognizer?.destroy()
        recognizer = null
        main.postDelayed({ if (listening && microphone === open) start(open, anew = true) }, 200L * failed)
        return true
    }

    private fun start(from: Microphone, anew: Boolean = false) {
        // (`knows` starts it when it's done. Nothing is lost: the microphone is on.)
        if (asking != null) return
        val r = recognizer ?: make().also { recognizer = it }
        r.startListening(
            intent().putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, from.pour(anew))
                .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, Microphone.RATE)
                .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1),
        )
    }

    /** See whether they've stopped: Android says so only most of a second later. */
    private fun look() {
        if (!listening) return
        val since = SystemClock.elapsedRealtime() - worded
        // (The last word is written a little after it's said.)
        if (spoke && (since > SETTLED && quiet.lasted() > STOPPED.toULong() || since > NOISY)) perhaps()
        // Whatever Android makes of the noise around them: no words, no more to wait for.
        if (spoke && !finishing && ends() && since > SILENT && since > SILENT + waitForMore(all(), language()).toLong()) return enough()
        looking.postDelayed(::look, 50)
    }

    private fun perhaps() {
        val said = all()
        if (listening && !finishing && ends() && mayBeAll(said, language())) heard(Heard.Perhaps(said))
    }

    /** Nothing more came. */
    private fun enough() {
        if (!listening) return
        val said = all()
        stop()
        heard(Heard.Said(said))
    }

    override fun open(file: File?) {
        if (file != null) close() else if (microphone != null) return
        var it: Microphone? = null
        quiet = Quiet()
        it = Microphone(file, headset, quiet, bars, { context.mainExecutor.execute { if (microphone === it && listening) heard(Heard.Ready) else ready = true } })
        ready = false
        microphone = it
    }

    private fun close() {
        microphone?.close()
        microphone = null
    }

    override fun finish() {
        if (!listening) return
        finishing = true
        close()
        main.removeCallbacksAndMessages(null)
        main.postDelayed(::enough, LAST)
    }

    override fun listen(file: File?, before: String) {
        if (!SpeechRecognizer.isOnDeviceRecognitionAvailable(context)) {
            heard(Heard.Failed(tr("This phone can't hear your language by itself, so your computer does.")))
            return
        }
        if (listening) stop()
        listening = true
        finishing = false
        spoke = false
        main.postDelayed(::enough, if (patient()) PATIENT else NOBODY)
        pieces.clear()
        if (before.isNotEmpty()) pieces.add(open(before))
        piece = ""
        worded = SystemClock.elapsedRealtime()
        again = 0
        failed = 0
        open(file)
        looking.removeCallbacksAndMessages(null)
        look()
        if (ready) heard(Heard.Ready)
        start(microphone!!)
    }

    override fun stop() {
        close()
        if (listening) recognizer?.cancel()
        listening = false
        finishing = false
        main.removeCallbacksAndMessages(null)
    }

    /** Whether this phone hears their language by itself: it does, it would with a download, or it can't. */
    enum class Knows { Yes, Fetchable, No }

    /** If it can't say, it's tried. Never while it hears, or is about to (`soon`): that would end it. */
    fun knows(soon: Boolean, told: (Knows) -> Unit) {
        checks.removeCallbacksAndMessages(null)
        if (named?.let(::languageOf) != languageOf(Texts.tag)) named = null
        // (Before Android 13 it can't be asked, nor hear with our microphone.)
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU || !SpeechRecognizer.isOnDeviceRecognitionAvailable(context)) return told(Knows.No)
        if (soon || listening || microphone != null || asking != null) {
            checks.postDelayed({ knows(false, told) }, 1000)
            return
        }
        val r = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        asking = r
        // (It doesn't always answer.)
        var over = false
        val done = {
            if (!over) {
                over = true
                r.destroy()
                // (Android takes a moment to be done with it.)
                rest.postDelayed({
                    asking = null
                    microphone?.let { if (listening) start(it) }
                }, 200)
            }
        }
        rest.postDelayed(done, 1000)
        r.checkRecognitionSupport(intent(), context.mainExecutor, object : RecognitionSupportCallback {
            override fun onSupportResult(s: RecognitionSupport) {
                val has = like(s.installedOnDeviceLanguages)
                val may = like(s.supportedOnDeviceLanguages) ?: like(s.pendingOnDeviceLanguages)
                named = has ?: may
                told(if (has != null) Knows.Yes else if (may != null) Knows.Fetchable else Knows.No)
                done()
            }

            override fun onError(error: Int) {
                told(Knows.Yes)
                done()
            }
        })
    }

    /** Have Android download it. (It may ask them first.) */
    fun fetch() {
        val r = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        r.triggerModelDownload(intent())
        rest.postDelayed({ letGo(r) }, 60_000)
    }

    /** Not while it hears: that could end it, too. */
    private fun letGo(r: SpeechRecognizer) {
        if (listening) rest.postDelayed({ letGo(r) }, 1000) else r.destroy()
    }

    /** Their language as the recognizer calls it: of their country, if it has that. */
    private var named: String? = null

    private fun like(names: List<String>): String? {
        val same = names.filter { languageOf(it) == languageOf(Texts.tag) }
        return same.find { Locale.forLanguageTag(it).country == Texts.locale.country } ?: same.firstOrNull()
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
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE, named ?: language())
        // Piece by piece, and on until it's stopped: when they're done is for
        // `onSegmentResults` to say.
        .putExtra(RecognizerIntent.EXTRA_SEGMENTED_SESSION, RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS)
        .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 30_000)
        .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        .putExtra(RecognizerIntent.EXTRA_ENABLE_FORMATTING, RecognizerIntent.FORMATTING_OPTIMIZE_LATENCY)

    private fun language() = Texts.tag

    private fun words(results: Bundle?) =
        results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.takeIf { it.isNotBlank() }

    companion object {
        /** As it is when more follows. */
        fun open(said: String) = said.trim().trimEnd('?', '!', '.', '。', '？')

        // In milliseconds.
        private const val NOBODY = 8_000L
        private const val PATIENT = 30_000L
        // From a sound to the word it may be the start of.
        private const val SOUND = 1_500L
        private const val SILENT = 3_000L
        private const val LONGEST = 5_000L
        private const val LAST = 1_200L
        private const val THINKING = 60_000L
        private const val SETTLED = 150L
        private const val STOPPED = 350L
        // It's never quiet: go by the words alone.
        private const val NOISY = 700L
    }
}
