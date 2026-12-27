package io.github.manofjello.custardfish

import android.app.KeyguardManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.os.Build
import android.os.Handler
import android.os.SystemClock
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import uniffi.fsc_phone.Event
import uniffi.fsc_phone.Listener
import uniffi.fsc_phone.Phone
import uniffi.fsc_phone.Voice
import uniffi.fsc_phone.sameWords

/** A question, its answer so far, and how long each part took. */
class Turn(val question: String) {
    var answer by mutableStateOf("")
    var times by mutableStateOf("")
}

/** The conversation: hears, asks the computer, and speaks the answer. */
class Talk(private val app: Context) {
    enum class State(val says: String) {
        Idle("Tap to talk"),
        Opening("Opening the microphone…"),
        Listening("Listening…"),
        Thinking("Thinking…"),
        Speaking("Speaking…"),
    }

    var state by mutableStateOf(State.Idle)
        private set
    var soFar by mutableStateOf("")
        private set
    var link by mutableStateOf("Not connected")
        private set
    var problem by mutableStateOf("")
        private set
    /** Trying to connect. */
    var reaching by mutableStateOf(false)
        private set
    private var online = true
    val says get() = if (state == State.Thinking && reaching) "Reaching your computer…" else state.says
    val turns = mutableStateListOf<Turn>()

    /** When the assistant button was held, until that's been acted on. */
    @Volatile var called: Long? = null

    /** Trial only: a recording to hear next, in place of the microphone. */
    var clip: File? = null
    var showVoices by mutableStateOf(false)
    /** The app's windows in sight. */
    var windows = 0

    private val times = LinkedHashMap<String, Long>()
    private var began = 0L
    private var asking = 0UL
    private val main = Handler(app.mainLooper)

    /** Asked before it's certain that they're done, which saves a second; the answer waits here until it is. */
    private class Early(val text: String, val id: ULong) {
        val came = ArrayList<Event>()
    }

    private var early: Early? = null

    val hearing = Hearing(app, ::heard)
    private val speaking = Speaking(app, began = ::voiceBegan, done = {
        if (state == State.Speaking) state = State.Idle
    })

    private val playing = Playing(app, began = ::voiceBegan, done = {
        if (state == State.Speaking) state = State.Idle
    })
    /** The computer's, once it's been connected. */
    var computerVoices by mutableStateOf(emptyList<Voice>())
        private set
    /** Waiting for the sound of a voice that was picked. */
    var sampling by mutableStateOf(false)
        private set

    private val phone = Phone(app.filesDir.path, Build.MODEL, object : Listener {
        override fun heard(event: Event) = app.mainExecutor.execute { linkHeard(event) }
    })

    private val codeFile = File(app.filesDir, "code")

    init {
        // Nobody else tells the connection.
        app.getSystemService(ConnectivityManager::class.java).registerDefaultNetworkCallback(object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) = changed(true)
            override fun onLost(network: Network) = changed(false)

            private fun changed(there: Boolean) {
                app.mainExecutor.execute { online = there }
                phone.networkChanged()
            }
        })
    }

    /** Out of sight and with nothing going on, a connection only costs battery. */
    fun hidden() {
        main.postDelayed({
            if (state == State.Idle) {
                phone.disconnect()
                link = "Not connected"
            } else hidden()
        }, IDLE_TOKEN, IDLE)
    }

    fun connect() {
        main.removeCallbacksAndMessages(IDLE_TOKEN)
        if (codeFile.exists()) phone.connect(codeFile.readText()) else link = "Not paired"
    }

    /** A finger is on the button: hear from now, not from when it's lifted. */
    fun press() {
        if (state != State.Idle) return
        // (A voice's sample, more of which may still be on its way.)
        stop()
        hearing.open()
    }

    /** It slid off. */
    fun unpress() {
        if (state == State.Idle) hearing.stop()
    }

    /** Listen for a question, dropping whatever goes on. */
    fun listen() {
        stop()
        connect()
        problem = ""
        soFar = ""
        times.clear()
        began = called ?: SystemClock.elapsedRealtime()
        called = null
        state = State.Opening
        hearing.listen(clip)
        clip = null
    }

    fun stop() {
        if (state != State.Idle) hearing.stop()
        playing.stop()
        speaking.stop()
        phone.stop()
        early = null
        asking = 0UL
        sampling = false
        state = State.Idle
    }

    fun ask(text: String) {
        val already = early?.takeIf { sameWords(it.text, text) }
        if (already == null) forget()
        early = null
        turns.add(Turn(text))
        soFar = ""
        state = State.Thinking
        connect()
        asking = already?.id ?: phone.ask(text, speaking.computers)
        mark("asked")
        already?.came?.forEach(::linkHeard)
    }

    /** They may be done. */
    private fun askEarly(text: String) {
        if (early?.let { sameWords(it.text, text) } == true) return
        forget()
        early = Early(text, phone.ask(text, speaking.computers))
        times.remove("early")
        mark("early")
    }

    /** They weren't. */
    private fun forget() {
        if (early == null) return
        early = null
        phone.stop()
    }

    private fun heard(h: Hearing.Heard) {
        when (h) {
            Hearing.Heard.Ready -> { state = State.Listening; mark("mic") }
            Hearing.Heard.Began -> mark("voice")
            is Hearing.Heard.SoFar -> {
                soFar = h.text
                mark("words")
                times.remove("last words")
                mark("last words")
                if (early?.let { sameWords(it.text, h.text) } == false) forget()
            }
            is Hearing.Heard.Perhaps -> askEarly(h.text)
            Hearing.Heard.Ended -> mark("ended")
            is Hearing.Heard.Said -> if (h.text.isEmpty()) {
                forget()
                state = State.Idle
                problem = "I didn't hear anything."
            } else ask(h.text)
            is Hearing.Heard.Failed -> { forget(); failed(h.why) }
        }
    }

    private fun linkHeard(e: Event) {
        val about = when (e) {
            is Event.Text -> e.id
            is Event.Sound -> e.id
            is Event.Done -> e.id
            else -> null
        }
        early?.let { if (it.id == about) return it.came.add(e).let {} }
        if (e !is Event.Text && e !is Event.Sound) Log.i(TAG, "link: $e")
        when (e) {
            Event.Connecting -> { link = "Connecting…"; reaching = true }
            is Event.Connected -> { reaching = false; link = "Connected to ${e.computer}"; computerVoices = e.voices; mark("connected") }
            is Event.Way -> link = link.substringBefore(" ·") + if (e.directly) " · directly" else " · through a relay"
            is Event.Text -> if (e.id == asking) {
                mark("answer")
                turns.last().answer += e.text
                if (speaking.computers == null) speaking.add(e.text)
            }
            is Event.Sound -> if (e.id == asking) {
                sampling = false
                playing.add(e.pcm)
            }
            is Event.Done -> if (e.id == asking) {
                mark("all of it")
                val sample = sampling
                sampling = false
                val wrong = e.error?.let { if (online) it.replaceFirstChar(Char::uppercase) else "This phone has no internet connection." }
                when {
                    wrong != null -> failed(wrong)
                    playing.any -> playing.finish()
                    sample -> problem = "Your computer couldn't use this voice."
                    // Better in the phone's voice than not at all.
                    speaking.computers != null -> { speaking.add(turns.last().answer); speaking.finish() }
                    else -> speaking.finish()
                }
            }
            // (A question that was waiting gets its own `Done`.)
            is Event.Lost -> { reaching = false; link = "Not connected" }
        }
    }

    private fun voiceBegan() {
        if (state != State.Thinking) return
        state = State.Speaking
        mark("spoken")
    }

    private fun failed(why: String) {
        state = State.Idle
        problem = why
        Log.w(TAG, why)
    }

    /** Note when `what` first happened, from the button on. */
    private fun mark(what: String) {
        if (what in times) return
        times[what] = SystemClock.elapsedRealtime() - began
        val line = times.entries.joinToString("  ") { "${it.key} ${it.value}" }
        turns.lastOrNull()?.takeIf { "asked" in times }?.times = line
        if (what == "spoken" || what == "all of it") Trial.note(app, "times (ms): $line; voice $voice; locked ${locked()}")
    }

    /** The voice that answers: one of the phone's, or the computer's by its id. */
    val voice get() = speaking.computers ?: speaking.voice

    fun voices() = speaking.voices()

    /** Use this voice of the phone's from now on, and hear it. */
    fun pick(voice: String) {
        stop()
        problem = ""
        speaking.pick(voice)
    }

    /** Use this voice of the computer's from now on, and hear it. */
    fun pick(voice: Voice) {
        stop()
        problem = ""
        speaking.pickComputers(voice.id)
        connect()
        sampling = true
        asking = phone.say(Speaking.SAMPLE, voice.id)
    }

    fun locked() = app.getSystemService(KeyguardManager::class.java).isKeyguardLocked

    companion object {
        const val TAG = "CustardFish"
        private const val IDLE = 60_000L
        private val IDLE_TOKEN = Any()
    }
}
