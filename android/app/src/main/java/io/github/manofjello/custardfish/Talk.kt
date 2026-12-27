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

    private val times = LinkedHashMap<String, Long>()
    private var began = 0L
    private var asking = 0UL
    private val main = Handler(app.mainLooper)

    val hearing = Hearing(app, ::heard)
    private val speaking = Speaking(app, began = ::voiceBegan, done = {
        if (state == State.Speaking) state = State.Idle
    })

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
        samples.stop()
        hearing.open()
    }

    /** It slid off. */
    fun unpress() {
        if (state == State.Idle) hearing.stop()
    }

    /** Listen for a question, dropping whatever goes on. */
    fun listen() {
        speaking.stop()
        samples.stop()
        phone.stop()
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
        hearing.stop()
        samples.stop()
        speaking.stop()
        phone.stop()
        asking = 0UL
        state = State.Idle
    }

    fun ask(text: String) {
        turns.add(Turn(text))
        soFar = ""
        state = State.Thinking
        connect()
        asking = phone.ask(text)
        mark("asked")
    }

    private fun heard(h: Hearing.Heard) {
        when (h) {
            Hearing.Heard.Ready -> { state = State.Listening; mark("mic") }
            Hearing.Heard.Began -> mark("voice")
            is Hearing.Heard.SoFar -> { soFar = h.text; mark("words") }
            Hearing.Heard.Ended -> mark("ended")
            is Hearing.Heard.Said -> if (h.text.isEmpty()) {
                state = State.Idle
                problem = "I didn't hear anything."
            } else ask(h.text)
            is Hearing.Heard.Failed -> failed(h.why)
        }
    }

    private fun linkHeard(e: Event) {
        Log.i(TAG, "link: ${if (e is Event.Text) "text" else e}")
        when (e) {
            Event.Connecting -> { link = "Connecting…"; reaching = true }
            is Event.Connected -> { reaching = false; link = "Connected to ${e.computer}"; mark("connected") }
            is Event.Way -> link = link.substringBefore(" ·") + if (e.directly) " · directly" else " · through a relay"
            is Event.Text -> if (e.id == asking) {
                mark("answer")
                turns.last().answer += e.text
                speaking.add(e.text)
            }
            is Event.Done -> if (e.id == asking) {
                mark("all of it")
                e.error?.let { failed(if (online) it.replaceFirstChar(Char::uppercase) else "This phone has no internet connection.") } ?: speaking.finish()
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
        if (what == "spoken" || what == "all of it") Log.i(TAG, "times (ms): $line; voice ${speaking.voice}; locked ${locked()}")
    }

    val voice get() = speaking.voice

    fun voices() = speaking.voices()

    fun pick(voice: String) {
        stop()
        samples.stop()
        speaking.pick(voice)
    }

    /** Trial only: how the computer's voices sound here (`files/voices`). */
    val samples = Samples(app)
    val computerVoices = File(app.filesDir, "voices").listFiles().orEmpty().sorted()

    fun sample(file: File) {
        stop()
        samples.play(file)
    }

    fun locked() = app.getSystemService(KeyguardManager::class.java).isKeyguardLocked

    companion object {
        const val TAG = "CustardFish"
        private const val IDLE = 60_000L
        private val IDLE_TOKEN = Any()
    }
}
