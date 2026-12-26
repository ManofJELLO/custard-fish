package io.github.manofjello.custardfish

import android.app.KeyguardManager
import android.content.Context
import android.os.Build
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
    val turns = mutableStateListOf<Turn>()

    /** When the assistant button was held, until that's been acted on. */
    @Volatile var called: Long? = null

    /** Trial only: a recording to hear next, in place of the microphone. */
    var clip: File? = null

    private val times = LinkedHashMap<String, Long>()
    private var began = 0L
    private var asking = 0L

    val hearing = Hearing(app, ::heard)
    private val speaking = Speaking(app, began = ::voiceBegan, done = {
        if (state == State.Speaking) state = State.Idle
    })

    private val phone = Phone(app.filesDir.path, Build.MODEL, object : Listener {
        override fun heard(event: Event) = app.mainExecutor.execute { linkHeard(event) }
    })

    private val codeFile = File(app.filesDir, "code")

    fun connect() {
        if (codeFile.exists()) phone.connect(codeFile.readText()) else link = "Not paired"
    }

    /** Listen for a question, dropping whatever goes on. */
    fun listen() {
        speaking.stop()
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
        speaking.stop()
        phone.stop()
        asking = 0
        state = State.Idle
    }

    fun ask(text: String) {
        turns.add(Turn(text))
        soFar = ""
        state = State.Thinking
        connect()
        asking = phone.ask(text)?.toLong() ?: return failed("There's no connection to your computer.")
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
            Event.Connecting -> link = "Connecting…"
            is Event.Connected -> { link = "Connected to ${e.computer}"; mark("connected") }
            is Event.Way -> link = link.substringBefore(" ·") + if (e.directly) " · directly" else " · through a relay"
            is Event.Text -> if (e.id.toLong() == asking) {
                mark("answer")
                turns.last().answer += e.text
                speaking.add(e.text)
            }
            is Event.Done -> if (e.id.toLong() == asking) {
                mark("all of it")
                e.error?.let { failed(it) } ?: speaking.finish()
            }
            is Event.Lost -> {
                link = "Not connected: ${e.why}"
                if (state == State.Thinking) failed("The connection to your computer was lost.")
            }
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

    fun locked() = app.getSystemService(KeyguardManager::class.java).isKeyguardLocked

    companion object {
        const val TAG = "CustardFish"
    }
}
