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

/** The computer's agent may only go on if they allow this. */
class Ask(val ask: String, val action: String, val detail: String, val whole: Boolean) {
    val since = SystemClock.elapsedRealtime()
}

/** The conversation: hears, asks the computer, and speaks the answer. */
class Talk(private val app: Context) {
    enum class State(val says: String) {
        Idle("The microphone is off"),
        Opening("Opening the microphone…"),
        Listening("Listening…"),
        /** Halfway through a question: the microphone is off, and nothing is sent. */
        Held("Paused. The microphone is off"),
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
    /** The answer is held: nothing is said until they go on. */
    var hushed by mutableStateOf(false)
        private set
    /** What they're asked to allow, one after the other. */
    val asks = mutableStateListOf<Ask>()
    val says get() = when {
        asks.isNotEmpty() -> "Waiting for your OK…"
        state == State.Thinking && reaching -> "Reaching your computer…"
        hushed -> State.Held.says
        state == State.Listening && !sendsItself -> "Listening until you tap Send…"
        else -> state.says
    }
    val hears get() = state == State.Opening || state == State.Listening
    /** Of a question that's paused: what was said so far. */
    private var kept = ""
    /** They want it sent as it is. */
    private var sending = false
    private var askedAt = 0L
    val turns = mutableStateListOf<Turn>()

    /** When the assistant button was held, until that's been acted on. */
    @Volatile var called: Long? = null

    /** Trial only: recordings to hear next, in place of the microphone. */
    var clips = emptyList<File>()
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

    private val settings = app.getSharedPreferences("app", Context.MODE_PRIVATE)
    /** A question goes when they go quiet; else only by "Send", and until then nothing leaves the phone. */
    var sendsItself by mutableStateOf(settings.getBoolean("sends itself", true))
        private set

    fun sendItself(on: Boolean) {
        sendsItself = on
        settings.edit().putBoolean("sends itself", on).apply()
        // One asked ahead isn't wanted any more.
        if (!on) forget()
    }

    /** After an answer it listens again, until they pause or stop it. */
    var keepsGoing by mutableStateOf(settings.getBoolean("keeps going", false))
        private set

    fun keepGoing(on: Boolean) {
        keepsGoing = on
        settings.edit().putBoolean("keeps going", on).apply()
    }

    val hearing = Hearing(app, { sendsItself }, { keepsGoing }, ::heard)
    private val speaking = Speaking(app, began = ::voiceBegan, done = ::answered)
    private val playing = Playing(app, began = ::voiceBegan, done = ::answered)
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
            if (state == State.Idle || state == State.Held || hushed && state == State.Speaking) {
                phone.disconnect()
                link = "Not connected"
            } else hidden()
        }, IDLE_TOKEN, IDLE)
    }

    fun connect() {
        main.removeCallbacksAndMessages(IDLE_TOKEN)
        if (codeFile.exists()) phone.connect(codeFile.readText()) else link = "Not paired"
    }

    /** A finger is on a button that listens: hear from now, not from when it's lifted. */
    fun press() {
        when (state) {
            // (A voice's sample, more of which may still be on its way.)
            State.Idle -> stop()
            State.Held -> settle()
            State.Speaking -> { playing.pause(true); speaking.pause(true) }
            else -> return
        }
        hearing.open()
    }

    /** It slid off. */
    fun unpress() {
        if (hears) return
        hearing.stop()
        if (state == State.Speaking) { playing.pause(hushed); speaking.pause(hushed) }
    }

    /** The big button: talk, or send what's been said. */
    fun big() {
        val now = SystemClock.elapsedRealtime()
        when (state) {
            // Tapped twice, it isn't to send nothing.
            State.Opening, State.Listening -> if (soFar.isNotEmpty() || now - began > TWICE) {
                sending = true
                hearing.finish()
            }
            State.Held -> if (hearing.finishing) sending = true else if (kept.isEmpty()) listen() else ask(kept)
            State.Thinking -> {}
            // Meant for "Send", which it was a moment ago.
            else -> if (now - askedAt < LATE) unpress() else listen()
        }
    }

    /** Hold whatever goes on, or go on with it. */
    fun pause() {
        when (state) {
            State.Idle -> {}
            State.Opening, State.Listening -> {
                forget()
                kept = soFar
                sending = false
                state = State.Held
                hearing.finish()
            }
            State.Held -> goOn()
            State.Thinking, State.Speaking -> {
                hushed = !hushed
                playing.pause(hushed)
                speaking.pause(hushed)
            }
        }
    }

    /** The last words of a paused question needn't be waited for any more. */
    private fun settle() {
        if (hearing.finishing) hearing.stop()
        sending = false
    }

    private fun goOn() {
        settle()
        connect()
        problem = ""
        begin(SystemClock.elapsedRealtime(), kept)
    }

    /** Listen for a question, dropping whatever goes on. */
    fun listen() {
        stop()
        connect()
        problem = ""
        soFar = ""
        begin(called ?: SystemClock.elapsedRealtime(), "")
        called = null
    }

    private fun begin(at: Long, before: String) {
        times.clear()
        began = at
        kept = before
        state = State.Opening
        hearing.listen(clips.firstOrNull(), before)
        clips = clips.drop(1)
    }

    /** The answer has been said. */
    private fun answered() {
        if (state != State.Speaking) return
        // (Its last sound may still be in the room.)
        if (keepsGoing) main.postDelayed(::next, ECHO) else state = State.Idle
    }

    private fun next() {
        if (state != State.Speaking) return
        // Out of sight, it doesn't listen.
        if (hushed || windows == 0) hold() else listen()
    }

    /** The conversation waits for them, with nothing said yet. */
    private fun hold() {
        stop()
        state = State.Held
    }

    fun stop() {
        // (Not one that a finger has just opened.)
        if (hears || hearing.finishing) hearing.stop()
        soFar = ""
        kept = ""
        sending = false
        hushed = false
        playing.stop()
        speaking.stop()
        phone.stop()
        early = null
        asking = 0UL
        asks.clear()
        sampling = false
        state = State.Idle
    }

    /** Only this once: "always" is for the computer. */
    fun answer(ask: Ask, allow: Boolean) {
        if (!asks.remove(ask)) return
        phone.answer(ask.ask, allow)
    }

    fun ask(text: String) {
        val already = early?.takeIf { sameWords(it.text, text) }
        if (already == null) forget()
        early = null
        turns.add(Turn(text))
        soFar = ""
        kept = ""
        sending = false
        askedAt = SystemClock.elapsedRealtime()
        state = State.Thinking
        connect()
        asks.clear()
        asking = already?.id ?: phone.ask(text, speaking.computers, false)
        // From here on the computer may act on it, too.
        if (already != null) phone.stands(already.id)
        mark("asked")
        already?.came?.forEach(::linkHeard)
    }

    /** They may be done. */
    private fun askEarly(text: String) {
        if (early?.let { sameWords(it.text, text) } == true) return
        forget()
        early = Early(text, phone.ask(text, speaking.computers, true))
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
            Hearing.Heard.Ready -> if (hears) { state = State.Listening; mark("mic") }
            Hearing.Heard.Began -> mark("voice")
            is Hearing.Heard.SoFar -> {
                soFar = h.text
                if (state == State.Held) kept = h.text
                mark("words")
                times.remove("last words")
                mark("last words")
                if (early?.let { sameWords(it.text, h.text) } == false) forget()
            }
            is Hearing.Heard.Perhaps -> askEarly(h.text)
            Hearing.Heard.Ended -> mark("ended")
            is Hearing.Heard.Said -> if (state == State.Held && !sending) {
                kept = h.text
                soFar = h.text
            } else if (kept.isNotEmpty() && sameWords(h.text, kept) && !sending) {
                // They went on, but said nothing: it's still theirs to send.
                state = State.Held
            } else if (h.text.isNotEmpty() && !sendsItself && !sending) {
                // Android stopped by itself, after a long silence.
                kept = h.text
                soFar = h.text
                state = State.Held
            } else if (h.text.isEmpty() && keepsGoing) {
                hold()
            } else if (h.text.isEmpty()) {
                forget()
                state = State.Idle
                problem = "I didn't hear anything."
            } else ask(h.text)
            // (Of a paused question, what was heard is kept.)
            is Hearing.Heard.Failed -> when {
                state == State.Held -> if (sending) ask(kept)
                soFar.isEmpty() -> { forget(); failed(h.why) }
                else -> { forget(); kept = soFar; sending = false; state = State.Held; problem = h.why }
            }
        }
    }

    private fun linkHeard(e: Event) {
        val about = when (e) {
            is Event.Text -> e.id
            is Event.Sound -> e.id
            is Event.Done -> e.id
            is Event.Permission -> e.id
            else -> null
        }
        early?.let { if (it.id == about) return it.came.add(e).let {} }
        if (e !is Event.Text && e !is Event.Sound && e !is Event.Permission) Log.i(TAG, "link: $e")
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
            is Event.Permission -> if (e.id == asking) {
                mark("permission")
                asks.add(Ask(e.ask, e.action, e.detail, e.whole))
                // They may not be looking.
                if (!hushed) speaking.add("I need your OK to ${e.action}. ")
            }
            is Event.PermissionClosed -> asks.removeAll { it.ask == e.ask }
            is Event.Done -> if (e.id == asking) {
                asks.clear()
                mark("all of it")
                // To be read, and answered when they're ready.
                if (hushed && state == State.Thinking) state = State.Speaking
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
        hushed = false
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
        private const val TWICE = 700L
        private const val LATE = 1_000L
        private const val ECHO = 200L
        private val IDLE_TOKEN = Any()
    }
}
