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
import uniffi.fsc_phone.Bars
import uniffi.fsc_phone.Doing
import uniffi.fsc_phone.Event
import uniffi.fsc_phone.Listener
import uniffi.fsc_phone.Phone
import uniffi.fsc_phone.Voice
import uniffi.fsc_phone.Why
import uniffi.fsc_phone.sameWords
import uniffi.fsc_phone.sample

/**
 * A question and its answer so far. `id`: the number it was asked with, if it
 * was asked here. `key`: the computer's, once it has told of it.
 */
class Turn(question: String, val id: ULong?, var key: ULong? = null) {
    /** (A remark made at the computer can add to it.) */
    var question by mutableStateOf(question)
    var answer by mutableStateOf("")
    /** It's done, and there was no answer. */
    var over by mutableStateOf(false)
    /** Tells it from the others on the screen: `key` may come later, or anew. */
    val place = places++

    private companion object {
        var places = 0L
    }
}

/** The computer's agent may only go on if they allow this. */
class Ask(val ask: String, val question: String, val detail: String, val whole: Boolean) {
    val since = SystemClock.elapsedRealtime()
}

/** The conversation: hears, asks the computer, and speaks the answer. */
class Talk(private val app: Context) {
    enum class State {
        Idle,
        Opening,
        Listening,
        /** Halfway through a question: the microphone is off, and nothing is sent. */
        Held,
        Thinking,
        Speaking,
    }

    /** The line to the computer. */
    enum class Line { NotPaired, Refused, Unreachable, Off, Connecting, Directly, Relayed }

    var state by mutableStateOf(State.Idle)
        private set
    var soFar by mutableStateOf("")
        private set
    var line by mutableStateOf(Line.Off)
        private set
    var problem by mutableStateOf("")
        private set
    /** The phone has a network. */
    var online by mutableStateOf(true)
        private set
    /** The answer is held: nothing is said until they go on. */
    var hushed by mutableStateOf(false)
        private set
    /** It has said what it's about to do, and is doing it. */
    private var working by mutableStateOf(false)
    /** What they're asked to allow, one after the other. */
    val asks = mutableStateListOf<Ask>()
    /** In a word (it's drawn in dots). */
    val says get() = when {
        !paired -> tr("HELLO")
        asks.isNotEmpty() -> tr("ALLOW?")
        hushed || state == State.Held -> tr("PAUSED")
        state == State.Opening -> tr("OPENING")
        state == State.Listening -> if (hearing.finishing) tr("THINKING") else tr("LISTENING")
        state == State.Thinking -> if (line == Line.Connecting) tr("REACHING") else tr("THINKING")
        state == State.Speaking && working -> tr("THINKING")
        state == State.Speaking -> tr("SPEAKING")
        else -> tr("READY")
    }
    /** Under that, when there's something to say: what they can do, or what went wrong. */
    val hint get() = when {
        problem.isNotEmpty() -> problem
        state == State.Listening && !sendsItself -> tr("I'm listening until you tap Send.")
        state == State.Held && soFar.isEmpty() -> tr("The microphone is off.")
        state == State.Held -> tr("The microphone is off. Nothing is asked yet.")
        hushed -> tr("Tap Continue to hear the rest.")
        else -> ""
    }
    /** For the visualiser. */
    val doing get() = when {
        asks.isNotEmpty() -> Doing.ASKING
        hears -> if (hearing.finishing) Doing.THINKING else Doing.LISTENING
        hushed -> Doing.HELD
        state == State.Thinking || state == State.Speaking && working -> Doing.THINKING
        state == State.Speaking -> Doing.SPEAKING
        else -> Doing.NOTHING
    }
    val bars = Bars()
    val hears get() = state == State.Opening || state == State.Listening
    /** Of a question that's paused: what was said so far. */
    private var kept = ""
    /** They want it sent as it is. */
    private var sending = false
    private var askedAt = 0L
    /** The conversation, whoever asked what where. */
    val turns = mutableStateListOf<Turn>()
    /** The one being answered. */
    private var turn: Turn? = null
    /** What was asked here last: all that a locked phone shows. */
    var latest by mutableStateOf<Turn?>(null)
        private set
    /** It was typed: the answer is to be read. */
    private var silent = false

    /** When the assistant button was held, until that's been acted on. */
    @Volatile var called: Long? = null

    /** Trial only: recordings to hear next, in place of the microphone. */
    var clips = emptyList<File>()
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

    /** A question that was lost on its way, or its answer on the way back, and its number: sent again, the computer doesn't do it twice. */
    private class Lost(val text: String, val id: ULong)

    private var lost: Lost? = null

    private val settings = app.getSharedPreferences("app", Context.MODE_PRIVATE)
    /** A question goes when they go quiet; else only by "Send". */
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

    /** The answer to a typed question is spoken, too. */
    var saysTyped by mutableStateOf(settings.getBoolean("says typed", false))
        private set

    fun sayTyped(on: Boolean) {
        saysTyped = on
        settings.edit().putBoolean("says typed", on).apply()
    }

    /** Whoever holds a locked phone may ask something. */
    var whileLocked by mutableStateOf(settings.getBoolean("while locked", true))
        private set

    fun talkWhileLocked(on: Boolean) {
        whileLocked = on
        settings.edit().putBoolean("while locked", on).apply()
    }

    /** Nothing can be asked until it's unlocked. */
    private fun shut() = !whileLocked && locked()

    val headset = Headset(app)
    private val ours = Hearing(app, headset, bars, { sendsItself }, { keepsGoing }, ::heard)
    private val theirs = Afar(app, headset, bars, { phone }, { Texts.tag }, { sendsItself }, { keepsGoing }, ::why, ::heard)
    /** They'd rather have the computer hear them. */
    private var rather by mutableStateOf(settings.getBoolean("computer hears", false))
    /** This phone can hear their language; the computer can hear for it. */
    private var knows by mutableStateOf(Hearing.Knows.Yes)
    val phoneCan get() = knows == Hearing.Knows.Yes
    /** Or could with a download. */
    val phoneMay get() = knows == Hearing.Knows.Fetchable
    var computerCan by mutableStateOf(true)
        private set
    val computerHears get() = rather || !phoneCan
    private val hearing: Ears get() = if (computerHears) theirs else ours

    fun letComputerHear(on: Boolean) {
        if (hears || hearing.finishing) stop()
        rather = on
        settings.edit().putBoolean("computer hears", on).apply()
    }

    /** The app came into sight: a language or a voice may have been added, or another one chosen. */
    fun look() {
        if (Texts.look()) {
            stop()
            problem = ""
            computerVoices = emptyList()
        }
        if (state == State.Idle || state == State.Held) speaking.look()
        // What it said last time goes for a question that can't wait for the answer.
        val kept = "knows ${Texts.tag}"
        val take = { k: Hearing.Knows -> if (k != knows && !hears && !hearing.finishing) knows = k }
        take(Hearing.Knows.entries.find { it.name == settings.getString(kept, null) } ?: Hearing.Knows.Yes)
        ours.knows(soon = called != null) {
            settings.edit().putString(kept, it.name).apply()
            take(it)
        }
    }

    fun getLanguage() = ours.fetch()

    private val speaking = Speaking(app, bars, began = ::voiceBegan, lull = { working = it }, done = ::answered)
    private val playing = Playing(app, bars, began = ::voiceBegan, lull = { working = it }, done = ::answered)
    private var named by mutableStateOf(settings.getString("computer", null).orEmpty())
    /** What the computer calls itself. */
    val computer get() = named.ifEmpty { tr("Your computer") }
    /** The computer's, once it's been connected. */
    var computerVoices by mutableStateOf(emptyList<Voice>())
        private set
    /** Waiting for the sound of a voice that was picked. */
    var sampling by mutableStateOf(false)
        private set
    /** The voice whose sample is asked for or heard, by its name or id. */
    var trying by mutableStateOf<String?>(null)
        private set

    private val phone = Phone(app.filesDir.path, Build.MODEL, object : Listener {
        override fun heard(event: Event) = app.mainExecutor.execute { linkHeard(event) }
    })

    private val codeFile = File(app.filesDir, "code")
    var paired by mutableStateOf(codeFile.exists())
        private set

    /** Use the computer whose code this is from now on. */
    fun pair(code: String) {
        stop()
        codeFile.writeText(code)
        paired = true
        forgetComputer()
        connect()
    }

    /** Forget it. (It knows this phone until it's removed there.) */
    fun unpair() {
        stop()
        codeFile.delete()
        phone.disconnect()
        paired = false
        forgetComputer()
        line = Line.NotPaired
    }

    private fun forgetComputer() {
        turns.clear()
        latest = null
        problem = ""
        named = ""
        computerVoices = emptyList()
        settings.edit().remove("computer").apply()
        speaking.phones()
    }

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
                line = Line.Off
            } else hidden()
        }, IDLE_TOKEN, IDLE)
    }

    fun connect() {
        main.removeCallbacksAndMessages(IDLE_TOKEN)
        paired = codeFile.exists()
        if (paired) phone.connect(codeFile.readText(), Texts.tag) else line = Line.NotPaired
    }

    /** A finger is on a button that listens: hear from now, not from when it's lifted. */
    fun press() {
        if (shut()) return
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
        if (shut()) return
        val now = SystemClock.elapsedRealtime()
        when (state) {
            // Tapped twice, it isn't to send nothing.
            State.Opening, State.Listening -> if (soFar.isNotEmpty() || now - began > TWICE) {
                sending = true
                hearing.finish()
            }
            State.Held -> if (hearing.finishing) sending = true else if (kept.isEmpty()) listen() else { began = now; times.clear(); ask(kept) }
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
            State.Held -> if (!shut()) goOn()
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
        if (shut()) return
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

    /** The answer has been said, or a voice's sample. */
    private fun answered() {
        trying = null
        if (state != State.Speaking) return
        // (Its last sound may still be in the room.)
        if (keepsGoing) main.postDelayed(::next, ECHO) else state = State.Idle
    }

    private fun next() {
        if (state != State.Speaking) return
        // Out of sight, it doesn't listen.
        if (hushed || windows == 0 || shut()) hold() else listen()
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
        lost = null
        asking = 0UL
        turn?.let { if (it.answer.isEmpty()) it.over = true }
        turn = null
        silent = false
        asks.clear()
        sampling = false
        trying = null
        // (What they show follows `doing`.)
        bars.forget()
        state = State.Idle
    }

    /** They typed it: the answer is to be read. */
    fun type(text: String) {
        if (text.isBlank() || shut()) return
        stop()
        problem = ""
        began = SystemClock.elapsedRealtime()
        times.clear()
        ask(text.trim(), typed = true)
    }

    /** Begin a new conversation, there and here. */
    fun beginNew() {
        stop()
        problem = ""
        latest = null
        connect()
        phone.beginNew()
    }

    /** Only this once: "always" is for the computer. */
    fun answer(ask: Ask, allow: Boolean) {
        if (!asks.remove(ask)) return
        phone.answer(ask.ask, allow)
    }

    fun ask(text: String, typed: Boolean = false) {
        val already = early?.takeIf { sameWords(it.text, text) }
        if (already == null) forget()
        early = null
        val again = lost?.takeIf { sameWords(it.text, text) }?.id
        lost = null
        problem = ""
        // (Or there's nothing to say it with.)
        silent = typed && !saysTyped || voiceless && lent == null
        val id = already?.id ?: phone.ask(text, if (silent) null else lent, false, silent, !locked(), again)
        // (The computer may have told of it since.)
        if (again != null) turns.removeAll { it.id == again }
        turn = Turn(text, id).also(turns::add)
        latest = turn
        soFar = ""
        kept = ""
        sending = false
        askedAt = SystemClock.elapsedRealtime()
        state = State.Thinking
        connect()
        asks.clear()
        asking = id
        // From here on the computer may act on it, too.
        if (already != null) phone.stands(already.id)
        mark("asked")
        already?.came?.forEach(::linkHeard)
    }

    /** They may be done. */
    private fun askEarly(text: String) {
        if (early?.let { sameWords(it.text, text) } == true) return
        forget()
        early = Early(text, phone.ask(text, lent, true, voiceless && lent == null, !locked(), null))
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
                problem = tr("I didn't hear anything.")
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
        // (Not a word of what's said.)
        if (e !is Event.Text && e !is Event.Sound && e !is Event.Permission && e !is Event.Hearing && e !is Event.Said && e !is Event.Conversation) Log.i(TAG, "link: $e")
        when (e) {
            Event.Connecting -> line = Line.Connecting
            is Event.Connected -> {
                // (Which way is known in a moment.)
                line = Line.Relayed
                // It counts from 1 again.
                if (e.run != run) turns.forEach { it.key = null }
                run = e.run
                named = e.computer
                computerVoices = e.voices
                computerCan = e.hears
                if (!e.hears) theirs.failed(tr("Your computer needs a newer Custard Fish to hear you."))
                settings.edit().putString("computer", e.computer).apply()
                mark("connected")
                // It's back: what couldn't be sent can be now.
                if (unreached) problem = ""
                unreached = false
            }
            is Event.Hearing, is Event.Quiet, is Event.Said -> theirs.linkHeard(e)
            is Event.Way -> line = if (e.directly) Line.Directly else Line.Relayed
            is Event.Conversation -> show(e.turns)
            is Event.Text -> if (e.id == asking) {
                mark("answer")
                turn?.let { it.answer += e.text }
                if (lent == null && !silent) speaking.add(e.text)
            }
            is Event.Sound -> if (e.id == asking) {
                sampling = false
                playing.add(e.pcm)
            }
            is Event.Permission -> if (e.id == asking) {
                mark("permission")
                asks.add(Ask(e.ask, e.question, e.detail, e.whole))
                // They may not be looking.
                if (!hushed && !silent) speaking.ask(e.question)
            }
            is Event.PermissionClosed -> asks.removeAll { it.ask == e.ask }
            is Event.Done -> if (e.id != asking) theirs.linkHeard(e) else {
                asks.clear()
                mark("all of it")
                // To be read, and answered when they're ready.
                if (hushed && state == State.Thinking) state = State.Speaking
                val sample = sampling
                sampling = false
                val lost = e.lost
                val error = e.error
                when {
                    lost != null -> unanswered(lost)
                    error != null -> failed(Texts.of(error).replaceFirstChar(Char::uppercase))
                    // It's there to be read.
                    silent -> { turn?.over = true; hushed = false; state = State.Idle }
                    playing.any -> playing.finish()
                    sample -> { trying = null; problem = tr("Your computer couldn't use this voice.") }
                    // Better in the phone's voice than not at all.
                    lent != null && !voiceless -> { speaking.add(turn?.answer.orEmpty()); speaking.finish() }
                    else -> speaking.finish()
                }
            }
            // (A question that was waiting gets its own `Done`.)
            is Event.Lost -> line = when (e.why) {
                Why.NOT_PAIRED -> Line.NotPaired
                Why.REFUSED -> Line.Refused
                Why.UNREACHABLE -> Line.Unreachable
            }
        }
    }

    /** Which start of the computer's program the turns' keys are of. */
    private var run = 0UL

    /** The conversation as the computer has it, and what's being asked, should it not have heard of that yet. */
    private fun show(now: List<uniffi.fsc_phone.Turn>) {
        val had = turns.toList()
        val told = now.map { t ->
            val here = t.mine?.let { mine -> turn?.takeIf { it.id == mine } ?: had.find { it.id == mine } }
                ?: had.find { it.key == t.key } ?: Turn(t.question, t.mine)
            here.key = t.key
            // (As it's asked here, it's written better: with what was heard last.)
            if (here.id == null) here.question = t.question
            // (Being answered here, it's ahead of what's told.)
            if (here !== turn && t.answer.isNotEmpty()) { here.answer = t.answer; here.over = true }
            here
        }
        // (One that was stopped before the computer heard of it goes.)
        val all = (told + listOfNotNull(turn?.takeIf { it.key == null })).distinct()
        if (all == had) return
        turns.clear()
        turns.addAll(all)
    }

    /** `problem` says that the computer couldn't be reached. */
    private var unreached = false

    private fun why(why: Why) = when {
        !online -> tr("This phone has no internet connection.")
        why == Why.REFUSED -> tr("{computer} doesn't know this phone. Connect it again in the settings.", "computer" to computer)
        why == Why.NOT_PAIRED -> tr("No computer is connected yet.")
        else -> tr("I can't reach {computer}: it's asleep or off.", "computer" to computer)
    }

    /** The computer never answered. What was asked is still theirs to send. */
    private fun unanswered(why: Why) {
        val asked = turn
        val again = asked != null && asked.answer.isEmpty()
        failed(why(why) + if (again) " " + tr("Tap Send to ask again.") else "")
        unreached = true
        if (!again) return
        turns.remove(asked)
        turn = null
        latest = null
        lost = asked.id?.let { Lost(asked.question, it) }
        kept = asked.question
        soFar = kept
        state = State.Held
    }

    private fun voiceBegan() {
        working = false
        if (state != State.Thinking) return
        state = State.Speaking
        mark("spoken")
    }

    private fun failed(why: String) {
        turn?.over = true
        trying = null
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
        if (what == "spoken" || what == "all of it") Trial.note(app, "times (ms): $line; voice $voice; locked ${locked()}")
    }

    /** The voice that answers: one of the phone's, or the computer's by its id. */
    val voice get() = lent ?: speaking.voice

    /** The computer's voice that answers: one they've picked, or where this phone has none for their language. */
    private val lent get() = speaking.computers ?: if (voiceless) computerVoices.firstOrNull()?.id else null
    val voiceless get() = speaking.voiceless

    val voices get() = speaking.voices

    /** Use this voice of the phone's from now on, and hear it. */
    fun pick(voice: String) {
        stop()
        problem = ""
        if (speaking.pick(voice)) trying = voice
    }

    /** Use this voice of the computer's from now on, and hear it. */
    fun pick(voice: Voice) {
        stop()
        problem = ""
        speaking.pickComputers(voice.id)
        connect()
        sampling = true
        trying = voice.id
        asking = phone.say(sample(Texts.tag), voice.id)
    }

    /** No more of a voice's sample. */
    fun enough() {
        if (trying != null) stop()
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
