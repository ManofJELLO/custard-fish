package io.github.manofjello.custardfish

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.ParcelFileDescriptor
import android.os.Process
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.thread
import kotlin.concurrent.withLock
import uniffi.fsc_phone.Bars
import uniffi.fsc_phone.Quiet

/**
 * The microphone, from the instant it's opened. Android's recognizer opens it
 * late and misses the first second or so when it does it by itself; so this
 * keeps everything, and gives it to the recognizer as soon as that's ready.
 *
 * `file`: a recording (16 kHz, mono, 16 bits, no header) in its place, for
 * trying things out. `quiet` hears it all, too. `opened`: sound is coming in; called on a thread of its own.
 */
@SuppressLint("MissingPermission") // The app asks before it opens one.
class Microphone(private val file: File?, private val headset: Headset?, private val quiet: Quiet, private val bars: Bars?, private val opened: () -> Unit) {
    // An empty one: that's all.
    private val sound = LinkedBlockingQueue<ByteArray>()
    private val lock = ReentrantLock()
    private val more = lock.newCondition()
    // The first few seconds of it, once they've been given away.
    private val given = ConcurrentLinkedQueue<ByteArray>()
    @Volatile private var open = true
    @Volatile private var poured = 0

    init {
        thread(name = "microphone") {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            runCatching { if (file == null) record() else play(file) }
            put(ByteArray(0))
        }
    }

    private fun put(some: ByteArray) = lock.withLock {
        sound.add(some)
        more.signalAll()
    }

    /** Until there's sound, or a little while. */
    private fun await() = lock.withLock { if (sound.isEmpty()) more.await(100, TimeUnit.MILLISECONDS) }

    private fun record() {
        val least = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val from = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(least, RATE))
        // (Until the headset's is ready, which takes a second, the phone's own hears.)
        val theirs = headset?.take() == true
        try {
            from.startRecording()
            var first = true
            while (open) {
                val some = ByteArray(RATE * 2 / 50)
                val n = from.read(some, 0, some.size)
                if (n <= 0) break
                if (first) opened()
                first = false
                val new = some.copyOf(n)
                put(new)
                quiet.hear(new)
                bars?.hear(new, RATE.toUInt())
            }
        } finally {
            from.release()
            if (theirs) headset?.leave()
        }
    }

    /** The first bit at once, the rest no faster than it's said. */
    private fun play(file: File) {
        opened()
        file.readBytes().asSequence().chunked(RATE / 5).takeWhile { open }.forEachIndexed { i, some ->
            val new = some.toByteArray()
            put(new)
            quiet.hear(new)
            bars?.hear(new, RATE.toUInt())
            if (i > 4) Thread.sleep(100)
        }
    }

    /**
     * Everything since it was opened, and on until it's closed. Again, once a
     * recognizer has given up: what came since. `anew`: it failed, so all of it.
     */
    fun pour(anew: Boolean = false): ParcelFileDescriptor {
        val (from, to) = ParcelFileDescriptor.createPipe()
        poured += 1
        val mine = poured
        thread(name = "microphone to recognizer") {
            // The recognizer closes its end once it has heard enough.
            runCatching {
                ParcelFileDescriptor.AutoCloseOutputStream(to).use { out ->
                    if (anew) given.toList().forEach(out::write)
                    while (poured == mine) {
                        val some = sound.peek() ?: run { await(); null } ?: continue
                        if (some.isEmpty()) break
                        out.write(some)
                        // Only now, and only this one: what the recognizer didn't take is for the next.
                        sound.remove(some)
                        if (given.size < 250) given.add(some)
                    }
                }
            }
        }
        return from
    }

    /** The same, to `into`, a tenth of a second at a time; `end` once it's closed and all of it has gone. */
    fun pour(into: (ByteArray) -> Unit, end: () -> Unit) {
        poured += 1
        val mine = poured
        thread(name = "microphone to computer") {
            val some = ByteArrayOutputStream()
            while (poured == mine) {
                val more = sound.take()
                some.write(more)
                if (more.isEmpty() || some.size() >= RATE * 2 / 10) {
                    if (some.size() > 0) into(some.toByteArray())
                    some.reset()
                }
                if (more.isEmpty()) return@thread end()
            }
        }
    }

    fun close() {
        open = false
    }

    companion object {
        const val RATE = 16000
    }
}
