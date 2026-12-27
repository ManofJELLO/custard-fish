package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import uniffi.fsc_phone.Bars

/** Plays an answer in the computer's voice as its sound arrives (48 kHz, mono, 16 bits). */
class Playing(private val context: Context, private val bars: Bars, private val began: () -> Unit, private val lull: (Boolean) -> Unit, private val done: () -> Unit) {
    // Called on the main thread; the players work on their own.
    private val main = context.mainExecutor
    private var now: Player? = null
    /** Any sound at all since the last `stop` or `finish`. */
    val any get() = now != null
    @Volatile private var paused = false

    fun add(pcm: ByteArray) {
        val p = now ?: Player().also { now = it }
        p.sound.add(pcm)
        bars.say("computer", pcm, RATE.toUInt())
    }

    /** That was all of it. */
    fun finish() {
        now?.sound?.add(ByteArray(0))
    }

    fun stop() {
        now?.drop()
        now = null
        paused = false
    }

    /** Hold it where it is, or go on from there. What arrives meanwhile is kept. */
    fun pause(hold: Boolean) {
        paused = hold
        now?.pause()
    }

    private inner class Player {
        // An empty one: that's all.
        val sound = LinkedBlockingQueue<ByteArray>()
        @Volatile private var dropped = false
        private var ending = false
        private val track = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setBufferSizeInBytes(RATE / 2)
            // Begin with what there is, not once the buffer's full.
            .build().apply {
                setStartThresholdInFrames(RATE / 20)
                if (Trial.quiet) setVolume(0f)
            }

        init {
            thread(name = "playing") {
                runCatching(::play)
                track.release()
                main.execute {
                    if (now === this) {
                        now = null
                        done()
                    }
                }
            }
        }

        private fun play() {
            var frames = 0
            while (!dropped) {
                val some = sound.poll(Speaking.LULL, TimeUnit.MILLISECONDS) ?: run {
                    main.execute { if (now === this) lull(true) }
                    sound.take().also { main.execute { if (now === this) lull(false) } }
                }
                if (dropped) return
                if (some.isEmpty()) break
                wait { paused }
                if (dropped) return
                if (frames == 0) {
                    pause()
                    bars.begins("computer")
                    main.execute { if (now === this) began() }
                }
                // A pause cuts a write short.
                var at = 0
                while (at < some.size && !dropped) {
                    wait { paused }
                    val n = track.write(some, at, some.size - at)
                    if (n < 0) return
                    if (n == 0) Thread.sleep(5)
                    at += n
                }
                frames += some.size / 2
            }
            wait { paused }
            // What's still in the buffer plays on after `stop`, and through a
            // pause; but how far it has got can't be asked any more then.
            val left = (frames - track.playbackHeadPosition).coerceAtLeast(0) * 1000L / RATE
            val gaps = track.underrunCount
            synchronized(track) {
                ending = true
                if (!dropped) track.stop()
            }
            val until = System.nanoTime() + left * 1_000_000
            while (!dropped && System.nanoTime() < until) Thread.sleep(10)
            // Not done while it's held: they may still go on.
            wait { paused }
            if (!dropped) Trial.note(context, "played ${frames * 1000L / RATE} ms, $gaps gaps, the last $left ms from the buffer")
        }

        private inline fun wait(what: () -> Boolean) {
            while (what() && !dropped) Thread.sleep(20)
        }

        /** As `paused` says. */
        fun pause() = synchronized(track) {
            if (!ending && !dropped) runCatching { if (paused) track.pause() else track.play() }
        }

        fun drop() {
            dropped = true
            sound.add(ByteArray(0))
            // Its thread may have let go of it by now.
            runCatching {
                track.pause()
                track.flush()
            }
        }
    }

    private companion object {
        const val RATE = 48000
    }
}
