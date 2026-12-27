package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import java.util.concurrent.LinkedBlockingQueue
import kotlin.concurrent.thread

/** Plays an answer in the computer's voice as its sound arrives (48 kHz, mono, 16 bits). */
class Playing(private val context: Context, private val began: () -> Unit, private val done: () -> Unit) {
    // Called on the main thread; the players work on their own.
    private val main = context.mainExecutor
    private var now: Player? = null
    /** Any sound at all since the last `stop` or `finish`. */
    val any get() = now != null

    fun add(pcm: ByteArray) {
        val p = now ?: Player().also { now = it }
        p.sound.add(pcm)
    }

    /** That was all of it. */
    fun finish() {
        now?.sound?.add(ByteArray(0))
    }

    fun stop() {
        now?.drop()
        now = null
    }

    private inner class Player {
        // An empty one: that's all.
        val sound = LinkedBlockingQueue<ByteArray>()
        @Volatile private var dropped = false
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
            track.play()
            var frames = 0
            while (!dropped) {
                val some = sound.take()
                if (dropped) return
                if (some.isEmpty()) break
                if (frames == 0) main.execute { if (now === this) began() }
                track.write(some, 0, some.size)
                frames += some.size / 2
            }
            // What's still in the buffer plays on after `stop`; but how far it
            // has got can't be asked any more then.
            val left = (frames - track.playbackHeadPosition).coerceAtLeast(0) * 1000L / RATE
            val gaps = track.underrunCount
            track.stop()
            val until = System.nanoTime() + left * 1_000_000
            while (!dropped && System.nanoTime() < until) Thread.sleep(10)
            if (!dropped) Trial.note(context, "played ${frames * 1000L / RATE} ms, $gaps gaps, the last $left ms from the buffer")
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
