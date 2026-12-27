package io.github.manofjello.custardfish

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.ParcelFileDescriptor
import android.os.Process
import java.util.concurrent.LinkedBlockingQueue
import kotlin.concurrent.thread
import uniffi.fsc_phone.Quiet

/**
 * The microphone, from the instant it's opened. Android's recognizer opens it
 * late and misses the first second or so when it does it by itself; so this
 * keeps everything, and gives it to the recognizer as soon as that's ready.
 *
 * `quiet` hears it all, too. `opened`: sound is coming in; called on a thread of its own.
 */
@SuppressLint("MissingPermission") // The app asks before it opens one.
class Microphone(private val quiet: Quiet, private val opened: () -> Unit) {
    // An empty one: that's all.
    private val sound = LinkedBlockingQueue<ByteArray>()
    @Volatile private var open = true

    init {
        thread(name = "microphone") {
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            runCatching(::record)
            sound.add(ByteArray(0))
        }
    }

    private fun record() {
        val least = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val from = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(least, RATE))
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
                sound.add(new)
                quiet.hear(new)
            }
        } finally {
            from.release()
        }
    }

    /** Everything since it was opened, and on until it's closed. Once only. */
    fun pour(): ParcelFileDescriptor {
        val (from, to) = ParcelFileDescriptor.createPipe()
        thread(name = "microphone to recognizer") {
            // The recognizer closes its end once it has heard enough.
            runCatching {
                ParcelFileDescriptor.AutoCloseOutputStream(to).use { out ->
                    while (true) out.write(sound.take().takeIf { it.isNotEmpty() } ?: break)
                }
            }
        }
        return from
    }

    fun close() {
        open = false
    }

    companion object {
        const val RATE = 16000
    }
}
