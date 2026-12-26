package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import java.io.File

/** Trial only: plays a recording of one of the computer's voices. */
class Samples(private val context: Context) {
    private var player: MediaPlayer? = null

    fun play(file: File) {
        stop()
        player = MediaPlayer().apply {
            setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            setDataSource(file.path)
            prepare()
            start()
        }
    }

    fun stop() {
        player?.release()
        player = null
    }
}
