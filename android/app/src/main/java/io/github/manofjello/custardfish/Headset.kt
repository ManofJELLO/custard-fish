package io.github.manofjello.custardfish

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/**
 * A Bluetooth headset's microphone. (What's said goes to the headset by
 * itself, as music does.) It takes a second to get ready, and sounds worse
 * than the phone's own, so it's used when they begin with the headset's
 * button, or want it always.
 */
class Headset(context: Context) {
    private val audio = context.getSystemService(AudioManager::class.java)
    private val kept = context.getSharedPreferences("app", Context.MODE_PRIVATE)
    private var users = 0

    var always by mutableStateOf(kept.getBoolean("headset", false))
        private set
    /** This conversation was begun with its button. */
    @Volatile var began = false

    fun use(on: Boolean) {
        always = on
        kept.edit().putBoolean("headset", on).apply()
    }

    fun there(): AudioDeviceInfo? =
        audio.availableCommunicationDevices.find { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO || it.type == AudioDeviceInfo.TYPE_BLE_HEADSET }

    /** Hear with it from now on, if it's wanted and there. `leave` follows if so. */
    @Synchronized
    fun take(): Boolean {
        if (!always && !began) return false
        val it = there() ?: return false
        if (!audio.setCommunicationDevice(it)) return false
        users += 1
        return true
    }

    /** (The next question may have begun already.) */
    @Synchronized
    fun leave() {
        users -= 1
        if (users == 0) audio.clearCommunicationDevice()
    }
}
