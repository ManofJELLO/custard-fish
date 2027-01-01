package io.github.manofjello.custardfish

import android.Manifest
import android.app.KeyguardManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.PixelFormat
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import java.io.File
import java.util.function.Consumer
import uniffi.fsc_phone.Style

/** What fills the screen. */
enum class Page { Talk, Settings, Scan, Licences }

class MainActivity : ComponentActivity() {
    private val talk get() = (application as App).talk
    private val looks get() = (application as App).looks
    private var locked by mutableStateOf(false)
    private var page by mutableStateOf(Page.Talk)
    /** The phone can blur what's behind a window. (Not while it saves its battery.) */
    private var blurs by mutableStateOf(false)
    private val blurring = Consumer<Boolean> { blurs = it }
    /** Unlocked while this is in front of the lock screen. */
    private val unlocked = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = lookAtLock()
    }

    private fun lookAtLock() {
        locked = talk.locked() && !Trial.unlocked
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        windowManager.addCrossWindowBlurEnabledListener(mainExecutor, blurring)
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        windowManager.removeCrossWindowBlurEnabledListener(blurring)
    }

    private val microphone = registerForActivityResult(ActivityResultContracts.RequestPermission()) { if (it) talk.listen() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // From the start: one that's opaque at first stays so, and then acrylic
        // shows what was drawn before.
        window.setFormat(PixelFormat.TRANSLUCENT)
        window.setHideOverlayWindows(true)
        // The volume buttons change what's heard here, also while nothing is: from Android 17
        // on an assistant has a volume of its own. (Before, it goes by the media's.)
        volumeControlStream = if (Build.VERSION.SDK_INT >= 37) AudioManager.STREAM_ASSISTANT else AudioManager.STREAM_MUSIC
        val font = FontFamily(Font("0xProtoNerdFont-Regular.ttf", assets), Font("0xProtoNerdFont-Bold.ttf", assets, FontWeight.Bold))
        setContent {
            val dark = isSystemInDarkTheme()
            val look = remember(dark, looks.style, looks.phones) { looks.now(dark) }
            // Else the phone sleeps while they think, and that pauses the question.
            val view = LocalView.current
            val awake = talk.hears || talk.keepsGoing && !talk.hushed && (talk.state == Talk.State.Thinking || talk.state == Talk.State.Speaking)
            SideEffect {
                window.show(look, looks.style == Style.ACRYLIC)
                view.keepScreenOn = awake
            }
            CompositionLocalProvider(LocalLook provides look, LocalFont provides font) {
                val ground = ink(look.ground)
                Box(Modifier.fillMaxSize().background(if (ground.alpha < 1 && !blurs) ground.copy(alpha = 0.93f) else ground)) {
                    // Whoever holds a locked phone can only talk.
                    when (if (locked) Page.Talk else page) {
                        Page.Talk -> TalkPage(talk, locked, ::button, ::unlock, ::allow, scan = { page = Page.Scan }) { page = Page.Settings }
                        Page.Settings -> {
                            BackHandler { page = Page.Talk }
                            SettingsPage(talk, looks, scan = { page = Page.Scan }, licences = { page = Page.Licences }) { page = Page.Talk }
                        }
                        Page.Licences -> {
                            BackHandler { page = Page.Settings }
                            LicencesPage { page = Page.Settings }
                        }
                        Page.Scan -> {
                            val back = { page = if (talk.paired) Page.Settings else Page.Talk }
                            BackHandler(onBack = back)
                            ScanPage(back) {
                                talk.pair(it)
                                page = Page.Talk
                            }
                        }
                    }
                }
            }
        }
        // (Made anew, it's the old one.)
        if (savedInstanceState == null) heed(intent)
    }

    /**
     * Whether Android itself sent this: its Bluetooth, for a headset's button.
     * Any app can send the same, and it opens the microphone.
     */
    private fun fromAndroid(intent: Intent) = runCatching {
        // What the sender calls itself counts for nothing. Without it, Android says who it is.
        intent.removeExtra(Intent.EXTRA_REFERRER)
        intent.removeExtra(Intent.EXTRA_REFERRER_NAME)
        setIntent(intent)
        val sender = referrer?.takeIf { it.scheme == "android-app" }?.host
        val again = intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0
        // (The rest of a user's id is which user it is.)
        !again && sender != null && packageManager.getPackageUid(sender, 0) % 100_000 < Process.FIRST_APPLICATION_UID
    }.getOrDefault(false)

    private fun heed(intent: Intent) {
        // The headset's button: whoever else sends this only opens the app.
        if (intent.action == Intent.ACTION_VOICE_COMMAND && talk.headset.there() != null && fromAndroid(intent)) {
            talk.headset.began = true
            talk.called = SystemClock.elapsedRealtime()
            page = Page.Talk
        }
        trial(intent)
    }

    /** From `adb` only (src/debug): compare recordings, hear some at the next questions, or show a page, locked or not. */
    private fun trial(intent: Intent) {
        if (!BuildConfig.TRIAL || intent.component?.className?.endsWith(".Trial") != true) return
        Trial.unlocked = intent.getBooleanExtra("unlocked", false)
        intent.getStringExtra("type")?.let(talk::type)
        intent.getStringExtra("pair")?.let(talk::pair)
        if (intent.getBooleanExtra("compare", false)) Compare(application as App).start()
        intent.getStringExtra("page")?.let { page = Page.valueOf(it) }
        intent.getStringExtra("style")?.let { looks.pick(Style.valueOf(it)) }
        Trial.quiet = intent.getBooleanExtra("quiet", false)
        intent.getStringExtra("pick")?.let { id -> talk.computerVoices.find { it.id == id }?.let(talk::pick) ?: talk.pick(id) }
        intent.getStringExtra("clip")?.let { names -> talk.clips = names.split(",").map { File(File(filesDir, "clips"), File(it).name) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        heed(intent)
    }

    override fun onResume() {
        super.onResume()
        lookAtLock()
        talk.connect()
        if (talk.called != null) {
            page = Page.Talk
            when {
                !talk.paired -> talk.called = null
                locked && !talk.whileLocked -> unlock()
                else -> listen()
            }
        }
    }

    override fun onStart() {
        super.onStart()
        talk.windows += 1
        registerReceiver(unlocked, IntentFilter(Intent.ACTION_USER_PRESENT))
        talk.look()
    }

    override fun onStop() {
        super.onStop()
        unregisterReceiver(unlocked)
        // The held power button opens another window than the icon does, and
        // that one is listening by the time this one goes.
        talk.windows -= 1
        // (Nor when Android makes this one anew, as it did when the phone was turned.)
        if (talk.windows > 0 || isChangingConfigurations) return
        // Out of sight, it doesn't listen; it may finish what it's saying, but for a voice's sample.
        talk.enough()
        if (talk.hears) if (talk.soFar.isEmpty() && !talk.keepsGoing) talk.stop() else talk.pause()
        talk.hidden()
    }

    private fun button() {
        talk.headset.began = false
        // ("Send" needs no microphone.)
        if (allowed(this) || talk.state == Talk.State.Held && talk.soFar.isNotEmpty()) talk.big()
        else microphone.launch(Manifest.permission.RECORD_AUDIO)
    }

    /** Whoever holds a locked phone may ask, but not allow. */
    private fun allow(ask: Ask) = unlocking { talk.answer(ask, true) }

    /** To talk, where that needs it. (But what's still being answered, or was begun, isn't dropped for it.) */
    private fun unlock() {
        val asked = talk.called != null
        talk.called = null
        unlocking { if (asked || talk.state == Talk.State.Idle) listen() }
    }

    private fun unlocking(then: () -> Unit) {
        getSystemService(KeyguardManager::class.java).requestDismissKeyguard(this, object : KeyguardManager.KeyguardDismissCallback() {
            override fun onDismissSucceeded() = go()
            // (Not locked.)
            override fun onDismissError() = go()

            private fun go() {
                locked = talk.locked()
                if (!locked) then()
            }
        })
    }

    private fun listen() {
        if (allowed(this)) talk.listen()
        else microphone.launch(Manifest.permission.RECORD_AUDIO)
    }
}

fun allowed(context: Context) = context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
