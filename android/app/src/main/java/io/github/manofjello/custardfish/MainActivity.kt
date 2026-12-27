package io.github.manofjello.custardfish

import android.Manifest
import android.app.KeyguardManager
import android.content.Context
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import java.io.File

class MainActivity : ComponentActivity() {
    private val talk get() = (application as App).talk
    private var locked by mutableStateOf(false)

    private val microphone = registerForActivityResult(ActivityResultContracts.RequestPermission()) { if (it) talk.listen() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { Screen(talk, locked, ::button, ::allow) }
        trial(intent)
    }

    /** From `adb`, in the trial build: compare recordings, or hear some at the next questions. */
    private fun trial(intent: Intent) {
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        if (intent.getBooleanExtra("compare", false)) Compare(application as App).start()
        talk.showVoices = intent.getBooleanExtra("voices", false)
        Trial.quiet = intent.getBooleanExtra("quiet", false)
        intent.getStringExtra("pick")?.let { id -> talk.computerVoices.find { it.id == id }?.let(talk::pick) ?: talk.pick(id) }
        intent.getStringExtra("clip")?.let { names -> talk.clips = names.split(",").map { File(File(filesDir, "clips"), File(it).name) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        trial(intent)
    }

    override fun onResume() {
        super.onResume()
        locked = talk.locked()
        talk.connect()
        if (talk.called != null) listen()
    }

    override fun onStart() {
        super.onStart()
        talk.windows += 1
    }

    override fun onStop() {
        super.onStop()
        // The held power button opens another window than the icon does, and
        // that one is listening by the time this one goes.
        talk.windows -= 1
        // (Nor when Android makes this one anew, as it did when the phone was turned.)
        if (talk.windows > 0 || isChangingConfigurations) return
        // Out of sight, it doesn't listen; it may finish what it's saying.
        if (talk.hears) if (talk.soFar.isEmpty() && !talk.keepsGoing) talk.stop() else talk.pause()
        talk.hidden()
    }

    private fun button() {
        if (allowed(this)) talk.big()
        else microphone.launch(Manifest.permission.RECORD_AUDIO)
    }

    /** Whoever holds a locked phone may ask, but not allow. */
    private fun allow(ask: Ask) {
        getSystemService(KeyguardManager::class.java).requestDismissKeyguard(this, object : KeyguardManager.KeyguardDismissCallback() {
            override fun onDismissSucceeded() {
                locked = talk.locked()
                if (!locked) talk.answer(ask, true)
            }
            // (Not locked.)
            override fun onDismissError() {
                if (!talk.locked()) talk.answer(ask, true)
            }
        })
    }

    private fun listen() {
        if (allowed(this)) talk.listen()
        else microphone.launch(Manifest.permission.RECORD_AUDIO)
    }
}

private fun allowed(context: Context) = context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

@Composable
private fun Screen(talk: Talk, locked: Boolean, press: () -> Unit, allow: (Ask) -> Unit) {
    val context = LocalContext.current
    // Else the phone sleeps while they think, and that pauses the question.
    val view = LocalView.current
    val awake = talk.hears || talk.keepsGoing && !talk.hushed && (talk.state == Talk.State.Thinking || talk.state == Talk.State.Speaking)
    SideEffect { view.keepScreenOn = awake }
    MaterialTheme(if (isSystemInDarkTheme()) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)) {
        Surface(Modifier.fillMaxSize()) {
            Column(Modifier.safeDrawingPadding().padding(20.dp), Arrangement.spacedBy(12.dp)) {
                Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween, Alignment.CenterVertically) {
                    Text(talk.link, Modifier.weight(1f), style = MaterialTheme.typography.labelMedium)
                    if (!locked) TextButton({ talk.showVoices = !talk.showVoices }) { Text(if (talk.showVoices) "Back" else "Voices") }
                }
                if (talk.showVoices) return@Column Voices(talk)
                Choice("Send when I go quiet", talk.sendsItself, talk::sendItself)
                Choice("Listen again after each answer", talk.keepsGoing, talk::keepGoing)
                // Whoever holds a locked phone sees only what's just been said.
                val turns = if (locked) talk.turns.takeLast(1) else talk.turns
                Box(Modifier.weight(1f).fillMaxWidth()) {
                    LazyColumn(Modifier.fillMaxSize().alpha(if (talk.asks.isEmpty()) 1f else 0f), reverseLayout = true, verticalArrangement = Arrangement.spacedBy(16.dp)) {
                        items(turns.reversed()) {
                            Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) {
                                Text(it.question, color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.titleMedium)
                                Text(it.answer, style = MaterialTheme.typography.bodyLarge)
                                Text(it.times, style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }
                    // Over the conversation, where there's nothing to tap: nothing moves for it.
                    talk.asks.firstOrNull()?.let { Permission(it, allow) { talk.answer(it, false) } }
                }
                Text(talk.says, Modifier.fillMaxWidth(), color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.labelLarge, maxLines = 1)
                Text(talk.soFar.ifEmpty { talk.problem }, Modifier.fillMaxWidth().height(72.dp), style = MaterialTheme.typography.titleMedium)
                // Always the same three in the same places.
                val held = talk.hushed || talk.state == Talk.State.Held
                val send = talk.hears || talk.state == Talk.State.Held && talk.soFar.isNotEmpty()
                Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp)) {
                    val on = talk.state != Talk.State.Idle
                    val go = Modifier.weight(1f).height(64.dp)
                    OutlinedButton(talk::pause, go, on, interactionSource = touches(talk) { talk.state == Talk.State.Held }) {
                        Text(if (held) "Continue" else "Pause", style = MaterialTheme.typography.titleMedium)
                    }
                    OutlinedButton(talk::stop, go, on) { Text("Stop", style = MaterialTheme.typography.titleMedium) }
                }
                Button(press, Modifier.fillMaxWidth().height(88.dp), talk.state != Talk.State.Thinking, interactionSource = touches(talk) { talk.state != Talk.State.Held || talk.soFar.isEmpty() }) {
                    Text(if (send) "Send" else "Tap to talk", style = MaterialTheme.typography.titleLarge)
                }
            }
        }
    }
}

/** What the computer wants to do, all of it, and the two answers. */
@Composable
private fun Permission(ask: Ask, allow: (Ask) -> Unit, deny: () -> Unit) {
    // Not for a finger that was on its way to something else.
    val meant = { answer: () -> Unit -> if (SystemClock.elapsedRealtime() - ask.since > 700) answer() }
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.surfaceContainerHigh, shape = MaterialTheme.shapes.large) {
        Column(Modifier.padding(16.dp), Arrangement.spacedBy(12.dp)) {
            Text("May I ${ask.action}?", style = MaterialTheme.typography.titleLarge)
            // (Another one's text begins at its top.)
            val scroll = remember(ask) { ScrollState(0) }
            // What's below the edge may be the part that matters. (Before it's laid out, its length is unknown.)
            var read by remember(ask) { mutableStateOf(false) }
            if (scroll.maxValue != Int.MAX_VALUE && !scroll.canScrollForward) SideEffect { read = true }
            Text(ask.detail, Modifier.weight(1f).fillMaxWidth().verticalScroll(scroll), style = MaterialTheme.typography.bodyLarge, fontFamily = FontFamily.Monospace)
            val more = if (!ask.whole) "That isn't all of it. You can allow it on your computer." else if (!read) "There's more: scroll down to allow it." else ""
            Text(more, Modifier.fillMaxWidth(), maxLines = 1, style = MaterialTheme.typography.labelLarge)
            Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp)) {
                OutlinedButton({ meant(deny) }, Modifier.weight(1f).height(56.dp)) { Text("Deny") }
                Button({ meant { allow(ask) } }, Modifier.weight(1f).height(56.dp), ask.whole && read) { Text("Allow once") }
            }
        }
    }
}

@Composable
private fun Choice(name: String, on: Boolean, change: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().toggleable(on, role = Role.Switch, onValueChange = change), Arrangement.SpaceBetween, Alignment.CenterVertically) {
        Text(name, style = MaterialTheme.typography.bodyLarge)
        Switch(on, null)
    }
}

/** Opens the microphone as soon as a finger is on a button that will listen, as `listens` says. */
@Composable
private fun touches(talk: Talk, listens: () -> Boolean): MutableInteractionSource {
    val context = LocalContext.current
    val touches = remember { MutableInteractionSource() }
    LaunchedEffect(touches) {
        touches.interactions.collect {
            if (it is PressInteraction.Press && listens() && allowed(context)) talk.press()
            if (it is PressInteraction.Cancel) talk.unpress()
        }
    }
    return touches
}

/** Tap one to hear it, and to have it from then on. */
@Composable
private fun Voices(talk: Talk) {
    Column {
        LazyColumn(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            item { Text("This phone's voices: the quickest, and nothing to send", style = MaterialTheme.typography.titleMedium) }
            itemsIndexed(talk.voices()) { i, name ->
                VoiceRow("Voice ${i + 1}  (${name.removeSuffix("-local")})", name == talk.voice, false) { talk.pick(name) }
            }
            item { Text("Your computer's voices", style = MaterialTheme.typography.titleMedium) }
            items(talk.computerVoices) { VoiceRow(it.name, it.id == talk.voice, talk.sampling) { talk.pick(it) } }
        }
        Text(talk.problem, Modifier.fillMaxWidth().height(48.dp), style = MaterialTheme.typography.titleSmall)
    }
}

@Composable
private fun VoiceRow(name: String, picked: Boolean, waiting: Boolean, pick: () -> Unit) {
    TextButton(pick, Modifier.fillMaxWidth()) {
        Text(name + if (picked) "  ✓" + if (waiting) "  …" else "" else "", Modifier.fillMaxWidth())
    }
}
