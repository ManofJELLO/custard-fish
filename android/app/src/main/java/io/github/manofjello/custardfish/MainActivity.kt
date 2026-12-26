package io.github.manofjello.custardfish

import android.Manifest
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import java.io.File

class MainActivity : ComponentActivity() {
    private val talk get() = (application as App).talk
    private var locked by mutableStateOf(false)

    private val microphone = registerForActivityResult(ActivityResultContracts.RequestPermission()) { if (it) talk.listen() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { Screen(talk, locked, ::button) }
        trial(intent)
    }

    /** From `adb`, in the trial build: compare recordings, or hear one at the next question. */
    private fun trial(intent: Intent) {
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        if (intent.getBooleanExtra("compare", false)) Compare(application as App).start()
        intent.getStringExtra("clip")?.let { talk.clip = File(File(filesDir, "clips"), File(it).name) }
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

    override fun onStop() {
        super.onStop()
        // Out of sight, it doesn't listen; it may finish what it's saying.
        if (talk.state == Talk.State.Opening || talk.state == Talk.State.Listening) talk.stop()
    }

    private fun button() = if (talk.state == Talk.State.Idle) listen() else talk.stop()

    private fun listen() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) talk.listen()
        else microphone.launch(Manifest.permission.RECORD_AUDIO)
    }
}

@Composable
private fun Screen(talk: Talk, locked: Boolean, press: () -> Unit) {
    val context = LocalContext.current
    MaterialTheme(if (isSystemInDarkTheme()) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)) {
        Surface(Modifier.fillMaxSize()) {
            Column(Modifier.safeDrawingPadding().padding(20.dp), Arrangement.spacedBy(12.dp)) {
                Text(talk.link, style = MaterialTheme.typography.labelMedium)
                // Whoever holds a locked phone sees only what's just been said.
                val turns = if (locked) talk.turns.takeLast(1) else talk.turns
                LazyColumn(Modifier.weight(1f).fillMaxWidth(), reverseLayout = true, verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    items(turns.reversed()) {
                        Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(4.dp)) {
                            Text(it.question, color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.titleMedium)
                            Text(it.answer, style = MaterialTheme.typography.bodyLarge)
                            Text(it.times, style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }
                Text(talk.soFar.ifEmpty { talk.problem }, Modifier.fillMaxWidth().height(72.dp), style = MaterialTheme.typography.titleMedium)
                Button(press, Modifier.fillMaxWidth().height(88.dp)) { Text(talk.state.says, style = MaterialTheme.typography.titleLarge) }
            }
        }
    }
}
