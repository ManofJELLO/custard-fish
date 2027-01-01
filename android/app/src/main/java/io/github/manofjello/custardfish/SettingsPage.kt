package io.github.manofjello.custardfish

import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.fsc_phone.Style

@Composable
fun Header(title: String, back: () -> Unit) = Row(Modifier.fillMaxWidth().height(40.dp), Arrangement.SpaceBetween, Alignment.CenterVertically) {
    val look = LocalLook.current
    Dots(title, look.text, 9)
    Push(tr("Back"), Modifier.width(104.dp).height(36.dp), size = 11.sp, act = back)
}

@Composable
private fun Card(title: String, inside: @Composable () -> Unit) {
    val look = LocalLook.current
    Column(Modifier.fillMaxWidth().drawn(look.card, look).padding(horizontal = 18.dp, vertical = 16.dp)) {
        Words(title, size = 17.sp, bold = true)
        Spacer(Modifier.height(6.dp))
        inside()
    }
}

/** Everything they can choose. It counts at once. */
@Composable
fun SettingsPage(talk: Talk, looks: Looks, scan: () -> Unit, licences: () -> Unit, back: () -> Unit) {
    val look = LocalLook.current
    // Nothing on the other pages stops a voice's sample.
    DisposableEffect(Unit) { onDispose(talk::enough) }
    Column(Modifier.fillMaxSize().safeDrawingPadding().padding(top = 12.dp)) {
        Box(Modifier.padding(horizontal = 20.dp)) { Header(tr("SETTINGS"), back) }
        Spacer(Modifier.height(8.dp))
        // What a voice did wrong, in a place of its own: nothing moves for it.
        Words(talk.problem, Modifier.fillMaxWidth().padding(horizontal = 20.dp), 12.sp, look.accentText, most = 1)
        val scroll = rememberScrollState()
        Column(
            Modifier.weight(1f).fillMaxWidth().fading(scroll).verticalScroll(scroll).padding(20.dp),
            Arrangement.spacedBy(look.gapCards.dp),
        ) {
            Card(tr("Your computer")) {
                Words(if (talk.paired) talk.computer else tr("None connected"), size = 15.sp)
                Spacer(Modifier.height(12.dp))
                Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(look.gap.dp)) {
                    Push(tr("Scan a code"), Modifier.weight(1f).height(48.dp), size = 12.sp, act = scan)
                    Forget(Modifier.weight(1f).height(48.dp), talk.paired, talk::unpair)
                }
            }
            Card(tr("Talking")) {
                Choice(tr("Send when I go quiet"), tr("Off: only when you tap Send."), talk.sendsItself, talk::sendItself)
                Choice(tr("Keep listening"), tr("After each answer it listens again, until you pause."), talk.keepsGoing, talk::keepGoing)
                Choice(tr("Talk while locked"), tr("Anyone who has this phone can ask then. Off: unlock it first."), talk.whileLocked, talk::talkWhileLocked)
                Choice(tr("Read out typed questions' answers"), "", talk.saysTyped, talk::sayTyped)
                Choice(
                    tr("Let my computer hear me"),
                    when {
                        !talk.computerCan -> tr("Your computer needs a newer Custard Fish for this.")
                        talk.phoneMay -> tr("This phone doesn't have your language yet, so your computer hears you.")
                        !talk.phoneCan -> tr("This phone can't hear your language by itself, so your computer does.")
                        else -> tr("Better with names and in noise. Your voice is sent to it then, and only to it.")
                    },
                    talk.computerHears, talk::letComputerHear, talk.phoneCan && (talk.computerCan || talk.computerHears), lines = 2,
                )
                Push(tr("Get my language for this phone"), Modifier.fillMaxWidth().padding(vertical = 6.dp).height(48.dp), on = talk.phoneMay, size = 12.sp, lines = 2, act = talk::getLanguage)
                Choice(tr("Listen with my headset"), tr("Off: this phone's microphone, unless you begin with the headset's button."), talk.headset.always, talk.headset::use)
            }
            Card(tr("Language")) {
                val own = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU
                Words(Texts.locale.run { getDisplayName(this).replaceFirstChar { it.titlecase(this) } })
                val note = if (own) tr("This phone's language, or another just for this app.") else tr("This phone's language. From Android 13 on, this app can have its own.")
                Words(note, size = 12.sp, color = look.dim)
                Spacer(Modifier.height(12.dp))
                val context = LocalContext.current
                Push(tr("Change it"), Modifier.fillMaxWidth().height(48.dp), on = own, size = 12.sp) {
                    // (Not every phone has that page.)
                    runCatching { context.startActivity(Intent(Settings.ACTION_APP_LOCALE_SETTINGS, Uri.fromParts("package", context.packageName, null))) }
                        .onFailure { context.startActivity(Intent(Settings.ACTION_LOCALE_SETTINGS)) }
                }
            }
            Card(tr("Looks")) {
                val names = listOf(Style.ORIGINAL to tr("Original"), Style.NEUMORPHIC to tr("Neumorphic"), Style.NEUBRUTALISM to tr("Neubrutalism"), Style.ACRYLIC to tr("Acrylic"))
                Spacer(Modifier.height(6.dp))
                for (two in names.chunked(2)) {
                    Row(Modifier.fillMaxWidth().padding(bottom = look.gap.dp), Arrangement.spacedBy(look.gap.dp)) {
                        for ((style, name) in two) Pick(name, looks.style == style, Modifier.weight(1f)) { looks.pick(style) }
                    }
                }
                Choice(tr("This phone's colours"), tr("The accent comes from your wallpaper, in place of red."), looks.phones, looks::usePhones)
            }
            Card(tr("Voice")) {
                Words(tr("This phone's are the quickest, and nothing is sent for them. Tap one to hear it."), size = 12.sp, color = look.dim)
                Spacer(Modifier.height(12.dp))
                for ((row, two) in talk.voices.chunked(2).withIndex()) {
                    Row(Modifier.fillMaxWidth().padding(bottom = look.gap.dp), Arrangement.spacedBy(look.gap.dp)) {
                        for ((i, name) in two.withIndex()) Pick(tr("Voice {n}", "n" to "${row * 2 + i + 1}"), talk.voice == name, Modifier.weight(1f), sign = if (talk.trying == name) Icon.STOP else null) { if (talk.trying == name) talk.enough() else talk.pick(name) }
                        if (two.size == 1) Spacer(Modifier.weight(1f))
                    }
                }
                Spacer(Modifier.height(6.dp))
                if (talk.voiceless) Words(tr("This phone has no voice for your language. Add one in Android's text-to-speech settings."), size = 13.sp)
                val theirs = when {
                    talk.computerVoices.isNotEmpty() -> tr("Your computer's:")
                    talk.line == Talk.Line.Directly || talk.line == Talk.Line.Relayed -> tr("Your computer has no voice for your language.")
                    else -> tr("Your computer's voices show here while it's connected.")
                }
                Words(theirs, size = 12.sp, color = look.dim)
                Spacer(Modifier.height(12.dp))
                for (two in talk.computerVoices.chunked(2)) {
                    Row(Modifier.fillMaxWidth().padding(bottom = look.gap.dp), Arrangement.spacedBy(look.gap.dp)) {
                        for (v in two) {
                            val picked = talk.voice == v.id
                            val sign = if (talk.trying != v.id) null else if (talk.sampling) Icon.WAIT else Icon.STOP
                            Pick(v.name, picked, Modifier.weight(1f), 58.dp, 2, sign) { if (talk.trying == v.id) talk.enough() else talk.pick(v) }
                        }
                        if (two.size == 1) Spacer(Modifier.weight(1f))
                    }
                }
            }
            Card(tr("About")) {
                val context = LocalContext.current
                // (There may be no browser.)
                fun open(page: String) = runCatching { context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(PROJECT + page))) }
                Words(tr("Version {v}", "v" to BuildConfig.VERSION_NAME))
                Spacer(Modifier.height(12.dp))
                Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(look.gap.dp)) {
                    Push(tr("Privacy"), Modifier.weight(1f).height(48.dp), size = 12.sp) { open("/blob/main/docs/PRIVACY.md") }
                    Push(tr("Source code"), Modifier.weight(1f).height(48.dp), size = 12.sp) { open("") }
                }
                Spacer(Modifier.height(look.gap.dp))
                Push(tr("Licences"), Modifier.fillMaxWidth().height(48.dp), size = 12.sp, act = licences)
            }
        }
    }
}

private const val PROJECT = "https://github.com/ManofJELLO/custard-fish"

/** Whose work is in the app, and on what terms. */
@Composable
fun LicencesPage(back: () -> Unit) {
    val context = LocalContext.current
    val parts = remember { context.assets.open("licences.txt").bufferedReader().readText().split("\n\n\n") }
    Column(Modifier.fillMaxSize().safeDrawingPadding().padding(top = 12.dp)) {
        Box(Modifier.padding(horizontal = 20.dp)) { Header(tr("Licences").uppercase(Texts.locale), back) }
        Spacer(Modifier.height(8.dp))
        val list = rememberLazyListState()
        val far = { on: Boolean -> if (on) 1000f else 0f }
        LazyColumn(Modifier.weight(1f).fillMaxWidth().fading({ far(list.canScrollBackward) }, { far(list.canScrollForward) }), list, contentPadding = PaddingValues(20.dp), verticalArrangement = Arrangement.spacedBy(24.dp)) {
            items(parts) { Words(it, Modifier.fillMaxWidth(), 11.sp, direction = TextDirection.Ltr) }
        }
    }
}

/** At the second tap: it takes a new code to undo. */
@Composable
private fun Forget(modifier: Modifier, on: Boolean, forget: () -> Unit) {
    var sure by remember { mutableStateOf(false) }
    LaunchedEffect(sure) {
        kotlinx.coroutines.delay(3000)
        sure = false
    }
    Push(if (sure) tr("Sure?") else tr("Forget it"), modifier, on = on, size = 12.sp) {
        if (sure) forget()
        sure = !sure
    }
}
