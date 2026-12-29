package io.github.manofjello.custardfish

import android.os.SystemClock
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.isImeVisible
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** The conversation, as the computer's popup has it, and three buttons that are always in the same places. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TalkPage(talk: Talk, locked: Boolean, press: () -> Unit, unlock: () -> Unit, allow: (Ask) -> Unit, scan: () -> Unit, settings: () -> Unit) {
    val look = LocalLook.current
    val gap = look.gap.dp
    // Until it's unlocked there's nothing to read and nothing to ask.
    val shut = locked && !talk.whileLocked
    var typed by rememberSaveable { mutableStateOf("") }
    val focus = LocalFocusManager.current
    // The keyboard needs the room; it's there because they tapped the field.
    val typing = WindowInsets.isImeVisible && talk.paired
    val send = {
        talk.type(typed)
        typed = ""
        focus.clearFocus()
    }
    // The cursor stays in the field when only the keyboard is closed, and what's said shows there.
    LaunchedEffect(talk.hears) { if (talk.hears) focus.clearFocus() }
    Column(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 20.dp, vertical = 12.dp)) {
        Row(Modifier.fillMaxWidth().height(40.dp), Arrangement.spacedBy(gap), Alignment.CenterVertically) {
            val live = talk.hears || talk.asks.isNotEmpty()
            Dots(if (shut && talk.paired) tr("LOCKED") else talk.says, if (live) look.accentText else look.text, 9)
            Spacer(Modifier.weight(1f))
            New(!locked && talk.turns.isNotEmpty(), talk::beginNew)
            Push(tr("Settings"), Modifier.width(48.dp).height(40.dp), on = !locked, icon = Icon.SETTINGS, act = settings)
        }
        Spacer(Modifier.height(10.dp))
        // One place for both, two lines high: what's wrong counts for more than which computer it is.
        val wrong = talk.problem.isNotEmpty()
        val polite = Modifier.fillMaxWidth().semantics { liveRegion = LiveRegionMode.Polite }
        Words(if (shut) where(talk) else talk.hint.ifEmpty { where(talk) }, polite, 12.sp, if (wrong && !shut) look.accentText else look.dim, most = 2, least = 2)
        Spacer(Modifier.height(8.dp))
        if (!talk.paired) return@Column Unpaired(scan)
        if (!typing) {
            val well = if (look.well.fill == 0u) 0.dp else 8.dp
            Box(Modifier.fillMaxWidth().height(76.dp).drawn(look.well, look).padding(well)) {
                Visualiser(talk.bars, talk.doing, Modifier.fillMaxSize())
            }
            Spacer(Modifier.height(gap))
        }
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (shut) return@Box
            // Whoever holds a locked phone sees only what was asked on it last.
            val turns = if (locked) listOfNotNull(talk.latest) else talk.turns
            val ask = talk.asks.firstOrNull()
            Conversation(turns, Modifier.alpha(if (ask == null) 1f else 0f))
            // Over the conversation, where there's nothing to tap: nothing moves for it.
            ask?.let { Permission(it, allow) { talk.answer(it, false) } }
        }
        Spacer(Modifier.height(14.dp))
        Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(gap), Alignment.CenterVertically) {
            if (shut) Spacer(Modifier.height(56.dp))
            else Field(if (talk.hears || talk.state == Talk.State.Held && talk.soFar.isNotEmpty()) talk.soFar else null, typed, Modifier.weight(1f), { typed = it }, send)
            if (typing) Push(tr("Send"), Modifier.size(56.dp), Kind.Main, typed.isNotBlank(), icon = Icon.SEND, act = send)
        }
        if (typing) return@Column
        Spacer(Modifier.height(gap))
        // Always the same three in the same places.
        val held = talk.hushed || talk.state == Talk.State.Held
        val sends = talk.hears || talk.state == Talk.State.Held && talk.soFar.isNotEmpty()
        Row(Modifier.fillMaxWidth().height(64.dp), Arrangement.spacedBy(gap)) {
            val on = talk.state != Talk.State.Idle
            val small = Modifier.width(64.dp).fillMaxHeight()
            Push(
                if (held) tr("Continue") else tr("Pause"),
                small,
                on = on && !(shut && talk.state == Talk.State.Held),
                touches = touches(talk) { talk.state == Talk.State.Held },
                icon = if (held) Icon.GO_ON else Icon.PAUSE,
                act = talk::pause,
            )
            Push(
                if (shut) tr("Unlock to talk") else if (sends) tr("Send") else tr("Tap to talk"),
                Modifier.weight(1f).fillMaxHeight(),
                if (sends && !shut) Kind.Main else Kind.Talk,
                shut || talk.state != Talk.State.Thinking,
                16.sp,
                touches(talk) { talk.state != Talk.State.Held || talk.soFar.isEmpty() },
                act = if (shut) unlock else press,
            )
            Push(tr("Stop"), small, on = on, icon = Icon.STOP, act = talk::stop)
        }
        Spacer(Modifier.height(6.dp))
    }
}

/** Which computer, and how it's reached. */
private fun where(talk: Talk) = when {
    !talk.paired -> tr("No computer connected")
    !talk.online -> tr("This phone is offline")
    talk.line == Talk.Line.NotPaired -> talk.computer
    else -> talk.computer + " · " + when (talk.line) {
        Talk.Line.NotPaired -> ""
        Talk.Line.Refused -> tr("doesn't know this phone")
        Talk.Line.Unreachable -> tr("asleep or off")
        Talk.Line.Off -> tr("not connected")
        Talk.Line.Connecting -> tr("connecting…")
        Talk.Line.Directly -> tr("connected")
        Talk.Line.Relayed -> tr("connected, by relay")
    }
}

/** Begins a new conversation, at the second tap: the old one goes. */
@Composable
private fun New(on: Boolean, begin: () -> Unit) {
    var sure by remember { mutableStateOf(false) }
    LaunchedEffect(sure) {
        kotlinx.coroutines.delay(3000)
        sure = false
    }
    val says = if (sure) tr("Tap again to begin a new conversation") else tr("New conversation")
    Push(if (sure) tr("Sure?") else tr("New"), Modifier.width(72.dp).height(40.dp), size = 11.sp, on = on, says = says) {
        if (sure) begin()
        sure = !sure
    }
}

@Composable
private fun Unpaired(scan: () -> Unit) {
    val look = LocalLook.current
    Spacer(Modifier.height(24.dp))
    Column(Modifier.fillMaxWidth().drawn(look.card, look).padding(20.dp), Arrangement.spacedBy(16.dp)) {
        Words(tr("Connect your computer"), size = 20.sp, bold = true)
        Words(tr("1. On the computer, right-click Custard Fish's icon and choose “{item}”.", "item" to tr("Connect a phone…")))
        Words(tr("2. Scan the code it shows."))
        Words(tr("What you ask here goes to your own computer, encrypted, and nowhere else but to its assistant."), size = 13.sp, color = look.dim)
        Push(tr("Scan the code"), Modifier.fillMaxWidth().height(60.dp), Kind.Main, size = 15.sp, act = scan)
    }
}

@Composable
private fun Conversation(turns: List<Turn>, modifier: Modifier) {
    val look = LocalLook.current
    val list = rememberLazyListState()
    // Follows new text only while they're at the end: scrolled up to read, it stays still.
    var follows by remember { mutableStateOf(true) }
    // (Only a scroll of theirs comes by here, not the one below.)
    val theirs = remember {
        object : NestedScrollConnection {
            override fun onPostScroll(consumed: Offset, available: Offset, source: NestedScrollSource): Offset {
                follows = !list.canScrollForward
                return Offset.Zero
            }
        }
    }
    // They've asked something here: to where its answer goes. (Asked elsewhere, what they're reading stays.)
    val last = turns.lastOrNull()
    LaunchedEffect(last?.id) { if (last?.id != null) follows = true }
    LaunchedEffect(last, last?.answer, last?.over, list.layoutInfo.viewportSize) {
        if (follows && turns.isNotEmpty()) list.scrollToItem(turns.lastIndex, Int.MAX_VALUE)
    }
    // How much is out of sight below (only the last one's end is known; before that it's enough to say "more").
    val below = {
        val at = list.layoutInfo
        val end = at.visibleItemsInfo.lastOrNull()
        when {
            end == null || !list.canScrollForward -> 0f
            end.index < at.totalItemsCount - 1 -> Float.MAX_VALUE
            else -> (end.offset + end.size + at.afterContentPadding - at.viewportEndOffset).toFloat()
        }
    }
    val above = { if (list.firstVisibleItemIndex > 0) Float.MAX_VALUE else list.firstVisibleItemScrollOffset.toFloat() }
    SelectionContainer(modifier.nestedScroll(theirs).fading(above, below)) {
        LazyColumn(Modifier.fillMaxSize(), list, PaddingValues(bottom = 4.dp), verticalArrangement = Arrangement.spacedBy(18.dp)) {
            // (With a key it stays where it is when the oldest one goes.)
            items(turns, key = { it.place }) {
                Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(6.dp)) {
                    Words("› ${it.question}", Modifier.fillMaxWidth(), 14.sp, look.dim, direction = TextDirection.Content)
                    Words(it.answer.trim().ifEmpty { if (it.over) "—" else "…" }, Modifier.fillMaxWidth(), 16.sp, direction = TextDirection.Content)
                }
            }
        }
    }
}

/** What's being said shows here, and here they can type instead. It keeps its size: two lines. */
@Composable
private fun Field(said: String?, typed: String, modifier: Modifier, change: (String) -> Unit, send: () -> Unit) {
    val look = LocalLook.current
    var focused by remember { mutableStateOf(false) }
    val shape = if (focused) look.fieldTyping else look.field
    val text = style(15.sp, look.text)
    // (Two lines of the size they've set on the phone.)
    val tall = with(LocalDensity.current) { (text.lineHeight * 2).toDp() } + 24.dp
    BasicTextField(
        typed,
        change,
        modifier.height(tall).onFocusChanged { focused = it.isFocused }.drawn(shape, look),
        textStyle = text,
        keyboardOptions = KeyboardOptions(KeyboardCapitalization.Sentences, imeAction = ImeAction.Send),
        keyboardActions = KeyboardActions(onSend = { send() }),
        cursorBrush = SolidColor(ink(look.accent)),
    ) { field ->
        Box(Modifier.padding(horizontal = 18.dp, vertical = 10.dp).clipToBounds(), Alignment.CenterStart) {
            // (What they had begun to type is there again afterwards.)
            val saying = said != null && !focused
            if (saying) {
                // The newest words, when there are more than fit.
                val scroll = remember { ScrollState(Int.MAX_VALUE) }
                LaunchedEffect(said, scroll.maxValue) { scroll.scrollTo(scroll.maxValue) }
                Words(said.orEmpty(), Modifier.fillMaxWidth().verticalScroll(scroll, enabled = false), direction = TextDirection.Content)
            } else if (typed.isEmpty()) {
                Words(tr("Ask anything…"), color = look.faint)
            }
            Box(Modifier.alpha(if (saying) 0f else 1f)) { field() }
        }
    }
}

/** What the computer wants to do, all of it, and the two answers. */
@Composable
private fun Permission(ask: Ask, allow: (Ask) -> Unit, deny: () -> Unit) {
    val look = LocalLook.current
    // Not for a finger that was on its way to something else.
    val meant = { answer: () -> Unit -> if (SystemClock.elapsedRealtime() - ask.since > 700) answer() }
    // (Up from the field, which is nearer to the text than a shadow is long.)
    Column(Modifier.fillMaxSize().padding(bottom = 10.dp).drawn(look.card, look).padding(16.dp), Arrangement.spacedBy(10.dp)) {
        Words(ask.question, size = 17.sp, bold = true, most = 2)
        // (Another one's text begins at its top.)
        val scroll = remember(ask) { ScrollState(0) }
        // What's below the edge may be the part that matters. (Before it's laid out, its length is unknown.)
        var read by remember(ask) { mutableStateOf(false) }
        if (scroll.maxValue != Int.MAX_VALUE && !scroll.canScrollForward) SideEffect { read = true }
        Words(ask.detail, Modifier.weight(1f).fillMaxWidth().fading(scroll).verticalScroll(scroll), 14.sp, direction = TextDirection.Ltr)
        val more = if (!ask.whole) tr("That isn't all of it. You can allow it on your computer.") else if (!read) tr("There's more: scroll down to allow it.") else ""
        Words(more, Modifier.fillMaxWidth(), 12.sp, look.accentText, most = 1)
        Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(LocalLook.current.gap.dp)) {
            Push(tr("Deny"), Modifier.weight(1f).height(52.dp)) { meant(deny) }
            Push(tr("Allow once"), Modifier.weight(1f).height(52.dp), Kind.Main, ask.whole && read) { meant { allow(ask) } }
        }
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
