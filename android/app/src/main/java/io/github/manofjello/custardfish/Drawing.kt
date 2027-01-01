package io.github.manofjello.custardfish

import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.RuntimeShader
import android.graphics.Typeface
import android.os.Build
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.absoluteOffset
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.asComposePath
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalFontFamilyResolver
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.cos
import kotlinx.coroutines.delay
import uniffi.fsc_phone.Bars
import uniffi.fsc_phone.Doing
import uniffi.fsc_phone.Look
import uniffi.fsc_phone.Shape
import uniffi.fsc_phone.dots
import uniffi.fsc_phone.draws
import uniffi.fsc_phone.shader

// How everything is drawn. What it looks like is the Rust core's part (`Look`).

val LocalLook = staticCompositionLocalOf<Look> { error("no look") }
val LocalFont = staticCompositionLocalOf<FontFamily> { FontFamily.Monospace }

/** One of a `Look`'s colours. */
fun ink(c: UInt) = Color(c.toLong())

/** The soft shapes' shader, which older phones can't run: they get flat ones, as a computer without it does. */
private val soft = if (Build.VERSION.SDK_INT >= 33) Soft() else null

@androidx.annotation.RequiresApi(33)
private class Soft {
    private val shader = RuntimeShader(shader())
    private val paint = Paint()

    private fun color(name: String, c: UInt) {
        val i = ink(c)
        shader.setFloatUniform(name, i.red * i.alpha, i.green * i.alpha, i.blue * i.alpha, i.alpha)
    }

    fun draw(scope: DrawScope, s: Shape, ground: UInt) = with(scope) {
        val offset = s.offset.dp.toPx()
        val blur = s.blur.dp.toPx().coerceAtLeast(1f)
        val room = if (s.sunk) 0f else offset + blur * 3
        shader.setFloatUniform("shape", 0f, 0f, size.width, size.height)
        shader.setFloatUniform("radius", s.radius.dp.toPx())
        shader.setFloatUniform("offset", offset)
        shader.setFloatUniform("blur", blur)
        shader.setFloatUniform("sunk", if (s.sunk) 1f else 0f)
        shader.setFloatUniform("convex", s.convex)
        shader.setFloatUniform("framed", 0f)
        shader.setFloatUniform("glass", if (s.glass) 1f else 0f)
        shader.setFloatUniform("outside", if (s.glass) 1f else 0f)
        color("fill", s.fill)
        color("dark", s.dark)
        color("light", s.light)
        color("ground", ground)
        // (Set anew: a paint keeps the shader as it was.)
        paint.shader = shader
        drawIntoCanvas { it.nativeCanvas.drawRect(-room, -room, size.width + room, size.height + room, paint) }
    }
}

fun Modifier.drawn(s: Shape, look: Look) = drawBehind {
    val move = s.shift.dp.toPx()
    val round = CornerRadius(minOf(s.radius.dp.toPx(), size.minDimension / 2))
    if (s.soft && soft != null) {
        soft.draw(this, s, look.ground)
    } else {
        val drop = s.drop.dp.toPx()
        if (drop > 0) drawRoundRect(ink(s.edge), Offset(drop, drop), size, round)
        drawRoundRect(ink(s.fill), Offset(move, move), size, round)
    }
    val width = s.edgeWidth.dp.toPx()
    val edge = if (width > 0) ink(s.edge) else if (s.soft && soft == null) ink(look.text).copy(alpha = 0.12f) else return@drawBehind
    val w = if (width > 0) width else 1.dp.toPx()
    val inner = Size(size.width - w, size.height - w)
    drawRoundRect(edge, Offset(move + w / 2, move + w / 2), inner, CornerRadius((round.x - w / 2).coerceAtLeast(0f)), Stroke(w))
}

@Composable
fun Words(
    text: String,
    modifier: Modifier = Modifier,
    size: TextUnit = 15.sp,
    color: UInt = LocalLook.current.text,
    bold: Boolean = false,
    align: TextAlign = TextAlign.Start,
    most: Int = Int.MAX_VALUE,
    /** Room for so many lines, whatever it says: nothing moves for it. */
    least: Int = 1,
    /** As the page goes, or, for what isn't the app's own, `Content`: as its own letters go. */
    direction: TextDirection = TextDirection.Unspecified,
) = BasicText(text, modifier, style(size, color, bold, align).copy(textDirection = direction), overflow = TextOverflow.Ellipsis, maxLines = most, minLines = least)

@Composable
fun style(size: TextUnit, color: UInt, bold: Boolean = false, align: TextAlign = TextAlign.Start) = TextStyle(
    color = ink(color),
    fontSize = size,
    lineHeight = size * 1.5f,
    fontFamily = LocalFont.current,
    fontWeight = if (bold) FontWeight.Bold else FontWeight.Normal,
    textAlign = align,
)

/** What a button says: capitals, set wide, never cut off. */
@Composable
fun Label(text: String, color: UInt, size: TextUnit = 13.sp, modifier: Modifier = Modifier, lines: Int = 1) = BasicText(
    text.uppercase(Texts.locale),
    modifier,
    style(size, color, LocalLook.current.bold, TextAlign.Center).copy(letterSpacing = 2.sp),
    maxLines = lines,
    autoSize = TextAutoSize.StepBased(7.sp, size),
)

enum class Kind { Plain, Talk, Main }

/** It stays the size and in the place it is, whatever it says and whether or not it can be used. */
@Composable
fun Push(
    text: String,
    modifier: Modifier = Modifier,
    kind: Kind = Kind.Plain,
    on: Boolean = true,
    size: TextUnit = 13.sp,
    touches: MutableInteractionSource? = null,
    says: String = text,
    lines: Int = 1,
    /** Drawn in place of the words: one of the font's. */
    icon: String? = null,
    act: () -> Unit,
) {
    val look = LocalLook.current
    val source = touches ?: remember { MutableInteractionSource() }
    val down by source.collectIsPressedAsState()
    val shape = when (kind) {
        Kind.Plain -> if (!on) look.buttonOff else if (down) look.buttonDown else look.button
        Kind.Talk -> if (!on) look.talkOff else if (down) look.talkDown else look.talk
        Kind.Main -> if (!on) look.mainOff else if (down) look.mainDown else look.main
    }
    Box(
        modifier.clickable(source, null, on, says, Role.Button, onClick = act).drawn(shape, look),
        Alignment.Center,
    ) {
        val at = Modifier.absoluteOffset(shape.shift.dp, shape.shift.dp)
        if (icon != null) Sign(icon, shape.text, at.clearAndSetSemantics { contentDescription = says })
        else Label(text, shape.text, size, at.padding(horizontal = 8.dp), lines)
    }
}

/** One of `Icon`, by its shape in the middle: some, as the gear, are wider than the room the font gives them. */
@Composable
private fun Sign(icon: String, color: UInt, modifier: Modifier, size: Int = 24) {
    val face by LocalFontFamilyResolver.current.resolve(LocalFont.current)
    Canvas(modifier.size(size.dp)) {
        val shape = Path()
        val paint = Paint().apply { typeface = face as Typeface; textSize = size.sp.toPx() }
        paint.getTextPath(icon, 0, icon.length, 0f, 0f, shape)
        val at = RectF().also { shape.computeBounds(it, true) }
        translate(center.x - at.centerX(), center.y - at.centerY()) { drawPath(shape.asComposePath(), ink(color)) }
    }
}

/** Icons of the 0xProto Nerd Font, the popup's too. */
object Icon {
    const val SETTINGS = "\uDB81\uDC93"
    const val PAUSE = "\uDB80\uDFE4"
    const val GO_ON = "\uDB81\uDC0A"
    const val WAIT = "…"
    const val STOP = "\uDB81\uDCDB"
    const val SEND = "\uDB81\uDC8A"
}

/**
 * What scrolls fades out at the edges it goes on beyond, over `SOFT`: `above`
 * and `below` say how much of it is out of sight there, in pixels. At its
 * end nothing fades.
 */
fun Modifier.fading(above: () -> Float, below: () -> Float) = graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen).drawWithContent {
    drawContent()
    val soft = minOf(SOFT.toPx(), size.height / 3)
    val top = (above() / soft).coerceIn(0f, 1f)
    val bottom = (below() / soft).coerceIn(0f, 1f)
    val seen = { hidden: Float -> Color.Black.copy(alpha = 1 - hidden) }
    if (top > 0) drawRect(Brush.verticalGradient(listOf(seen(top), Color.Black), 0f, soft), size = Size(size.width, soft), blendMode = BlendMode.DstIn)
    if (bottom > 0) {
        val at = size.height - soft
        drawRect(Brush.verticalGradient(listOf(Color.Black, seen(bottom)), at, size.height), Offset(0f, at), Size(size.width, soft), blendMode = BlendMode.DstIn)
    }
}

fun Modifier.fading(scroll: ScrollState) = fading({ scroll.value.toFloat() }, { (scroll.maxValue - scroll.value).toFloat() })

private val SOFT = 36.dp

/**
 * The popup's lettering: dots, the unlit ones faint. As wide as `room` letters:
 * a longer word is drawn smaller, and one it hasn't the letters for is written.
 */
@Composable
fun Dots(text: String, color: UInt, room: Int, modifier: Modifier = Modifier) {
    val look = LocalLook.current
    val letters = remember(text) { dots(text) }
    val place = modifier.size((PITCH * (room * 6 - 1)).dp, (PITCH * 7).dp)
    if (!remember(text) { draws(text) }) return Box(place, Alignment.CenterStart) {
        BasicText(text, style = style(19.sp, color, true).copy(lineHeight = TextUnit.Unspecified), maxLines = 1, autoSize = TextAutoSize.StepBased(9.sp, 19.sp))
    }
    Canvas(place.clearAndSetSemantics { contentDescription = text }) {
        val pitch = PITCH.dp.toPx() * minOf(1f, (room * 6 - 1f) / (letters.size * 6 - 1))
        val down = (size.height - pitch * 7) / 2
        letters.forEachIndexed { i, rows ->
            rows.forEachIndexed { row, bits ->
                for (at in 0..4) {
                    val lit = bits.toInt() and (16 shr at) != 0
                    val c = if (lit) ink(color) else ink(look.text).copy(alpha = 0.1f)
                    drawCircle(c, pitch * 0.39f, Offset((i * 6 + at + 0.5f) * pitch, down + (row + 0.5f) * pitch))
                }
            }
        }
    }
}

private const val PITCH = 3.3f

/**
 * The visualiser: the popup's bars. Drawn anew only when one of its blocks goes
 * on or off: at each of the screen's 120 frames a second it took a whole core.
 */
@Composable
fun Visualiser(bars: Bars, doing: Doing, modifier: Modifier = Modifier) {
    val look = LocalLook.current
    // How many blocks of each bar are lit. (The same again changes nothing.)
    var lit by remember { mutableStateOf(emptyList<Int>()) }
    // Waiting for them: the bottom row, breathing.
    var breath by remember { mutableFloatStateOf(0f) }
    LaunchedEffect(doing) {
        bars.doing(doing)
        var last = 0L
        var time = 0f
        while (true) {
            val now = withFrameNanos { it }
            val since = if (last == 0L) 0f else (now - last) / 1e9f
            last = now
            time += since
            val levels = bars.frame(since)
            lit = levels.map { if (it < 0.04f) 0 else Math.round(it * BLOCKS).coerceIn(1, BLOCKS) }
            if (doing == Doing.ASKING) breath = 0.6f - 0.3f * cos(time * 2.4 % (2 * PI)).toFloat()
            if (levels.isEmpty()) break
            delay(STEP)
        }
    }
    // Two layers of their own, or all of the page is drawn with them: the unlit
    // blocks, kept as a picture, and over them the lit ones.
    Box(modifier) {
        val off = ink(look.text).copy(alpha = 0.08f)
        Canvas(Modifier.matchParentSize().graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen)) { blocks({ BLOCKS }) { off } }
        val on = ink(if (doing == Doing.LISTENING) look.accent else look.text)
        val waits = ink(look.accent)
        Canvas(Modifier.matchParentSize().graphicsLayer()) {
            val asks = doing == Doing.ASKING
            blocks({ maxOf(lit.getOrElse(it) { 0 }, if (asks) 1 else 0) }) { row -> if (asks && row == 0) waits.copy(alpha = breath) else on }
        }
    }
}

/** The lowest blocks of each bar, as many as `high` says. */
private fun DrawScope.blocks(high: (Int) -> Int, color: (Int) -> Color) {
    val pitch = size.width / BARS
    val gap = (pitch * 0.22f).coerceIn(4.dp.toPx(), 12.dp.toPx()).coerceAtMost(pitch / 2)
    val between = 2.dp.toPx()
    val tall = (size.height - (BLOCKS - 1) * between) / BLOCKS
    val round = CornerRadius(minOf(tall / 3, 2.dp.toPx()))
    for (bar in 0 until BARS) {
        for (row in 0 until high(bar)) {
            drawRoundRect(color(row), Offset(bar * pitch + gap / 2, size.height - (row + 1) * tall - row * between), Size(pitch - gap, tall), round)
        }
    }
}

// At least so long from one look at the sound to the next (ms).
private const val STEP = 28L
private const val BARS = 16
private const val BLOCKS = 10

/** Something with a switch. All of the row is the switch. */
@Composable
fun Choice(name: String, note: String, on: Boolean, change: (Boolean) -> Unit, able: Boolean = true, lines: Int = 1) {
    val look = LocalLook.current
    Row(
        Modifier.fillMaxWidth().toggleable(on, remember { MutableInteractionSource() }, null, able, Role.Switch, change).padding(vertical = 10.dp),
        Arrangement.spacedBy(16.dp),
        Alignment.CenterVertically,
    ) {
        androidx.compose.foundation.layout.Column(Modifier.weight(1f)) {
            Words(name, color = if (able) look.text else look.dim)
            if (note.isNotEmpty()) Words(note, size = 12.sp, color = look.dim, least = lines)
        }
        Box(Modifier.size(50.dp, 28.dp).drawn(if (on && able) look.trackOn else look.trackOff, look)) {
            Box(Modifier.offset(if (on) 26.dp else 4.dp, 4.dp).size(20.dp).drawn(if (on && able) look.knobOn else look.knobOff, look))
        }
    }
}

/** One of several to pick from. With a `sign` at its edge, a tap stops what that stands for. */
@Composable
fun Pick(name: String, picked: Boolean, modifier: Modifier = Modifier, height: Dp = 44.dp, lines: Int = 1, sign: String? = null, pick: () -> Unit) {
    val look = LocalLook.current
    val source = remember { MutableInteractionSource() }
    val down by source.collectIsPressedAsState()
    val shape = if (picked) look.chosen else if (down) look.buttonDown else look.button
    Box(
        modifier.height(height).toggleable(picked, source, null, true, Role.RadioButton) { pick() }.drawn(shape, look),
        Alignment.Center,
    ) {
        val at = Modifier.absoluteOffset(shape.shift.dp, shape.shift.dp)
        Words(name, at.padding(horizontal = 14.dp), 13.sp, shape.text, look.bold, TextAlign.Center, lines)
        // (At the edge, so that the name stays where it is.)
        val stop = tr("Stop")
        if (sign != null) Sign(sign, shape.text, at.align(Alignment.CenterEnd).padding(end = 8.dp).semantics { contentDescription = stop }, 16)
    }
}
