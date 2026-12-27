package io.github.manofjello.custardfish

import android.content.Context
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.view.Window
import android.view.WindowManager
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import uniffi.fsc_phone.Look
import uniffi.fsc_phone.Style
import uniffi.fsc_phone.look

/** What they've chosen for how it looks. */
class Looks(private val app: Context) {
    private val kept = app.getSharedPreferences("app", Context.MODE_PRIVATE)

    var style by mutableStateOf(Style.entries.find { it.name == kept.getString("style", null) } ?: Style.ORIGINAL)
        private set
    /** The accent is the phone's, which it takes from the wallpaper, not our red. */
    var phones by mutableStateOf(kept.getBoolean("phone's colours", false))
        private set

    fun pick(s: Style) {
        style = s
        kept.edit().putString("style", s.name).apply()
    }

    fun usePhones(on: Boolean) {
        phones = on
        kept.edit().putBoolean("phone's colours", on).apply()
    }

    fun now(dark: Boolean, style: Style = this.style): Look {
        val accent = if (dark) android.R.color.system_accent1_200 else android.R.color.system_accent1_600
        return look(style, dark, if (phones) app.getColor(accent).toUInt() else null)
    }
}

/** Acrylic is see-through: the wallpaper behind it, blurred where the phone can. */
fun Window.show(look: Look, acrylic: Boolean) {
    if (acrylic) {
        addFlags(WindowManager.LayoutParams.FLAG_SHOW_WALLPAPER or WindowManager.LayoutParams.FLAG_BLUR_BEHIND)
        attributes = attributes.apply { blurBehindRadius = BLUR }
        setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
    } else {
        clearFlags(WindowManager.LayoutParams.FLAG_SHOW_WALLPAPER or WindowManager.LayoutParams.FLAG_BLUR_BEHIND)
        setBackgroundDrawable(ColorDrawable(look.ground.toInt()))
    }
}

private const val BLUR = 120
