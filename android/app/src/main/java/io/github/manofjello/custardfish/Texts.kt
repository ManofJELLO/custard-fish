package io.github.manofjello.custardfish

import android.content.res.Resources
import android.icu.util.ULocale
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.Locale
import uniffi.fsc_phone.words

/** What the app says, and the language they speak to it in: the phone's, or one picked for this app alone. */
object Texts {
    private var table by mutableStateOf(emptyMap<String, String>())
    var locale: Locale = Locale.ROOT
        private set
    /** "de-AT" */
    val tag: String get() = locale.toLanguageTag()

    /** Whether it's another one than before. */
    fun look(): Boolean {
        val now = whole(Locale.getDefault())
        if (now == locale) return false
        locale = now
        table = words(tag)
        return true
    }

    /** With a country, which one picked for an app hasn't: the phone's, else the likeliest. The script goes: the country says it. */
    private fun whole(l: Locale): Locale {
        val phones = Resources.getSystem().configuration.locales
        val country = l.country.ifEmpty { (0 until phones.size()).map(phones::get).find { it.language == l.language }?.country.orEmpty() }
            .ifEmpty { ULocale.addLikelySubtags(ULocale.forLocale(l)).country }
        return Locale.Builder().setLanguage(l.language).setRegion(country).build()
    }

    /** `key` in their language, or as it is. */
    fun of(key: String) = table[key] ?: key
}

/** `key`, the English text, in their language, with these for its {names}. (The key has to stand here as it is: a test looks for it.) */
fun tr(key: String, vararg values: Pair<String, String>) = values.fold(Texts.of(key)) { text, (name, value) -> text.replace("{$name}", value) }

/** Of a language tag, for comparing: some go by two names. */
fun languageOf(tag: String) = when (val l = Locale.forLanguageTag(tag).language) {
    "cmn" -> "zh"
    "no" -> "nb"
    else -> l
}
