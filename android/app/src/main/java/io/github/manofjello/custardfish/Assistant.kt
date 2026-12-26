package io.github.manofjello.custardfish

import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import android.service.voice.VoiceInteractionService
import android.service.voice.VoiceInteractionSession
import android.service.voice.VoiceInteractionSessionService
import android.speech.RecognitionService
import android.speech.SpeechRecognizer

/** Makes this app one Android offers as the digital assistant. */
class AssistantService : VoiceInteractionService() {
    // The microphone icon on a lock screen that has one.
    override fun onLaunchVoiceAssistFromKeyguard() = open(this) { startActivity(it) }
}

class AssistantSessions : VoiceInteractionSessionService() {
    override fun onNewSession(args: Bundle?) = object : VoiceInteractionSession(this) {
        override fun onPrepareShow(args: Bundle?, showFlags: Int) = setUiEnabled(false)

        // The button was held: our own screen does the rest.
        override fun onShow(args: Bundle?, showFlags: Int) {
            open(context) { startAssistantActivity(it) }
            hide()
        }
    }
}

private fun open(context: android.content.Context, start: (Intent) -> Unit) {
    // Not in the intent: any app can send that one, and this opens the mic.
    (context.applicationContext as App).talk.called = SystemClock.elapsedRealtime()
    start(Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
}

/** Android wants an assistant to have one. Apps that ask it are told no. */
class NoRecognizer : RecognitionService() {
    override fun onStartListening(intent: Intent?, callback: Callback?) {
        callback?.error(SpeechRecognizer.ERROR_CLIENT)
    }

    override fun onCancel(callback: Callback?) {}

    override fun onStopListening(callback: Callback?) {}
}
