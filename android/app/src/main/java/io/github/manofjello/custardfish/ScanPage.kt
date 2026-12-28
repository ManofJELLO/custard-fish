package io.github.manofjello.custardfish

import android.Manifest
import android.content.pm.PackageManager
import android.util.Log
import android.util.Size
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.LuminanceSource
import com.google.zxing.PlanarYUVLuminanceSource
import com.google.zxing.ReaderException
import com.google.zxing.common.HybridBinarizer
import com.google.zxing.qrcode.QRCodeReader
import java.util.concurrent.Executors
import uniffi.fsc_phone.isCode

/** Reads the computer's code with the camera. The pictures never leave this page. */
@Composable
fun ScanPage(back: () -> Unit, found: (String) -> Unit) {
    val look = LocalLook.current
    val context = LocalContext.current
    var may by remember { mutableStateOf(context.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { may = it }
    LaunchedEffect(Unit) { if (!may) ask.launch(Manifest.permission.CAMERA) }
    var wrong by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 20.dp, vertical = 12.dp), Arrangement.spacedBy(look.gap.dp)) {
        Header(tr("SCAN"), back)
        Words(tr("On the computer, right-click Custard Fish's icon and choose “{item}”. Then point this phone at the code.", "item" to tr("Connect a phone…")), size = 14.sp, color = look.dim)
        Box(Modifier.fillMaxWidth().aspectRatio(1f).drawn(look.card, look).padding(12.dp), Alignment.Center) {
            if (may) Camera(Modifier.fillMaxSize().clip(RoundedCornerShape((look.card.radius - 4).coerceAtLeast(0f).dp))) { if (isCode(it)) found(it) else wrong = true }
            else Push(tr("Allow the camera"), Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 24.dp), Kind.Main) { ask.launch(Manifest.permission.CAMERA) }
        }
        Words(if (wrong) tr("That's another kind of code: it isn't Custard Fish's.") else "", Modifier, 13.sp, look.accentText, most = 2, least = 2)
    }
}

@Composable
private fun Camera(modifier: Modifier, read: (String) -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val view = remember { PreviewView(context).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE } }
    DisposableEffect(owner) {
        val looking = Executors.newSingleThreadExecutor()
        val main = context.mainExecutor
        var open = true
        var camera: ProcessCameraProvider? = null
        val starting = ProcessCameraProvider.getInstance(context)
        starting.addListener({
            if (!open) return@addListener
            val preview = Preview.Builder().build().apply { surfaceProvider = view.surfaceProvider }
            val pictures = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                // (640 by 480 if it isn't said, which is few dots for a code this long.)
                .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(ResolutionStrategy(Size(1280, 960), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                .build()
            pictures.setAnalyzer(looking) { picture -> picture.use(::code)?.let { text -> main.execute { if (open) read(text) } } }
            runCatching {
                camera = starting.get().apply { bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, pictures) }
            }.onFailure { Log.w(Talk.TAG, "no camera", it) }
        }, main)
        onDispose {
            open = false
            camera?.unbindAll()
            looking.shutdown()
        }
    }
    AndroidView({ view }, modifier)
}

/** What the QR code in this picture says, if there's one. */
private fun code(picture: ImageProxy): String? {
    val plane = picture.planes[0]
    val bytes = ByteArray(plane.buffer.remaining()).also(plane.buffer::get)
    return code(bytes, plane.rowStride, picture.width, picture.height)
}

/** The same, of a picture's brightness, line by line of `stride`. */
internal fun code(bytes: ByteArray, stride: Int, width: Int, lines: Int): String? {
    // (The last line may be cut short.)
    val height = minOf(lines, bytes.size / stride)
    read(PlanarYUVLuminanceSource(bytes, stride, height, 0, 0, width, height, false))?.let { return it }
    // Held close, in poor light, the grain in each big square looks like part
    // of the code. At half the size it's evened out.
    val (w, h) = width / 2 to height / 2
    val half = ByteArray(w * h)
    for (y in 0 until h) for (x in 0 until w) {
        val at = 2 * y * stride + 2 * x
        val sum = (bytes[at].toInt() and 255) + (bytes[at + 1].toInt() and 255) + (bytes[at + stride].toInt() and 255) + (bytes[at + stride + 1].toInt() and 255)
        half[y * w + x] = (sum / 4).toByte()
    }
    return read(PlanarYUVLuminanceSource(half, w, h, 0, 0, w, h, false))
}

private fun read(source: LuminanceSource): String? {
    val hints = mapOf(DecodeHintType.TRY_HARDER to true, DecodeHintType.POSSIBLE_FORMATS to listOf(BarcodeFormat.QR_CODE))
    return try {
        QRCodeReader().decode(BinaryBitmap(HybridBinarizer(source)), hints).text
    } catch (_: ReaderException) {
        null
    }
}
