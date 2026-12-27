package io.github.manofjello.custardfish

import com.google.zxing.BarcodeFormat
import com.google.zxing.qrcode.QRCodeWriter
import java.util.Random
import kotlin.math.cos
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ScanTest {
    /** As long as a computer's, which `Code` writes. */
    private val text = "custardfish:0:" + "5a3c9e17".repeat(8) + ":" + "0f1e2d3c".repeat(4)

    /** A camera's picture of the code on a screen: tilted, a bit blurred, grey and noisy, with lines longer than they're wide. */
    private fun picture(side: Double, degrees: Double, width: Int, height: Int, stride: Int): ByteArray {
        val qr = QRCodeWriter().encode(text, BarcodeFormat.QR_CODE, 0, 0)
        val noise = Random(7)
        val (c, s) = Math.toRadians(degrees).let { cos(it) to sin(it) }
        fun at(x: Double, y: Double): Int {
            val (dx, dy) = x - width / 2.0 to y - height / 2.0
            val u = ((dx * c + dy * s) / side + 0.5) * qr.width
            val v = ((dy * c - dx * s) / side + 0.5) * qr.height
            if (u < 0 || v < 0 || u >= qr.width || v >= qr.height) return 110
            return if (qr[u.toInt(), v.toInt()]) 60 else 200
        }
        val out = ByteArray(stride * height)
        for (y in 0 until height) for (x in 0 until width) {
            val sum = (-1..1).sumOf { j -> (-1..1).sumOf { i -> at(x + i.toDouble(), y + j.toDouble()) } }
            out[y * stride + x] = (sum / 9 + noise.nextGaussian() * 8).toInt().coerceIn(0, 255).toByte()
        }
        return out
    }

    @Test
    fun readsAComputersCodeHoweverThePhoneIsHeld() {
        for (degrees in listOf(0.0, 12.0, 90.0, 200.0)) for (side in listOf(330.0, 800.0)) {
            assertEquals("$degrees° $side", text, code(picture(side, degrees, 1280, 960, 1344), 1344, 1280, 960))
        }
    }

    @Test
    fun readsNothingWhereThereIsNoCode() = assertNull(code(ByteArray(1344 * 960) { 90 }, 1344, 1280, 960))
}
